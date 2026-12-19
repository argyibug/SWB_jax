"""
鞍点优化模块

Author: ZhouChk
"""

import numpy as np
import jax
import jax.numpy as jnp
import nlopt
from functools import partial
from typing import Tuple, Optional, Callable, List
import scipy.optimize as opt
from Hamiltonian_jax import Ham_jax
from bogoliubov_transform_jax import (
    bogoliubov_single_k,
    Bogoliubov_transform_2_jax,
    Bogoliubov_constraint_jax,
    saddle_point_sum_jax,
)
from IO import set_global_params
from IO import convert_bond_table_to_jax_array

VALID_MODES = ("zero_temp", "finite_temp", "gaussian")
VALID_SOLVERS = ("nelder_mead", "fixed_point")


@partial(jax.jit, static_argnames=("spin_n", "finite_temp", "max_iter"))
def _solve_lambda_bisection_jax(
    H0: jnp.ndarray,
    target_n: float,
    beta: float,
    j_scale: float,
    spin_n: int = 1,
    finite_temp: bool = False,
    tol: float = 1e-10,
    max_iter: int = 80,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    方法 A 内层求 λ：解析正定下界 + 设备端单调二分法（支持零温与有限温）。

    利用 H(k, λ) = H0(k) + λ I 的线性性与粒子数 <n(λ)> 的严格单调递减性，
    无需 fsolve 和 trust-constr 有限差分即可求得满足 <n(λ)> = 2S 的 λ。
    """
    eye4 = jnp.eye(4, dtype=jnp.complex128)
    target_n = jnp.asarray(target_n, dtype=jnp.float64)
    tol = jnp.asarray(tol, dtype=jnp.float64)

    def eval_density(lam):
        H = H0 + lam * eye4[None, :, :]
        Ubov, ek = jax.vmap(lambda H_k: bogoliubov_single_k(H_k, spin_n))(H)
        if finite_temp:
            half_beta_ek = jnp.maximum(0.5 * beta * jnp.real(ek), 1e-12)
            w = 1.0 / jnp.tanh(half_beta_ek)
        else:
            w = jnp.ones((H0.shape[0], 4), dtype=jnp.float64)
        # 与 saddle_point_sum_jax 中的 lam = 0.25 * mean_k(Tr(U diag(w) U^H) - 4) 严格等价
        abs2 = jnp.real(Ubov * jnp.conj(Ubov))
        tr_k = jnp.sum(abs2 * w[:, None, :], axis=(1, 2))
        return 0.25 * jnp.mean(tr_k) - 1.0

    # 1. 严格正定下界: H0(k) + λ I > 0 <=> λ > -min_k λ_min(H0(k))
    lo_init = -jnp.min(jnp.linalg.eigvalsh(H0))

    # 2. 倍增搜索使 <n(hi)> < 2S 的上界
    width_init = jnp.maximum(jnp.asarray(j_scale, dtype=jnp.float64), 0.5)
    n_hi_init = eval_density(lo_init + width_init)

    def bracket_cond(state):
        width, n_hi, step = state
        return (step < 40) & (jnp.isnan(n_hi) | (n_hi >= target_n))

    def bracket_body(state):
        width, _, step = state
        new_width = width * 2.0
        new_n_hi = eval_density(lo_init + new_width)
        return (new_width, new_n_hi, step + jnp.int32(1))

    width_final, _, _ = jax.lax.while_loop(
        bracket_cond, bracket_body, (width_init, n_hi_init, jnp.int32(0))
    )
    hi_init = lo_init + width_final

    # 3. 在 [lo, hi] 内二分搜索 <n(λ)> = target_n
    def bisect_cond(state):
        lo, hi, mid, n_mid, step = state
        interval_tol = 1e-13 * jnp.maximum(1.0, jnp.abs(lo))
        return (
            (step < max_iter)
            & (jnp.isnan(n_mid) | (jnp.abs(n_mid - target_n) > tol))
            & ((hi - lo) > interval_tol)
        )

    def bisect_body(state):
        lo, hi, _, _, step = state
        mid = 0.5 * (lo + hi)
        n_mid = eval_density(mid)
        need_larger_lam = jnp.isnan(n_mid) | (n_mid > target_n)
        lo_new = jnp.where(need_larger_lam, mid, lo)
        hi_new = jnp.where(need_larger_lam, hi, mid)
        return (lo_new, hi_new, mid, n_mid, step + jnp.int32(1))

    init_state = (
        lo_init,
        hi_init,
        0.5 * (lo_init + hi_init),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        jnp.int32(0),
    )
    _, hi_f, lam_opt, n_opt, _ = jax.lax.while_loop(bisect_cond, bisect_body, init_state)

    lam_safe = jnp.where(jnp.isnan(n_opt), hi_f, lam_opt)
    H_opt = H0 + lam_safe * eye4[None, :, :]
    Ubov_opt, ek_opt = jax.vmap(lambda H_k: bogoliubov_single_k(H_k, spin_n))(H_opt)
    return lam_safe, Ubov_opt, ek_opt, n_opt


class SaddlePointOptimizer:
    """鞍点优化器类（支持零温、有限温、高斯修正三种执行模式，以及方法 B / 方法 A 两种求解器）"""
    
    def __init__(self, S: float = 0.5, J1plus: float = 0.5, J2plus: float = 0.5, J3plus: float = 0.5,
                 bond_tab: np.ndarray = None, bond_n: int = 1, spin_n: int = 1,
                 mode: str = "zero_temp", beta: float = 100.0,
                 solver: str = "nelder_mead", mixing: float = 0.5,
                 fp_tol: float = 1e-8, fp_maxiter: int = 300):
        """
        初始化优化器
        
        Parameters:
        -----------
        S : float
            自旋量子数，默认0.5
        J1plus, J2plus, J3plus : float
            交换耦合参数
        mode : str
            计算模式: "zero_temp"（默认，零温）, "finite_temp"（有限温）, "gaussian"（零温+高斯修正）
        beta : float
            逆温度 β = 1/T（仅在 mode="finite_temp" 时用于热占据因子）
        solver : str
            求解方法:
            - "nelder_mead" (默认, 方法 B): fsolve + trust-constr + Nelder-Mead
            - "fixed_point" (方法 A): 解析 λ_min + 二分法 + 阻尼不动点迭代
        mixing : float
            方法 A 阻尼不动点混合因子 α ∈ (0, 1]，默认 0.5
        fp_tol : float
            方法 A 外层不动点收敛容差，默认 1e-8
        fp_maxiter : int
            方法 A 外层最大迭代轮数，默认 300
        """
        if mode not in VALID_MODES:
            raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")
        if solver not in VALID_SOLVERS:
            raise ValueError(f"未知求解器 '{solver}'，可选: {VALID_SOLVERS}")
        if not (0.0 < float(mixing) <= 1.0):
            raise ValueError(f"mixing 必须在 (0, 1] 范围内，当前为 {mixing}")
        self.S = S
        self.k1 = None
        self.k2 = None
        self.Nsites = None
        self.h = None
        self.J1plus = J1plus
        self.J2plus = J2plus
        self.J3plus = J3plus
        self.bond_tab = bond_tab
        self.bond_n = bond_n
        self.spin_n = spin_n
        self.mode = mode
        self.beta = float(beta)
        self.finite_temp = (mode == "finite_temp")
        self.solver = solver
        self.mixing = float(mixing)
        self.fp_tol = float(fp_tol)
        self.fp_maxiter = int(fp_maxiter)
        self.test = 1  # 默认使用改进版本
        
    def set_lattice(self, k1: np.ndarray, k2: np.ndarray, h: float):
        """设置晶格参数"""
        self.k1 = k1
        self.k2 = k2
        self.Nsites = len(k1)
        self.h = h

    def _init_opt_log(self, log_path: str = "opt.log"):
        """初始化优化日志文件。"""
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("# iter A1_real A1_imag B1 lambda obj\n")

    def _append_opt_log(self, A1: complex, B1: float, lambda_param: float, obj: float, log_path: str = "opt.log"):
        """追加当前优化状态到日志文件。"""
        iter_id = getattr(self, "iteration_count", 0)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{iter_id} {np.real(A1):.12e} {np.imag(A1):.12e} {float(B1):.12e} "
                f"{float(lambda_param):.12e} {float(obj):.12e}\n"
            )
        
    def saddle_point_eq_number(self, lambda_param: float, A1: complex, B1: complex) -> float:
        """
        粒子数约束方程
        
        Parameters:
        -----------
        lambda_param : float
            拉格朗日乘数
        A1 : complex
            鞍点参数A1
        B1 : float
            鞍点参数B1
            
        Returns:
        --------
        float
            约束方程的值
        """
        A2 = A1
        A3 = A1
        B2 = B1
        B3 = B1

        # res_eq=Bogoliubov_constraint_jax(0, self.k1, self.k2, A1, A2, A3, B1, B2, B3, lambda_param, self.h)
        # print("check eq number constraint:", res_eq, lambda_param)
        # print("A1:", A1, "B1:", B1, "lambda:", lambda_param)
        # print("--------------------------------------------------")

        Ubov, ek = Bogoliubov_transform_2_jax(
            0, self.k1, self.k2, A1, A2, A3, B1, B2, B3, lambda_param, self.h,
            self.J1plus, self.J2plus, self.J3plus, self.bond_tab, self.spin_n, self.bond_n)
            
        lam = saddle_point_sum_jax(
            Ubov, self.k1, self.k2,
            self.J1plus, self.J2plus, self.J3plus,
            self.bond_tab, self.spin_n, self.bond_n,
            ek=ek, beta=self.beta, finite_temp=self.finite_temp,
        )[0]
        z = (lam - 2.0 * self.S)**2
        #jax.debug.print("lambda: {}, target: {}, obj: {}", lam, 2.0 * self.S, z)
            
        return z
    
    def saddle_point_constraint(self, lambda_param: float, A1: complex, B1: complex) -> List[float]:
        """
        鞍点约束条件 (确保所有本征值为正)
        
        Parameters:
        -----------
        lambda_param : float
            拉格朗日乘数
        A1 : complex
            鞍点参数A1
        B1 : float
            鞍点参数B1
            
        Returns:
        --------
        List[float]
            约束条件值 (应该 <= 0)
        """
        A2 = A1
        A3 = A1
        B2 = B1
        B3 = B1
        
        con_eig = Bogoliubov_constraint_jax(0, self.k1, self.k2, A1, A2, A3, B1, B2, B3, 
                                        lambda_param, self.h, self.J1plus, self.J2plus, self.J3plus, self.bond_tab, self.spin_n, self.bond_n)

        tolerance = 1e-5 / np.sqrt(self.Nsites)
        c = [tolerance - float(con_eig)]

        return c
    
    def saddle_point_gapless_condition(self, A1: complex, B1: complex) -> float:
        """
        无能隙条件
        
        Parameters:
        -----------
        A1 : complex
            鞍点参数A1
        B1 : float
            鞍点参数B1
            
        Returns:
        --------
        float
            无能隙条件的lambda值
        """
        def constraint_max(lambda_param):
            constraints = self.saddle_point_constraint(lambda_param, A1, B1)
            return max(constraints)
        
        j_scale = max(abs(self.J1plus), abs(self.J2plus), abs(self.J3plus), 1e-6)
        lambda_init = 0.9685 * j_scale
        lambda_gapless = opt.fsolve(constraint_max, lambda_init)[0]
        
        return lambda_gapless
    
    def saddle_point_optimization_number(self, x0: float, A1: complex, B1: complex) -> float:
        """
        优化拉格朗日乘数lambda
        
        Parameters:
        -----------
        x0 : float
            初始猜测
        A1 : complex
            鞍点参数A1
        B1 : float
            鞍点参数B1
            
        Returns:
        --------
        float
            优化的lambda值
        """
        
            
        def scipy_constraint(lambda_param):
            constraint_val = self.saddle_point_constraint(lambda_param, A1, B1)[0]
            return -constraint_val
            
        constraint = {'type': 'ineq', 'fun': scipy_constraint}
        
        # ========================================
        result = opt.minimize(
            lambda x: self.saddle_point_eq_number(x, A1, B1),
            x0,
            method='trust-constr',
            constraints=constraint,
            options={'xtol': 1e-15, 'gtol': 1e-15, 'maxiter': 1000}
        )
        lambda_opt = result.x
        # ========================================

        # print("+++++++++++++++++++++++++++++++++++")
        # print("x0 for lambda optimization:", x0)
        # result = opt.minimize(
        #     lambda x: self.saddle_point_eq_number(x, A1, B1),
        #     x0,
        #     method='COBYLA',
        #     constraints=constraint,
        #     options={
        #         'rhobeg': 0.05,     #初始步长（约为 lambda 的 5%）
        #         'tol': 1e-15,        #收敛容差（高精度）
        #         'catol': 0,      #约束容差（比 tolerance 严格）
        #         'maxiter': 1000,    #最大迭代次数
        #         'disp': False       #不显示详细信息
        #     }
        # )
        
        # lambda_opt = result.x
        # print("lam for lambda optimization:", lambda_opt)
        # check=scipy_constraint(lambda_opt)
        # print("Constraint check after COBYLA:", check)
        # if check > 0:
        #     print("-----------------------------------")
        #     print("x0 for lambda optimization:", x0)
        #     lambda_opt = x0
        #     print(f"Constraint violated after COBYLA: {check}, trying trust-constr...")
        #     result_tc = opt.minimize(
        #         lambda x: self.saddle_point_eq_number(x, A1, B1),
        #         x0,
        #         method='trust-constr',
        #         constraints=constraint,
        #         options={'xtol': 1e-15, 'gtol': 1e-15, 'maxiter': 1000}
        #     )
        #     lambda_opt = result_tc.x
        #     print("lam for lambda optimization:", lambda_opt)
        
        # SLSQP 约束容差调节说明:
        # ========================================
        # 1. ftol: 目标函数收敛容差（默认1e-6）
        #    - 控制何时停止优化（相邻迭代目标函数变化 < ftol）
        #    - 值越小，收敛越精确，但可能导致过多迭代
        #    - 推荐: 1e-10 到 1e-12（平衡精度与效率）
        #
        # 2. eps: 梯度有限差分步长（默认sqrt(machine_eps)≈1.5e-8）
        #    - 影响约束函数梯度的数值计算精度
        #    - 值越小，梯度越精确，但数值误差可能放大
        #    - 推荐: 1e-8（对于约束条件值在1e-5级别时）
        #
        # 3. 约束违反容差:
        #    - SLSQP 内部约束违反容差约为 sqrt(machine_eps) ≈ 1e-8
        #    - 无法直接设置，但可通过以下方式间接调节:
        #      a) saddle_point_constraint 中的 tolerance 参数
        #      b) 约束函数返回值的缩放（如乘以系数）
        #
        # 4. 当前配置适用场景:
        #    - 约束值在 1e-5 到 1e-8 量级
        #    - 目标函数为二次型（近似线性）
        #    - Nsites = 100, tolerance = 1e-5
        # ========================================
        
        # result = opt.minimize(
        #     lambda x: self.saddle_point_eq_number(x, A1, B1),
        #     x0,
        #     method='SLSQP',
        #     constraints=constraint,
        #     options={
        #         'ftol': 1e-10,      # 目标函数容差（适中，避免过拟合）
        #         'eps': 1e-8,        # 梯度有限差分步长
        #         'maxiter': 1000,    # 最大迭代次数
        #         'disp': False,      # 不显示优化过程
        #         'iprint': 1         # 静默模式（0=无输出，1=每次迭代，2=详细）
        #     }
        # )
        
        # ========================================
        # result = opt.minimize(
        #     lambda x: self.saddle_point_eq_number(x, A1, B1),
        #     x0,
        #     method='trust-constr',
        #     constraints=constraint,
        #     options={'xtol': 1e-15, 'gtol': 1e-15, 'maxiter': 1000}
        # )
        # ========================================

        # COBYLA 参数说明:
        # ========================================
        # rhobeg: 初始信赖域半径（初始搜索步长）
        #   - 控制第一步搜索的范围
        #   - 对于 lambda ∈ [0.9, 1.1]，推荐 0.05-0.1
        #   - 值太大会导致初始步骤过激
        #   - 值太小会导致搜索过于局部化
        #
        # tol: 收敛容差（最小信赖域半径）
        #   - 当搜索半径 < tol 时停止
        #   - 推荐 1e-6 到 1e-8
        #   - 决定最终解的精度
        #
        # catol: 约束容差（可选）
        #   - 约束违反量 < catol 认为满足约束
        #   - 默认约为 1e-4
        #   - 对于 tolerance=1e-5 的问题，建议设置 1e-6
        #
        # 当前配置适用于:
        #   - lambda 初值约 1.0，变化范围 ±10%
        #   - 约束容差 1e-5 级别
        #   - 需要稳健的无梯度优化
        # ========================================
        
        # result = opt.minimize(
        #     lambda x: self.saddle_point_eq_number(x, A1, B1),
        #     x0,
        #     method='COBYLA',
        #     constraints=constraint,
        #     options={
        #         'rhobeg': 0.05,     # 初始步长（约为 lambda 的 5%）
        #         'tol': 1e-15,        # 收敛容差（高精度）
        #         'catol': 0,      # 约束容差（比 tolerance 严格）
        #         'maxiter': 1000,    # 最大迭代次数
        #         'disp': False       # 不显示详细信息
        #     }
        # )
        
        # lambda_opt = result.x

        # # 目标函数
        # def objective(lambda_param):
        #     return self.saddle_point_eq_number(lambda_param[0], A1, B1)
        
        # # 约束函数
        # def constraint_func(lambda_param, grad):
        #     if grad.size > 0:
        #         # 数值梯度 (nlopt需要)
        #         eps = 1e-8
        #         grad[0] = (self.saddle_point_constraint(lambda_param[0] + eps, A1, B1)[0] - 
        #                   self.saddle_point_constraint(lambda_param[0] - eps, A1, B1)[0]) / (2 * eps)
        #     constraints = self.saddle_point_constraint(lambda_param[0], A1, B1)
        #     return constraints[0]
        
        # opt_nlopt = nlopt.opt(nlopt.LN_COBYLA, 1)
        # opt_nlopt.set_min_objective(lambda x, grad: objective(x))
        # opt_nlopt.add_inequality_constraint(constraint_func, 0)
        # opt_nlopt.set_xtol_rel(1e-20)  # 放宽收敛条件，避免过早停止
        # opt_nlopt.set_ftol_rel(1e-20)
        # opt_nlopt.set_maxeval(1000)  # 增加最大迭代次数
            
        # lambda_opt = opt_nlopt.optimize([x0])[0]
        
        # 优化后再次验证约束
        final_constraint = self.saddle_point_constraint(lambda_opt, A1, B1)[0]
        if final_constraint > 0:
            print(f"  [WARNING] Final lambda violates constraint: c={final_constraint:.6e}")
            print(f"  Attempting to use gapless condition lambda instead...")
            # 如果违反约束，使用gapless条件的lambda
            x0_gapless = self.saddle_point_gapless_condition(A1, B1)
            lambda_opt = x0_gapless
        
        # 使用nlopt优化
        # try:
        #    opt_nlopt = nlopt.opt(nlopt.LN_COBYLA, 1)
        #    opt_nlopt.set_min_objective(lambda x, grad: objective(x))
        #    opt_nlopt.add_inequality_constraint(constraint_func, 1e-8)
        #    opt_nlopt.set_xtol_rel(1e-15)
        #    opt_nlopt.set_ftol_rel(1e-15)
        #    opt_nlopt.set_maxeval(1000)
           
        #    lambda_opt = opt_nlopt.optimize([x0])[0]
        # except:
        #     # 备选: 使用scipy优化
        #     print("NLopt failed, using scipy optimization")
            
        #     def scipy_constraint(lambda_param):
        #         return -np.array(self.saddle_point_constraint(lambda_param, A1, B1))
            
        #     constraint = {'type': 'ineq', 'fun': scipy_constraint}
            
        #     result = opt.minimize(
        #         lambda x: self.saddle_point_eq_number(x, A1, B1),
        #         x0,
        #         method='SLSQP',
        #         constraints=constraint,
        #         options={'ftol': 1e-15, 'xtol': 1e-15, 'maxiter': 1000}
        #     )

        
        # print("+++++++++++++++++++++++++++++++++++")
        # def scipy_constraint(lambda_param):
        #     return -np.array(self.saddle_point_constraint(lambda_param, A1, B1))
            
        # constraint = {'type': 'ineq', 'fun': scipy_constraint}
            
        # result = opt.minimize(
        #     lambda x: self.saddle_point_eq_number(x, A1, B1),
        #     [x0],  # 确保传入列表/数组
        #     method='SLSQP',
        #     constraints=constraint,
        #     options={'ftol': 1e-15, 'maxiter': 1000}  # 移除 xtol（SLSQP 不支持）
        # )
            
        # lambda_opt = result.x
        # 确保返回标量
        if isinstance(lambda_opt, np.ndarray):
            lambda_opt = float(lambda_opt[0] if len(lambda_opt) > 0 else lambda_opt)
        else:
            lambda_opt = float(lambda_opt)
        
        # print(f"  [DEBUG] Optimized lambda: {lambda_opt:.6f}, type: {type(lambda_opt)}")
        return lambda_opt
    
    def saddle_point_eq_auxiliary_fields(self, x: np.ndarray) -> float:
        """
        辅助场的自洽方程
        
        Parameters:
        -----------
        x : ndarray
            [A1_imag, B1] 参数向量
            
        Returns:
        --------
        float
            自洽方程的值
        """
        A1 = 1j * x[0]
        A2 = A1
        A3 = A1
        B1 = x[1]
        B2 = B1
        B3 = B1
        # print(f"aux: Current A1: {A1}, B1: {B1}")
        
        # 找到无能隙条件
        x0 = self.saddle_point_gapless_condition(A1, B1)
        # print(f"x0 for lambda: {x0}, gapless lambda: {x0}")
        
        # 优化lambda
        lambda_param = self.saddle_point_optimization_number(x0 + 0.01, A1, B1)
        # print(f"x0 for lambda: {x0}, optimized lambda: {lambda_param}")
        
        # res = Bogoliubov_constraint(0, self.k1, self.k2, A1, A2, A3, B1, B2, B3, lambda_param, self.h)
        
        # # 检查约束是否满足（最小本征值必须为正）
        # print(f"Checking constraint: min eigenvalue = {res:.6e} for A1={A1}, B1={B1}, lambda={lambda_param}")
        # if res < 0:
        #     print(f"[ERROR] Negative eigenvalue detected: res={res:.6e}")
        #     print(f"Parameters: A1={A1}, B1={B1}, lambda={lambda_param}")
        #     print("++++++++++++++++++++++++++++++++++++++++++++++++++")
        #     raise ValueError(f"Constraint violation: minimum eigenvalue is negative (res={res:.6e}). "
        #                    f"Hamiltonian is not positive-definite. Optimization terminated.")
        
        # 使用改进的Bogoliubov变换
        Ubov, ek = Bogoliubov_transform_2_jax(
             0, self.k1, self.k2, A1, A2, A3, B1, B2, B3, lambda_param, self.h,
               self.J1plus, self.J2plus, self.J3plus, self.bond_tab, self.spin_n, self.bond_n)
            
        AA, BB = saddle_point_sum_jax(
            Ubov, self.k1, self.k2,
            self.J1plus, self.J2plus, self.J3plus,
            self.bond_tab, self.spin_n, self.bond_n,
            ek=ek, beta=self.beta, finite_temp=self.finite_temp,
        )[1:3]
        # print(f"Current A1: {A1}, B1: {B1}, lambda: {lambda_param}, AA: {AA}, BB: {BB}")
        
        # 转换JAX数组为Python标量
        AA = complex(AA)
        BB = float(np.real(BB))  # BB应该是实数
            
        y = np.zeros(2)
        y[0] = np.imag(AA - A1)
        y[1] = BB - B1
        
        z = np.dot(y, y)
        self._append_opt_log(A1, B1, lambda_param, z)
        # print(f"+++++++++++++++++++++++++++++++++++++++++++")
        return z
    
    def saddle_point_optimization_fixed_point(
        self, x0: np.ndarray
    ) -> Tuple[complex, complex, complex, float, float, float, float]:
        """
        方法 A：解析 λ_min + 设备端二分法 + 阻尼不动点迭代（Picard）求鞍点参数。

        Parameters:
        -----------
        x0 : ndarray
            初始猜测 [A1_imag, B1]

        Returns:
        --------
        tuple
            (A1, A2, A3, B1, B2, B3, lambda) - 优化的鞍点参数
        """
        A_imag = float(x0[0])
        B_real = float(x0[1])
        target_n = 2.0 * float(self.S)
        j_scale = max(abs(self.J1plus), abs(self.J2plus), abs(self.J3plus), 0.5)

        k1_jax = jnp.asarray(self.k1, dtype=jnp.float64)
        k2_jax = jnp.asarray(self.k2, dtype=jnp.float64)
        bond_tab_jax = jnp.asarray(self.bond_tab)
        spin_n = 1

        self.iteration_count = 0
        self.best_value = float("inf")
        best_state = (1j * A_imag, B_real, 0.0)
        converged = False

        print("\n" + "=" * 60)
        print(f"开始鞍点参数优化 (方法 A: fixed_point, mixing={self.mixing:g})")
        print("=" * 60)
        print(f"初始猜测: A1={1j * A_imag:.6f}, B1={B_real:.6f}")
        print("-" * 60)
        self._init_opt_log()

        lam_opt = 0.0
        for step in range(1, self.fp_maxiter + 1):
            self.iteration_count = step
            A1 = 1j * A_imag
            B1 = B_real

            # 1. 构建 λ=0 时的 H0(k)
            H0 = Ham_jax(
                0.0, k1_jax, k2_jax,
                A1, A1, A1, B1, B1, B1,
                0.0, self.h,
                self.J1plus, self.J2plus, self.J3plus,
                bond_tab_jax, spin_n, self.bond_n,
            )

            # 2. 解析下界 + 设备端二分求 λ，满足 <n(λ)> = 2S
            lam_jax, Ubov, ek, n_val_jax = _solve_lambda_bisection_jax(
                H0, target_n, self.beta, j_scale,
                spin_n=spin_n, finite_temp=self.finite_temp,
            )
            lam_opt = float(lam_jax)
            n_val = float(n_val_jax)

            # 3. 与方法 B 完全相同的 saddle_point_sum_jax 计算自洽场 (AA, BB)
            _, AA, BB, _ = saddle_point_sum_jax(
                Ubov, k1_jax, k2_jax,
                self.J1plus, self.J2plus, self.J3plus,
                bond_tab_jax, spin_n, self.bond_n,
                ek=ek, beta=self.beta, finite_temp=self.finite_temp,
            )
            A_new_imag = float(np.imag(complex(AA)))
            B_new = float(np.real(BB))

            dA = A_new_imag - A_imag
            dB = B_new - B_real
            err = max(abs(dA), abs(dB))
            obj = dA * dA + dB * dB
            self._append_opt_log(A1, B1, lam_opt, obj)

            if obj < self.best_value:
                self.best_value = obj
                best_state = (1j * A_new_imag, B_new, lam_opt)

            if step == 1 or step % 10 == 0 or err < self.fp_tol:
                print(
                    f"  [Step {step:3d}] A1={1j * A_imag:.6f}, B1={B_real:.6f}, "
                    f"lambda={lam_opt:.6f}, <n>={n_val:.8f}, err={err:.3e}"
                )

            if err < self.fp_tol:
                converged = True
                A_imag = A_new_imag
                B_real = B_new
                break

            # 阻尼混合更新
            A_imag = (1.0 - self.mixing) * A_imag + self.mixing * A_new_imag
            B_real = (1.0 - self.mixing) * B_real + self.mixing * B_new

        if converged:
            A1 = 1j * A_imag
            B1 = B_real
            # 在收敛后的 (A1, B1) 上做一次最终精确 λ 求解
            H0 = Ham_jax(
                0.0, k1_jax, k2_jax,
                A1, A1, A1, B1, B1, B1,
                0.0, self.h,
                self.J1plus, self.J2plus, self.J3plus,
                bond_tab_jax, spin_n, self.bond_n,
            )
            lam_jax, _, _, n_final = _solve_lambda_bisection_jax(
                H0, target_n, self.beta, j_scale,
                spin_n=spin_n, finite_temp=self.finite_temp,
            )
            lam_opt = float(lam_jax)
        else:
            print(
                f"  [WARNING] 方法 A 在 {self.fp_maxiter} 轮内未达到容差 {self.fp_tol:.1e}，"
                f"返回最小残差解 (obj={self.best_value:.3e})；若在临界区震荡可减小 --mixing 或改用 --solver nelder_mead"
            )
            A1, B1, lam_opt = best_state
            n_final = target_n

        print("-" * 60)
        print("优化完成 (方法 A: fixed_point):")
        print(f"  总迭代步数: {self.iteration_count}")
        print(f"  收敛状态: {'成功' if converged else '未完全收敛'}")
        print(f"  最终残差平方 obj: {self.best_value:.6e}")
        print(f"  最终粒子数 <n>: {float(n_final):.10f} (目标: {target_n:.1f})")
        print("=" * 60 + "\n")

        A2 = A3 = A1
        B2 = B3 = B1
        print("Optimized A1:", A1)
        print("Optimized B1:", B1)
        return A1, A2, A3, B1, B2, B3, lam_opt

    def saddle_point_optimization_nelder_mead(
        self, x0: np.ndarray
    ) -> Tuple[complex, complex, complex, complex, complex, complex, float]:
        """
        方法 B（默认）：fsolve + trust-constr + Nelder-Mead 鞍点优化主函数。
        """
        # 用于跟踪优化进度
        self.iteration_count = 0
        self.best_value = float('inf')
        
        def objective_with_progress(x):
            """带进度显示的目标函数"""
            self.iteration_count += 1
            obj_value = self.saddle_point_eq_auxiliary_fields(x)
            
            # 更新最佳值
            if obj_value < self.best_value:
                self.best_value = obj_value
                print(f"  [Iteration {self.iteration_count}] New best: A1={1j*x[0]:.6f}, B1={x[1]:.6f}, obj={obj_value:.6e}")
            elif self.iteration_count % 10 == 0:
                print(f"  [Iteration {self.iteration_count}] Current: A1={1j*x[0]:.6f}, B1={x[1]:.6f}, obj={obj_value:.6e}")

            
            
            return obj_value

        # 使用 scipy 优化（无约束，因为约束已在内部 saddle_point_eq_auxiliary_fields 中处理）
        print("\n" + "="*60)
        print("开始鞍点参数优化 (方法 B: nelder_mead)")
        print("="*60)
        print(f"初始猜测: A1={1j*x0[0]:.6f}, B1={x0[1]:.6f}")
        print("-"*60)
        self._init_opt_log()
        
        result = opt.minimize(
                objective_with_progress,
                x0,
                method='Nelder-Mead',  # 使用 Nelder-Mead，不需要梯度
                options={'xatol': 1e-8, 'fatol': 1e-8, 'maxiter': 1000, 'disp': True}
            )
        
        print("-"*60)
        print(f"优化完成 (方法 B: nelder_mead):")
        print(f"  总迭代次数: {self.iteration_count}")
        print(f"  函数评估次数: {result.nfev}")
        print(f"  收敛状态: {'成功' if result.success else '失败'}")
        print(f"  最终目标函数值: {result.fun:.6e}")
        if not result.success:
            print(f"  失败原因: {result.message}")
        print("="*60 + "\n")
        
        # 提取优化结果
        x_opt = result.x
        A1 = 1j * x_opt[0]
        A2 = A3 = A1
        B1 = x_opt[1]
        B2 = B3 = B1
        print("Optimized A1:", A1)
        print("Optimized B1:", B1)
        
        # 计算最优lambda
        x0_lambda = self.saddle_point_gapless_condition(A1, B1)
        lambda_opt = self.saddle_point_optimization_number(x0_lambda + 0.01, A1, B1)
        
        return A1, A2, A3, B1, B2, B3, lambda_opt

    def saddle_point_optimization(
        self, x0: np.ndarray, solver: Optional[str] = None
    ) -> Tuple[complex, complex, complex, complex, complex, complex, float]:
        """
        鞍点优化主入口（按 solver 分派至方法 B 或方法 A，默认方法 B: nelder_mead）。
        
        Parameters:
        -----------
        x0 : ndarray
            初始猜测 [A1_imag, B1]
        solver : str, optional
            求解器名称: "nelder_mead"（方法 B，默认）或 "fixed_point"（方法 A）
            
        Returns:
        --------
        tuple
            (A1, A2, A3, B1, B2, B3, lambda) - 优化的鞍点参数
        """
        chosen = self.solver if solver is None else solver
        if chosen not in VALID_SOLVERS:
            raise ValueError(f"未知求解器 '{chosen}'，可选: {VALID_SOLVERS}")
        if chosen == "fixed_point":
            return self.saddle_point_optimization_fixed_point(x0)
        return self.saddle_point_optimization_nelder_mead(x0)

def optimize_saddle_point(k1: np.ndarray, k2: np.ndarray, h: float,
                         x0: np.ndarray, S: float = 0.5,
                         J1plus: float = 0.5, J2plus: float = 0.5, J3plus: float = 0.5,
                         bond_tab: np.ndarray = None, bond_n: int = 1, spin_n: int = 1,
                         mode: str = "zero_temp", beta: float = 100.0,
                         solver: str = "nelder_mead", mixing: float = 0.5) -> Tuple[complex, complex, complex, complex, complex, complex, float]:
    """
    便利函数：执行鞍点优化
    
    Parameters:
    -----------
    k1, k2 : ndarray
        动量网格
    h : float
        对称破缺场
    x0 : ndarray
        初始猜测 [A1_imag, B1]
    S : float
        自旋量子数
    J1plus, J2plus, J3plus : float
        交换耦合参数
    bond_tab : ndarray
        键表
    bond_n : int
        键数量
    spin_n : int
        自旋数量
    mode : str
        执行模式: "zero_temp"（默认）, "finite_temp", "gaussian"
    beta : float
        逆温度 β = 1/T（仅 mode="finite_temp" 生效）
    solver : str
        求解方法: "nelder_mead"（默认，方法 B）或 "fixed_point"（方法 A）
    mixing : float
        方法 A 的阻尼混合系数（默认 0.5）
    Returns:
    --------
    tuple
        优化的鞍点参数
    """
    if bond_tab is not None:
        bond_tab = convert_bond_table_to_jax_array(bond_tab)

    # 设置全局参数
    print("Setting global parameters for optimization...")
    set_global_params(J1plus=J1plus, J2plus=J2plus, J3plus=J3plus, bond_tab=bond_tab, bond_n=bond_n, spin_n=spin_n)
    
    # 创建优化器
    optimizer = SaddlePointOptimizer(S=S, J1plus=J1plus, J2plus=J2plus, J3plus=J3plus,
                                     bond_tab=bond_tab, bond_n=bond_n, spin_n=spin_n,
                                     mode=mode, beta=beta, solver=solver, mixing=mixing)
    optimizer.set_lattice(k1, k2, h)

    print(f"Starting saddle point optimization (solver={solver})...")
    x_opt = optimizer.saddle_point_optimization(x0)
    print("Optimization complete: ", x_opt)
    
    return x_opt