"""
鞍点优化模块

Author: ZhouChk
"""

import numpy as np
import jax
import jax.numpy as jnp
import nlopt
from typing import Tuple, Optional, Callable, List
import scipy.optimize as opt
from bogoliubov_transform_jax import Bogoliubov_transform_2_jax, Bogoliubov_constraint_jax, saddle_point_sum_jax
from IO import set_global_params
from IO import convert_bond_table_to_jax_array

VALID_MODES = ("zero_temp", "finite_temp", "gaussian")


class SaddlePointOptimizer:
    """鞍点优化器类（支持零温、有限温、高斯修正三种执行模式）"""
    
    def __init__(self, S: float = 0.5, J1plus: float = 0.5, J2plus: float = 0.5, J3plus: float = 0.5,
                 bond_tab: np.ndarray = None, bond_n: int = 1, spin_n: int = 1,
                 mode: str = "zero_temp", beta: float = 100.0):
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
        """
        if mode not in VALID_MODES:
            raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")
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
    
    def saddle_point_optimization(self, x0: np.ndarray) -> Tuple[complex, complex, complex, complex, complex, complex, float]:
        """
        鞍点优化主函数
        
        Parameters:
        -----------
        x0 : ndarray
            初始猜测 [A1_imag, B1]
            
        Returns:
        --------
        tuple
            (A1, A2, A3, B1, B2, B3, lambda) - 优化的鞍点参数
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
        # 目标函数
        # def objective(x, grad):
        #     if grad.size > 0:
        #         # 数值梯度
        #         eps = 1e-8
        #         f0 = self.saddle_point_eq_auxiliary_fields(x)
        #         for i in range(len(x)):
        #             x_plus = x.copy()
        #             x_plus[i] += eps
        #             grad[i] = (self.saddle_point_eq_auxiliary_fields(x_plus) - f0) / eps
        #     return self.saddle_point_eq_auxiliary_fields(x)
        
        # # 使用nlopt优化
        # try:
        #     opt_nlopt = nlopt.opt(nlopt.LN_NELDERMEAD, 2)
        #     opt_nlopt.set_min_objective(objective)
        #     opt_nlopt.set_xtol_rel(1e-20)
        #     opt_nlopt.set_ftol_rel(1e-20)
        #     opt_nlopt.set_maxeval(10000)
            
        #     x_opt = opt_nlopt.optimize(x0)
        # except:
        #     # 备选: 使用scipy优化
        #     print("NLopt failed, using scipy optimization")
        #     result = opt.minimize(
        #         self.saddle_point_eq_auxiliary_fields,
        #         x0,
        #         # method='Nelder-Mead',
        #         method='SLSQP',
        #         options={'xatol': 1e-20, 'fatol': 1e-20, 'maxiter': 10000}
        #     )
        #     x_opt = result.x
        
        # 使用 scipy 优化（无约束，因为约束已在内部 saddle_point_eq_auxiliary_fields 中处理）
        print("\n" + "="*60)
        print("开始鞍点参数优化 (A1, B1)")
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
        print(f"优化完成:")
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

def optimize_saddle_point(k1: np.ndarray, k2: np.ndarray, h: float,
                         x0: np.ndarray, S: float = 0.5,
                         J1plus: float = 0.5, J2plus: float = 0.5, J3plus: float = 0.5,
                         bond_tab: np.ndarray = None, bond_n: int = 1, spin_n: int = 1,
                         mode: str = "zero_temp", beta: float = 100.0) -> Tuple[complex, complex, complex, complex, complex, complex, float]:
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
                                     mode=mode, beta=beta)
    optimizer.set_lattice(k1, k2, h)

    # A1 = 0.567 * 1j
    # A2 = 0.567 * 1j
    # A3 = 0.567 * 1j
    # B1 = 0.3
    # B2 = -0.3
    # B3 = 0.3
    # lambda_val=1.02808437
    
    # print("Constraint check:", optimizer.saddle_point_constraint(lambda_val, A1, B1))
    # print("=============================================")
    # lambda_val = optimizer.saddle_point_gapless_condition(A1, B1)
    # print("x0_lambda:", lambda_val)
    # print("=============================================")
    # lambda_opt = optimizer.saddle_point_optimization_number(lambda_val + 0.01, A1, B1)

    # res=Bogoliubov_constraint(0, k1, k2, A1, A2, A3, B1, B2, B3, lambda_val, 1/100)
    # print("=============================================")
    # de_lambda = optimizer.saddle_point_optimization_number(lambda_val+0.01, A1, B1)
    # print("de_lambda:", de_lambda)
    # res = optimizer.saddle_point_eq_auxiliary_fields(np.array([0.54, 0.31]))
    # print("res:", res)
    # print("=============================================")

    print("strarting saddle point optimization...")
    x_opt=optimizer.saddle_point_optimization(x0)
    # print("=============================================")
    print("Optimization complete: ", x_opt)
    
    return x_opt