"""
光谱计算模块 - JAX版本（支持GPU加速）

Author: ZhouChk
支持三种执行模式（均采用统一的物理归一化 S(q,ω) = (1/π) Im[χ_Matsubara]，满足 S=1/2 求和规则）:
1. mode="zero_temp"   (默认): 零温鞍点级(SP)计算，S = (1/π) Im[χ^{sp}_Matsubara]
2. mode="finite_temp" (6.1) : 有限温鞍点级(SP)计算，S = (1/π) * [1/(1-e^{-βω})] * Im[χ^{sp}_Matsubara]
3. mode="gaussian"    (6.2) : 零温鞍点 + 1/N 高斯涨落修正（PRB 98, 184403 Eqs. 40, 64, 65, 71, 72），
                              S = (1/π) Im[χ^{sp}_Matsubara + χ^{fl}_{II, Matsubara}]

实验室系自旋通道变换（120° xy 平面磁序）:
- S^{zz}_lab(q, ω) = χ̃^{zz}(q, ω)
- S^{xx}_lab(q, ω) = S^{yy}_lab(q, ω) = 1/4 [ χ̃^{+-}(q + Q, ω) + χ̃^{-+}(q - Q, ω) ]
  其中 u^+ = u_x + i u_y, u^- = u_x - i u_y, Q = (2π/3, 4π/3)（晶格投影坐标）。
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import IO
from typing import Tuple, Dict
from functools import partial
from bogoliubov_transform_jax import Bogoliubov_transform_jax_batch

VALID_MODES = ("zero_temp", "finite_temp", "gaussian")

# 三角格子 3 条正向近邻键（晶格基矢坐标，对应 bond.log 经 qr-π 平移后的统一约定）
_DELTAS_LAT = jnp.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]], dtype=jnp.float64)
_QR_EFF = jnp.array([jnp.pi / 3.0, jnp.pi / 3.0, jnp.pi / 3.0], dtype=jnp.float64)
# φ^†(q) = (W̄^A_{q,δ}, W^A_{-q,δ}, W̄^B_{q,δ}, W^B_{-q,δ}, λ_{-q}) 对应的左侧顶点索引映射
_LEFT_VERTEX_MAP = jnp.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12], dtype=jnp.int32)
# 零温下 16 组 (a, b) 能带对中 dn = n_B(se_k[b]) - n_B(se_kp[a]) != 0 的 8 组索引
_T0_A_IDX = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
_T0_B_IDX = jnp.array([2, 3, 2, 3, 0, 1, 0, 1], dtype=jnp.int32)
_T0_DN = jnp.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
_G_DIAG = jnp.array([1.0, 1.0, -1.0, -1.0], dtype=jnp.float64)


def _get_spin_operators() -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """返回局域系自旋算符矩阵 (ux, uy, uz, u+, u-)（4×4，基矢 (b_k↑, b_k↓, b†_{-k}↓, b†_{-k}↑)）。"""
    uz = 0.5 * jnp.array(
        [[1, 0, 0, 0],
         [0, -1, 0, 0],
         [0, 0, -1, 0],
         [0, 0, 0, 1]],
        dtype=jnp.complex128,
    )
    ux = 0.5 * jnp.array(
        [[0, 1, 0, 0],
         [1, 0, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 1, 0]],
        dtype=jnp.complex128,
    )
    uy = 0.5 * jnp.array(
        [[0, -1j, 0, 0],
         [1j, 0, 0, 0],
         [0, 0, 0, -1j],
         [0, 0, 1j, 0]],
        dtype=jnp.complex128,
    )
    u_plus = ux + 1j * uy
    u_minus = ux - 1j * uy
    return ux, uy, uz, u_plus, u_minus


@jax.jit
def build_internal_vertices_batch(
    kp1: jnp.ndarray,
    kp2: jnp.ndarray,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    J_vec: jnp.ndarray,
) -> jnp.ndarray:
    """
    批量构造 13 个辅助场内部顶点 v_α(k_left, k_right) = ∂G^{-1}/∂φ_α，
    形状 (Ns, 13, 4, 4)。

    13 个辅助场顺序（对应 PRB 98, 184403 p. 5 & p. 10）：
      0..2  : W^A_{q, δ}
      3..5  : W̄^A_{-q, δ}
      6..8  : W^B_{q, δ}
      9..11 : W̄^B_{-q, δ}
      12    : λ_q
    """
    Ns = k1.shape[0]
    # 相位: (Ns, 3)
    k_dot_d = k1[:, None] * _DELTAS_LAT[None, :, 0] + k2[:, None] * _DELTAS_LAT[None, :, 1]
    kp_dot_d = kp1[:, None] * _DELTAS_LAT[None, :, 0] + kp2[:, None] * _DELTAS_LAT[None, :, 1]

    km = k_dot_d - _QR_EFF[None, :]
    kpm = kp_dot_d - _QR_EFF[None, :]
    kp_ = k_dot_d + _QR_EFF[None, :]
    kpp = kp_dot_d + _QR_EFF[None, :]

    half_J = 0.5 * J_vec[None, :]  # (1, 3)

    v = jnp.zeros((Ns, 13, 4, 4), dtype=jnp.complex128)

    # 0..2: W^A_{q, δ}
    v = v.at[:, 0:3, 0, 2].set(-half_J * (jnp.exp(-1j * km) - jnp.exp(1j * kpm)))
    v = v.at[:, 0:3, 1, 3].set(-half_J * (jnp.exp(1j * kpp) - jnp.exp(-1j * kp_)))

    # 3..5: W̄^A_{-q, δ}
    v = v.at[:, 3:6, 2, 0].set(-half_J * (jnp.exp(1j * kpm) - jnp.exp(-1j * km)))
    v = v.at[:, 3:6, 3, 1].set(-half_J * (jnp.exp(-1j * kp_) - jnp.exp(1j * kpp)))

    # 6..8: W^B_{q, δ}
    v = v.at[:, 6:9, 0, 0].set(-half_J * jnp.exp(-1j * km))
    v = v.at[:, 6:9, 1, 1].set(-half_J * jnp.exp(-1j * kp_))
    v = v.at[:, 6:9, 2, 2].set(-half_J * jnp.exp(1j * kpm))
    v = v.at[:, 6:9, 3, 3].set(-half_J * jnp.exp(1j * kpp))

    # 9..11: W̄^B_{-q, δ}
    v = v.at[:, 9:12, 0, 0].set(half_J * jnp.exp(1j * kpm))
    v = v.at[:, 9:12, 1, 1].set(half_J * jnp.exp(1j * kpp))
    v = v.at[:, 9:12, 2, 2].set(half_J * jnp.exp(-1j * km))
    v = v.at[:, 9:12, 3, 3].set(half_J * jnp.exp(-1j * kp_))

    # 12: λ_q -> i * I_4
    eye4 = jnp.eye(4, dtype=jnp.complex128)
    v = v.at[:, 12, :, :].set(1j * eye4[None, :, :])

    return v


def _safe_bose_occ(beta_se: jnp.ndarray) -> jnp.ndarray:
    """数值安全的玻色占据数 n_B(x) = 1 / (exp(x) - 1)。"""
    x = jnp.clip(beta_se, -500.0, 500.0)
    x = jnp.where(jnp.abs(x) < 1e-12, jnp.where(x >= 0.0, 1e-12, -1e-12), x)
    return 1.0 / jnp.expm1(x)


@partial(jax.jit, static_argnames=("n_spin", "n_bond", "finite_temp"))
def _compute_local_bubble_sp_for_p(
    p1: float,
    p2: float,
    omega_array: jnp.ndarray,
    eta: float,
    opA: jnp.ndarray,
    opB: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    beta: float = 100.0,
    finite_temp: bool = False,
) -> jnp.ndarray:
    """
    计算单个动量 p 处、对整个 omega_array 的鞍点级局域自旋气泡 χ̃^{AB}_{sp, Matsubara}(p, ω+iη)。
    在固定 p 下仅做一次 Bogoliubov 变换（复用至全部 ω）：
    - finite_temp=True : 计算全部 4×4 = 16 组能带对（含热占据 n_B）
    - finite_temp=False: 零温快速路径，仅计算 8 组非零粒子-空穴通道（跳过 8 组 Δn=0 通道）
    """
    Ns = k1_all.shape[0]
    kp1 = k1_all + p1
    kp2 = k2_all + p2

    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        0.0, kp1, kp2,
        A1, A2, A3, B1, B2, B3, lambda_param, h,
        J1plus, J2plus, J3plus,
        bond_tab_jax, n_spin, n_bond,
    )

    se_k = eng_k * _G_DIAG[None, :]    # (Ns, 4)
    se_kp = eng_kp * _G_DIAG[None, :]  # (Ns, 4)

    # 利用 T_{k+p}^{(a)}、T_k^{(b)} 为秩 1 矩阵的恒等式:
    # Tr[T_{k+p}^{(a)} opA T_k^{(b)} opB] = g_a g_b <u_{k+p,a}|opA|u_{k,b}> <u_{k,b}|opB|u_{k+p,a}>
    M_A = jnp.einsum("kra,rs,ksb->kab", jnp.conj(U_kp), opA, U_k)  # (Ns, 4, 4)
    M_B = jnp.einsum("krb,rs,ksa->kab", jnp.conj(U_k), opB, U_kp)  # (Ns, 4, 4)

    if finite_temp:
        nb_k = _safe_bose_occ(beta * se_k)
        nb_kp = _safe_bose_occ(beta * se_kp)
        # dn_mats[k, a, b] = n_B(se_k[b]) - n_B(se_kp[a])
        dn_mats = nb_k[:, None, :] - nb_kp[:, :, None]  # (Ns, 4, 4)
        dE = se_kp[:, :, None] - se_k[:, None, :]       # (Ns, 4, 4)
        g_ab = _G_DIAG[None, :, None] * _G_DIAG[None, None, :]  # (1, 4, 4)
        weights = (0.5 / Ns) * g_ab * dn_mats * M_A * M_B  # (Ns, 4, 4)
        weights_flat = weights.reshape(-1)  # (Ns * 16,)
        dE_flat = dE.reshape(-1)            # (Ns * 16,)
    else:
        # 零温快速路径：仅 8 组粒子-空穴对具有非零 dn = ±1，且 g_a * g_b = -1
        dE_8 = se_kp[:, _T0_A_IDX] - se_k[:, _T0_B_IDX]  # (Ns, 8)
        M_A_8 = M_A[:, _T0_A_IDX, _T0_B_IDX]             # (Ns, 8)
        M_B_8 = M_B[:, _T0_A_IDX, _T0_B_IDX]             # (Ns, 8)
        weights_8 = -(0.5 / Ns) * _T0_DN[None, :] * M_A_8 * M_B_8  # (Ns, 8)
        weights_flat = weights_8.reshape(-1)  # (Ns * 8,)
        dE_flat = dE_8.reshape(-1)            # (Ns * 8,)

    # 向量化 GEMV 评估全部 ω: (B, P) @ (P,) -> (B,)
    inv_denom = 1.0 / (omega_array[:, None] + 1j * eta + dE_flat[None, :])
    return inv_denom @ weights_flat


@partial(jax.jit, static_argnames=("n_spin", "n_bond"))
def _compute_local_gaussian_for_p(
    p1: float,
    p2: float,
    omega_array: jnp.ndarray,
    eta: float,
    opA: jnp.ndarray,
    opB: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    gauge_reg: float = 1e-10,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    计算单个动量 p 处、对整个 omega_array 的零温鞍点磁化率与 1/N 高斯涨落修正:
        (chi_sp_mats, chi_fl_mats)
    满足（PRB 98, 184403 Eqs. 40, 65, 71, 72）:
      - S^{(2)}(p, z) = Π_0 - Π(p, z)（13×13 复非厄米涨落矩阵）
      - χ^{fl}_{II}(p, z) = Λ_R(p, z)^T [S^{(2)}(p, z) + ε I]^{-1} Λ_L(p, z)
      - S^{(2)} φ_0^R = 0（规范零模）且 χ^{sp}_{ch} + χ^{fl}_{ch} = 0（电荷磁化率精确抵消）
    """
    Ns = k1_all.shape[0]
    kp1 = k1_all + p1
    kp2 = k2_all + p2

    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        0.0, kp1, kp2,
        A1, A2, A3, B1, B2, B3, lambda_param, h,
        J1plus, J2plus, J3plus,
        bond_tab_jax, n_spin, n_bond,
    )

    se_k = eng_k * _G_DIAG[None, :]    # (Ns, 4)
    se_kp = eng_kp * _G_DIAG[None, :]  # (Ns, 4)

    J_vec = jnp.array([J1plus, J2plus, J3plus], dtype=jnp.float64)
    vR = build_internal_vertices_batch(kp1, kp2, k1_all, k2_all, J_vec)  # (Ns, 13, 4, 4)
    v_k_kp = build_internal_vertices_batch(k1_all, k2_all, kp1, kp2, J_vec)
    vL = v_k_kp[:, _LEFT_VERTEX_MAP, :, :]  # (Ns, 13, 4, 4)

    # 零温下 16 组 (a, b) 中仅 8 组粒子-空穴对有非零 dn = ±1，且 g_a * g_b = -1
    dE_8 = se_kp[:, _T0_A_IDX] - se_k[:, _T0_B_IDX]  # (Ns, 8)
    # 有效预因子: (0.5 / Ns) * (g_a * g_b) * dn_mats = -(0.5 / Ns) * _T0_DN
    pref_8 = -(0.5 / Ns) * jnp.broadcast_to(_T0_DN[None, :], (Ns, 8))  # (Ns, 8)

    U_kp_sel = U_kp[:, :, _T0_A_IDX]  # (Ns, 4, 8)
    U_k_sel = U_k[:, :, _T0_B_IDX]    # (Ns, 4, 8)

    # 秩 1 矩阵元投影: (Ns, 8) 与 (Ns, 8, 13)
    M_A = jnp.einsum("krp,rs,ksp->kp", jnp.conj(U_kp_sel), opA, U_k_sel)
    M_B = jnp.einsum("krp,rs,ksp->kp", jnp.conj(U_k_sel), opB, U_kp_sel)
    M_R = jnp.einsum("krp,kjrs,ksp->kpj", jnp.conj(U_kp_sel), vR, U_k_sel)
    M_L = jnp.einsum("krp,kirs,ksp->kpi", jnp.conj(U_k_sel), vL, U_kp_sel)

    # 展平 k 与 8 个粒子-空穴通道为 P = Ns * 8
    dE_flat = dE_8.reshape(-1)        # (P,)
    pref_flat = pref_8.reshape(-1)    # (P,)
    M_A_flat = M_A.reshape(-1)        # (P,)
    M_B_flat = M_B.reshape(-1)        # (P,)
    M_L_flat = M_L.reshape(-1, 13)    # (P, 13)
    M_R_flat = M_R.reshape(-1, 13)    # (P, 13)

    # 裸涨落矩阵 Π_0 = diag(J1, J2, J3, J1, J2, J3, J1, J2, J3, J1, J2, J3, 0)
    pi0_diag = jnp.concatenate([J_vec, J_vec, J_vec, J_vec, jnp.array([0.0], dtype=jnp.float64)])
    Pi0_reg = jnp.diag(pi0_diag).astype(jnp.complex128) + gauge_reg * jnp.eye(13, dtype=jnp.complex128)

    # 预组合与 ω 无关的矩阵元张量，以单次批量 GEMM 替代 vmap 逐频缩并
    M_AB_flat = M_A_flat * M_B_flat                                            # (P,)
    M_AL_flat = M_A_flat[:, None] * M_L_flat                                   # (P, 13)
    M_BR_flat = M_B_flat[:, None] * M_R_flat                                   # (P, 13)
    M_LR_flat = (M_L_flat[:, :, None] * M_R_flat[:, None, :]).reshape(-1, 169) # (P, 169)

    c_p = pref_flat[None, :] / (omega_array[:, None] + 1j * eta + dE_flat[None, :])  # (B, P)
    chi_sp = c_p @ M_AB_flat                                                         # (B,)
    Lam_L = c_p @ M_AL_flat                                                          # (B, 13)
    Lam_R = c_p @ M_BR_flat                                                          # (B, 13)
    Pi = (c_p @ M_LR_flat).reshape(-1, 13, 13)                                       # (B, 13, 13)
    S2 = Pi0_reg[None, :, :] - Pi                                                    # (B, 13, 13)
    x = jnp.linalg.solve(S2, Lam_L[..., None])[..., 0]                               # (B, 13)
    chi_fl = jnp.sum(Lam_R * x, axis=-1)                                             # (B,)
    return chi_sp, chi_fl


@partial(jax.jit, static_argnames=("n_spin", "n_bond", "finite_temp"))
def _scan_local_bubble_sp_over_p(
    p_array: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    opA: jnp.ndarray,
    opB: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    beta: float = 100.0,
    finite_temp: bool = False,
) -> jnp.ndarray:
    """使用 jax.lax.scan 在设备端遍历整条动量路径 p_array (kpath_len, 2)，消除 Python 循环调度开销。"""
    def scan_body(_, p_vec):
        chi_w = _compute_local_bubble_sp_for_p(
            p_vec[0], p_vec[1], omega_array, eta, opA, opB,
            A1, A2, A3, B1, B2, B3, lambda_param, h,
            k1_all, k2_all, J1plus, J2plus, J3plus,
            bond_tab_jax, n_spin, n_bond, U_k, eng_k,
            beta=beta, finite_temp=finite_temp,
        )
        return None, chi_w

    _, chi_all = jax.lax.scan(scan_body, None, p_array)
    return chi_all


@partial(jax.jit, static_argnames=("n_spin", "n_bond"))
def _scan_local_gaussian_over_p(
    p_array: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    opA: jnp.ndarray,
    opB: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    gauge_reg: float = 1e-10,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """使用 jax.lax.scan 在设备端遍历整条动量路径计算零温 SP + 1/N 高斯涨落修正。"""
    def scan_body(_, p_vec):
        chi_sp_w, chi_fl_w = _compute_local_gaussian_for_p(
            p_vec[0], p_vec[1], omega_array, eta, opA, opB,
            A1, A2, A3, B1, B2, B3, lambda_param, h,
            k1_all, k2_all, J1plus, J2plus, J3plus,
            bond_tab_jax, n_spin, n_bond, U_k, eng_k,
            gauge_reg=gauge_reg,
        )
        return None, (chi_sp_w, chi_fl_w)

    _, (chi_sp_all, chi_fl_all) = jax.lax.scan(scan_body, None, p_array)
    return chi_sp_all, chi_fl_all


def calculate_spectral_single_omega(
    omega: float, kpath: jnp.ndarray, eta: float,
    channel: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    beta: float = 100.0,
    mode: str = "zero_temp",
    Q1: float = 2 * np.pi / 3,
    Q2: float = 4 * np.pi / 3,
) -> jnp.ndarray:
    """
    单频率光谱函数包装（保留兼容接口，内部委托给向量化核心函数）。

    Returns:
    --------
    jnp.ndarray
        光谱强度，形状 (kpath_len,)
    """
    spec_2d = _calculate_spectral_core(
        kpath=jnp.asarray(kpath, dtype=jnp.float64),
        omega_array=jnp.array([omega], dtype=jnp.float64),
        eta=eta,
        channel=np.asarray(channel, dtype=float),
        A1=A1, A2=A2, A3=A3, B1=B1, B2=B2, B3=B3,
        lambda_param=lambda_param, h=h,
        k1_all=jnp.asarray(k1_all, dtype=jnp.float64),
        k2_all=jnp.asarray(k2_all, dtype=jnp.float64),
        Q1=Q1, Q2=Q2,
        J1plus=J1plus, J2plus=J2plus, J3plus=J3plus,
        bond_tab_jax=bond_tab_jax, n_spin=n_spin, n_bond=n_bond,
        U_k=U_k, eng_k=eng_k,
        batch_size=1, beta=beta, mode=mode,
    )
    return spec_2d[:, 0]


def _calculate_spectral_core(
    kpath: jnp.ndarray,
    omega_array: jnp.ndarray,
    eta: float,
    channel: np.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    Q1: float, Q2: float,
    J1plus: float, J2plus: float, J3plus: float,
    bond_tab_jax: jnp.ndarray, n_spin: int, n_bond: int,
    U_k: jnp.ndarray, eng_k: jnp.ndarray,
    batch_size: int = 200,
    beta: float = 100.0,
    mode: str = "zero_temp",
) -> jnp.ndarray:
    """核心多模式光谱计算，使用设备端 lax.scan 遍历动量路径，返回形状 (kpath_len, omega_len)。"""
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")

    _, _, uz, u_plus, u_minus = _get_spin_operators()

    w_zz = float(np.real(channel[2, 2]))
    w_inplane = float(np.real(channel[0, 0] + channel[1, 1]))

    kpath_jax = jnp.asarray(kpath, dtype=jnp.float64)
    kpath_len = kpath_jax.shape[0]
    omega_array = jnp.asarray(omega_array, dtype=jnp.float64)
    omega_len = omega_array.shape[0]
    batch_size = max(1, int(batch_size))

    finite_temp = (mode == "finite_temp")
    if finite_temp:
        # 有限温涨落-耗散因子 1 / (1 - exp(-beta * omega))
        bw = jnp.clip(beta * omega_array, 1e-12, 500.0)
        fdt_factor = 1.0 / (-jnp.expm1(-bw))  # (omega_len,)

    # 按 batch_size 分批评估 ω，同时在设备端用 lax.scan 一次性扫完整个动量路径
    def _eval_path_over_omega_batches(p_array, opA, opB):
        chunks = []
        for start_idx in range(0, omega_len, batch_size):
            end_idx = min(start_idx + batch_size, omega_len)
            w_batch = omega_array[start_idx:end_idx]
            if mode == "gaussian":
                chi_sp_b, chi_fl_b = _scan_local_gaussian_over_p(
                    p_array, w_batch, eta, opA, opB,
                    A1, A2, A3, B1, B2, B3, lambda_param, h,
                    k1_all, k2_all, J1plus, J2plus, J3plus,
                    bond_tab_jax, n_spin, n_bond, U_k, eng_k,
                )
                chunks.append(chi_sp_b + chi_fl_b)
            else:
                chi_sp_b = _scan_local_bubble_sp_over_p(
                    p_array, w_batch, eta, opA, opB,
                    A1, A2, A3, B1, B2, B3, lambda_param, h,
                    k1_all, k2_all, J1plus, J2plus, J3plus,
                    bond_tab_jax, n_spin, n_bond, U_k, eng_k,
                    beta=beta, finite_temp=finite_temp,
                )
                chunks.append(chi_sp_b)
        return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=1)

    chi_tot = jnp.zeros((kpath_len, omega_len), dtype=jnp.complex128)

    # 1. 面外 zz 通道: χ^{zz}_lab(q) = χ̃^{zz}(q)
    if w_zz != 0.0:
        chi_zz = _eval_path_over_omega_batches(kpath_jax, uz, uz)
        chi_tot = chi_tot + w_zz * chi_zz

    # 2. 面内 xx / yy 通道: χ^{xx}_lab(q) = χ^{yy}_lab(q) = 1/4 [χ̃^{+-}(q+Q) + χ̃^{-+}(q-Q)]
    if w_inplane != 0.0:
        Q_shift = jnp.array([Q1, Q2], dtype=jnp.float64)
        chi_pm = _eval_path_over_omega_batches(kpath_jax + Q_shift[None, :], u_plus, u_minus)
        chi_mp = _eval_path_over_omega_batches(kpath_jax - Q_shift[None, :], u_minus, u_plus)
        chi_inplane = 0.25 * (chi_pm + chi_mp)
        chi_tot = chi_tot + w_inplane * chi_inplane

    # 三种模式统一采用物理动态结构因子归一化（与 Thermal2024 Eq. 21, 24 一致）:
    # - zero_temp  : S(q,ω) = (1/π) Im[χ^{sp}_Matsubara]
    # - finite_temp: S(q,ω) = (1/π) * [1 / (1 - e^{-βω})] * Im[χ^{sp}_Matsubara]
    # - gaussian   : S(q,ω) = (1/π) Im[χ^{sp+fl}_Matsubara]
    if mode == "finite_temp":
        return fdt_factor[None, :] * (jnp.imag(chi_tot) / jnp.pi)
    return jnp.imag(chi_tot) / jnp.pi


def calculate_spectral_jax_vectorized(
    kpath: jnp.ndarray, omega_array: jnp.ndarray,
    eta: float, channel: jnp.ndarray,
    A1: complex, A2: complex, A3: complex,
    B1: float, B2: float, B3: float,
    lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    Q1: float, Q2: float,
    J1plus: float, J2plus: float, J3plus: float,
    batch_size: int = 200, beta: float = 100.0,
    mode: str = "zero_temp",
) -> jnp.ndarray:
    """
    分批计算光谱函数 - JAX版本（支持 zero_temp / finite_temp / gaussian 三种模式）

    Parameters:
    -----------
    kpath : jnp.ndarray
        k路径，形状 (kpath_len, 2)（晶格投影坐标 k1, k2）
    omega_array : jnp.ndarray
        频率数组 (omega_len,)
    eta : float
        展宽参数
    channel : jnp.ndarray
        通道矩阵 (3, 3)，对角元分别对应实验室系 (Sxx, Syy, Szz) 权重
    batch_size : int
        每批处理的频率数（默认 200，可根据显存调整）
    beta : float
        逆温度 β = 1/T（仅 mode="finite_temp" 生效）
    mode : str
        执行模式: "zero_temp"（默认）, "finite_temp", "gaussian"

    Returns:
    --------
    jnp.ndarray
        光谱函数 (kpath_len, omega_len)
    """
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式 '{mode}'，可选: {VALID_MODES}")

    [bond_tab, n_spin, n_bond] = IO.read_bond_table(filepath='bond.log')
    bond_tab_numeric = IO.convert_bond_table_to_jax_array(bond_tab)
    bond_tab_jax = jnp.asarray(bond_tab_numeric)

    n_spin = 1
    k1_jax = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_jax = jnp.asarray(k2_all, dtype=jnp.float64)

    U_k, eng_k = Bogoliubov_transform_jax_batch(
        0.0, k1_jax, k2_jax,
        A1, A2, A3, B1, B2, B3, lambda_param, h,
        J1plus, J2plus, J3plus,
        bond_tab=bond_tab_jax,
        spin_n=n_spin,
        bond_n=n_bond,
    )

    return _calculate_spectral_core(
        kpath=jnp.asarray(kpath, dtype=jnp.float64),
        omega_array=jnp.asarray(omega_array, dtype=jnp.float64),
        eta=float(eta),
        channel=np.asarray(channel, dtype=float),
        A1=A1, A2=A2, A3=A3, B1=B1, B2=B2, B3=B3,
        lambda_param=lambda_param, h=h,
        k1_all=k1_jax, k2_all=k2_jax,
        Q1=float(Q1), Q2=float(Q2),
        J1plus=float(J1plus), J2plus=float(J2plus), J3plus=float(J3plus),
        bond_tab_jax=bond_tab_jax, n_spin=n_spin, n_bond=n_bond,
        U_k=U_k, eng_k=eng_k,
        batch_size=int(batch_size), beta=float(beta), mode=mode,
    )


def verify_gaussian_identities(
    q1: float, q2: float, omega: float, eta: float,
    A1: complex, B1: float, lambda_param: float, h: float,
    k1_all: jnp.ndarray, k2_all: jnp.ndarray,
    J1plus: float = 1.0, J2plus: float = 1.0, J3plus: float = 1.0,
    gauge_reg: float = 1e-10,
) -> Dict[str, float]:
    """
    数值校验 1/N 高斯涨落矩阵的两个精确物理恒等式（PRB 98, 184403 p. 9-10）:
      1. 规范零模: || S^{(2)}(q, ω+iη) · φ_0^R(q, ω+iη) || ≈ 0
      2. 电荷磁化率精确抵消: | χ^{sp}_{ch} + χ^{fl}_{ch} | ≈ O(gauge_reg)
    """
    [bond_tab, _, n_bond] = IO.read_bond_table(filepath='bond.log')
    bond_tab_jax = jnp.asarray(IO.convert_bond_table_to_jax_array(bond_tab))
    k1_jax = jnp.asarray(k1_all, dtype=jnp.float64)
    k2_jax = jnp.asarray(k2_all, dtype=jnp.float64)

    A2 = A3 = A1
    B2 = B3 = B1
    U_k, eng_k = Bogoliubov_transform_jax_batch(
        0.0, k1_jax, k2_jax, A1, A2, A3, B1, B2, B3,
        lambda_param, h, J1plus, J2plus, J3plus, bond_tab_jax, 1, n_bond,
    )
    kp1 = k1_jax + q1
    kp2 = k2_jax + q2
    U_kp, eng_kp = Bogoliubov_transform_jax_batch(
        0.0, kp1, kp2, A1, A2, A3, B1, B2, B3,
        lambda_param, h, J1plus, J2plus, J3plus, bond_tab_jax, 1, n_bond,
    )

    u_ch = jnp.eye(4, dtype=jnp.complex128)
    chi_ch_sp, chi_ch_fl = _compute_local_gaussian_for_p(
        q1, q2, jnp.array([omega], dtype=jnp.float64), eta, u_ch, u_ch,
        A1, A2, A3, B1, B2, B3, lambda_param, h,
        k1_jax, k2_jax, J1plus, J2plus, J3plus,
        bond_tab_jax, 1, n_bond, U_k, eng_k, gauge_reg=gauge_reg,
    )

    # 显式构建无正则化的 S^{(2)} 以验证规范零模 S^{(2)} φ_0^R = 0
    Ns = k1_jax.shape[0]
    se_k = eng_k * _G_DIAG[None, :]
    se_kp = eng_kp * _G_DIAG[None, :]
    J_vec = jnp.array([J1plus, J2plus, J3plus], dtype=jnp.float64)
    vR = build_internal_vertices_batch(kp1, kp2, k1_jax, k2_jax, J_vec)
    vL = build_internal_vertices_batch(k1_jax, k2_jax, kp1, kp2, J_vec)[:, _LEFT_VERTEX_MAP, :, :]
    dE_8 = se_kp[:, _T0_A_IDX] - se_k[:, _T0_B_IDX]
    pref_8 = -(0.5 / Ns) * jnp.broadcast_to(_T0_DN[None, :], (Ns, 8))
    U_kp_sel = U_kp[:, :, _T0_A_IDX]
    U_k_sel = U_k[:, :, _T0_B_IDX]
    M_R = jnp.einsum("krp,kjrs,ksp->kpj", jnp.conj(U_kp_sel), vR, U_k_sel).reshape(-1, 13)
    M_L = jnp.einsum("krp,kirs,ksp->kpi", jnp.conj(U_k_sel), vL, U_kp_sel).reshape(-1, 13)
    c_p = pref_8.reshape(-1) / (omega + 1j * eta + dE_8.reshape(-1))
    Pi = (M_L * c_p[:, None]).T @ M_R
    Pi0 = jnp.diag(jnp.concatenate([J_vec, J_vec, J_vec, J_vec, jnp.array([0.0])])).astype(jnp.complex128)
    S2 = Pi0 - Pi

    A_r = float(np.imag(A1))
    B_r = float(np.real(B1))
    qd = -(q1 * _DELTAS_LAT[:, 0] + q2 * _DELTAS_LAT[:, 1])
    z = omega + 1j * eta
    phi_R = jnp.concatenate([
        1j * (1.0 + jnp.exp(1j * qd)) * (-1j * A_r),
        -1j * (1.0 + jnp.exp(1j * qd)) * (1j * A_r),
        1j * (1.0 - jnp.exp(1j * qd)) * (-B_r),
        -1j * (1.0 - jnp.exp(1j * qd)) * (B_r),
        jnp.array([-z], dtype=jnp.complex128),
    ])

    zero_mode_norm = float(jnp.linalg.norm(S2 @ phi_R))
    charge_residual = float(jnp.abs(chi_ch_sp[0] + chi_ch_fl[0]))
    return {
        "zero_mode_residual": zero_mode_norm,
        "charge_cancellation_residual": charge_residual,
        "chi_ch_sp": complex(chi_ch_sp[0]),
        "chi_ch_fl": complex(chi_ch_fl[0]),
    }
