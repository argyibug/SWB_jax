"""
三角格子动量路径工具

从 spectral_calculation.py 中剥离出的、与物理模型无关的路径构建函数。
仅依赖 numpy，供 JAX 计算流程复用。
"""

import numpy as np
from typing import Optional, Tuple


TRIANGULAR_RECIPROCAL_BASIS = np.array(
    [
        [2 * np.pi, -2 * np.pi / np.sqrt(3)],
        [0.0, 4 * np.pi / np.sqrt(3)],
    ],
    dtype=float,
)


def build_k_path(
    high_symmetry_points: list,
    labels: list,
    n_points: int,
    reciprocal_basis: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    构建高对称点路径

    Parameters:
    -----------
    high_symmetry_points : list
        高对称点列表，每个元素是[kx, ky]（倒格矢分数坐标）
    labels : list
        高对称点标签
    n_points : int
        每段路径的点数
    reciprocal_basis : ndarray, optional
        形状 (2, 2) 的倒格矢矩阵（行向量为 b1, b2）。
        若提供，则沿路径的 k_distances 按倒空间笛卡尔距离计算；否则按输入坐标欧氏距离计算。

    Returns:
    --------
    tuple
        (k_path, k_distances, k_tick_positions) - k路径，距离，标记位置
    """
    n_segments = len(high_symmetry_points) - 1
    k_path = []
    k_distances = []
    k_tick_positions = []

    distance = 0.0

    def _to_metric_point(pt: np.ndarray) -> np.ndarray:
        if reciprocal_basis is None:
            return pt
        return pt @ reciprocal_basis

    for i in range(n_segments):
        start_point = np.array(high_symmetry_points[i], dtype=float)
        end_point = np.array(high_symmetry_points[i + 1], dtype=float)

        if i == 0:
            k_tick_positions.append(distance)

        # 生成路径点
        for j in range(n_points):
            if i == n_segments - 1 and j == n_points - 1:
                # 最后一个点
                point = end_point
            else:
                t = j / n_points
                point = (1 - t) * start_point + t * end_point

            k_path.append(point)
            k_distances.append(distance)

            if j < n_points - 1:
                # 计算到下一个点的倒空间笛卡尔距离
                next_t = (j + 1) / n_points
                next_point = (1 - next_t) * start_point + next_t * end_point
                distance += np.linalg.norm(_to_metric_point(next_point) - _to_metric_point(point))
            elif i < n_segments - 1:
                # 补齐当前段最后一个采样点到段终点（下一段起点）的步长
                distance += np.linalg.norm(_to_metric_point(end_point) - _to_metric_point(point))

        # 添加段结束点的标记位置
        k_tick_positions.append(distance)

    return np.array(k_path), np.array(k_distances), k_tick_positions


def get_triangular_lattice_path(L1: int = 10) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    获取三角格子的标准高对称点路径（距离按倒空间笛卡尔度量计算）

    Returns:
    --------
    tuple
        (k_path, k_distances, k_tick_positions) - 标准三角格子路径
    """
    # 三角格子的高对称点（倒格矢分数坐标）
    high_symmetry_points = [
        [0.5, -0.25],    # X
        [0.5, 0],        # M
        [0, 0],          # Γ
        [2/3, 1/3],      # K'
        [1/2, 1/2],      # M
        [0, 0.25],       # Y
        [1/3, 2/3]       # K
    ]

    labels = ['X', 'M', 'Γ', "K'", 'M', 'Y', 'K']

    return build_k_path(
        high_symmetry_points,
        labels,
        L1 * L1,
        reciprocal_basis=TRIANGULAR_RECIPROCAL_BASIS,
    )


def convert_to_cartesian_coordinates(k_path: np.ndarray) -> np.ndarray:
    """
    将倒格矢分数坐标转换为晶格基矢投影动量 (k1, k2) = (k·a1, k·a2) = 2π * k_frac，
    与 Ham_jax 中 kr = k1 * idx_ij_x + k2 * idx_ij_y 的动量约定完全一致。

    Parameters:
    -----------
    k_path : ndarray
        分数坐标中的k路径

    Returns:
    --------
    ndarray
        晶格投影动量 (k1, k2) 路径
    """
    # 三角格子的正格矢与倒格矢
    a1 = np.array([1, 0])
    a2 = np.array([0.5, np.sqrt(3)/2])
    b_matrix = TRIANGULAR_RECIPROCAL_BASIS
    a_matrix = np.array([a1, a2])
    t_matrix = b_matrix @ a_matrix.T  # = 2π * I_2

    return np.asarray(k_path, dtype=float) @ t_matrix
