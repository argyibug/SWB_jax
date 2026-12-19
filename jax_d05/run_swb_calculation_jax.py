"""
主运行脚本 - SWB计算流程

Author: ZhouChk
"""

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import time
from typing import Tuple, Optional

# 启用64位精度
jax.config.update("jax_enable_x64", True)

def set_device_config(device_type: str = "auto"):
    """
    设置 JAX 计算设备
    
    Parameters:
    -----------
    device_type : str
        设备类型 - "auto", "gpu", "cpu"
    """
    if device_type == "cpu":
        jax.config.update('jax_platform_name', 'cpu')
        print(f"🔧 强制使用 CPU 进行计算")
    elif device_type == "gpu":
        # 检查 GPU 是否可用（需要在设置平台之前检查）
        try:
            # 先尝试获取 GPU 设备
            gpu_devices = [d for d in jax.devices() if d.platform == 'gpu']
            if gpu_devices:
                jax.config.update('jax_platform_name', 'gpu')
                print(f"🚀 强制使用 GPU 进行计算")
            else:
                print("⚠️ GPU 不可用，自动回退到 CPU")
                jax.config.update('jax_platform_name', 'cpu')
        except:
            print("⚠️ GPU 检测失败，自动回退到 CPU")
            jax.config.update('jax_platform_name', 'cpu')
    else:  # auto
        # 让 JAX 自动选择最佳设备
        try:
            gpu_devices = [d for d in jax.devices() if d.platform == 'gpu']
            if gpu_devices:
                print(f"🚀 自动选择: 使用 GPU 进行计算")
            else:
                print(f"🔧 自动选择: 使用 CPU 进行计算")
        except:
            print(f"🔧 自动选择: 使用 CPU 进行计算")
    
    # 显示当前设备信息
    print(f"当前默认后端: {jax.default_backend()}")
    print(f"可用设备: {jax.devices()}")
    print()

# 导入各个模块 - 使用JAX版本
from IO import set_global_params
from saddle_point_optimization_jax import optimize_saddle_point
from bogoliubov_transform_jax import Bogoliubov_transform_2_jax
from spectral_calculation_jax import calculate_spectral_jax_vectorized
from lattice_utils import get_triangular_lattice_path, convert_to_cartesian_coordinates
from visualization import plot_dispersion, plot_spectral_intensity, plot_multiple_spectral_channels
from IO import write_results_to_file, read_results_from_file, create_bond_table_file, convert_bond_table_to_jax_array

def run_complete_calculation(
    L1: int = 10,
    verbose: bool = True,
    device: str = "auto",
    mode: str = "zero_temp",
    beta: float = 100.0,
    solver: str = "nelder_mead",
    mixing: float = 0.5,
):
    """
    运行完整的SWB鞍点计算
    
    Parameters:
    -----------
    L1 : int
        晶格大小 (使用较小值以便测试)
    verbose : bool
        是否打印详细信息
    device : str
        计算设备 - "auto", "gpu", "cpu"
    mode : str
        执行模式 - "zero_temp"（默认，零温）, "finite_temp"（有限温）, "gaussian"（零温，供高斯修正使用）
    beta : float
        逆温度 β = 1/T（仅 mode="finite_temp" 生效）
    solver : str
        鞍点求解方法 - "nelder_mead"（默认，方法 B）或 "fixed_point"（方法 A：解析 λ_min + 二分法 + 阻尼不动点）
    mixing : float
        方法 A 的阻尼混合系数 α ∈ (0, 1]（默认 0.5）
    """
    
    # 设置计算设备
    set_device_config(device)
    
    if verbose:
        print("开始完整的SWB计算")
        print(f"执行模式: {mode}" + (f" (beta={beta}, T={1.0/beta:.4f})" if mode == "finite_temp" else " (T=0)"))
        print(f"鞍点求解器: {solver}" + (f" (mixing={mixing:g})" if solver == "fixed_point" else " (默认方法 B)"))
        print("=" * 50)
    
    # 1. 设置系统参数
    if verbose:
        print("步骤1: 设置系统参数")
    
    # 模型参数
    J1xy = J2xy = J3xy = 1.0
    J1z = J2z = J3z = 1.0  # 各向同性
    S = 0.5
    
    # 计算组合参数
    J1plus = (J1z + J1xy) / 2
    J2plus = (J2z + J2xy) / 2
    J3plus = (J3z + J3xy) / 2
    
    # 晶格参数
    L2 = L1
    k1_1d = 2*np.pi/L1 * np.arange(L1)
    k2_1d = 2*np.pi/L2 * np.arange(L2)
    k1_2d, k2_2d = np.meshgrid(k1_1d, k2_1d, indexing='ij')
    k1 = k1_2d.flatten()
    k2 = k2_2d.flatten()
    Nsites = len(k1)
    h = 1 / Nsites
    
    # 读取晶格信息
    [bond_tab, n_spin, n_bond] = create_bond_table_file(unit_vector_filepath='unit_vector.in', cellspin_filepath='cellspin.in')
    bond_tab = convert_bond_table_to_jax_array(bond_tab)

    # 设置全局参数
    set_global_params(J1plus=J1plus, J2plus=J2plus, J3plus=J3plus, bond_tab=bond_tab, bond_n=n_bond, spin_n=n_spin)
    
    if verbose:
        print(f"  晶格大小: {L1}x{L2}, 总格点数: {Nsites}")
        print(f"  交换耦合: J1={J1xy}, J2={J2xy}, J3={J3xy}")
        print(f"  自旋: S={S}")
    
    # 2. 鞍点优化
    if verbose:
        print("\n步骤2: 鞍点优化")
    
    x0 = np.array([0.54, 0.3])  # 初始猜测
    
    start_time = time.time()
    try:
        result = optimize_saddle_point(
            k1, k2, h, x0,
            S=S, J1plus=J1plus, J2plus=J2plus, J3plus=J3plus,
            bond_tab=bond_tab, bond_n=n_bond, spin_n=n_spin,
            mode=mode, beta=beta, solver=solver, mixing=mixing,
        )
        A1, A2, A3, B1, B2, B3, lambda_param = result
        optimization_time = time.time() - start_time
        
        if verbose:
            print(f"  优化完成 (用时: {optimization_time:.2f}秒)")
            print(f"  A1 = {np.imag(A1):.6f}i")
            print(f"  B1 = {B1:.6f}")
            print(f"  lambda = {lambda_param:.6f}")
            
    except Exception as e:
        print(f"  鞍点优化失败: {e}")
        print("  使用预设参数继续计算")
        
        A1 = A2 = A3 = 0.49126303j
        B1 = 0.22640955
        B2 = B1
        B3 = B1
        lambda_param = 0.94176189
    
    # 保存结果到文件
    import os
    os.makedirs('results', exist_ok=True)
    if mode == "finite_temp":
        out_file = f'results/swb_L{L1}_beta{beta:g}.dat'
    else:
        out_file = f'results/swb_L{L1}.dat'
    write_results_to_file(out_file, A1, A2, A3, B1, B2, B3, lambda_param)
    
    return A1, A2, A3, B1, B2, B3, lambda_param

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='SWB系统计算')
    parser.add_argument('--L1', type=int, default=5, help='晶格大小 (默认: 5)')
    parser.add_argument('--mode', type=str, default='zero_temp',
                       choices=['zero_temp', 'finite_temp', 'gaussian'],
                       help='执行模式: zero_temp(默认,零温), finite_temp(有限温), gaussian(零温,供1/N高斯修正使用)')
    parser.add_argument('--beta', type=float, default=100.0, help='逆温度 β=1/T，仅 finite_temp 模式生效 (默认: 100.0)')
    parser.add_argument('--solver', type=str, default='nelder_mead',
                       choices=['nelder_mead', 'fixed_point'],
                       help='鞍点求解方法: nelder_mead(默认, 方法B: fsolve+trust-constr+Nelder-Mead), fixed_point(方法A: 解析λ_min+二分法+阻尼不动点)')
    parser.add_argument('--mixing', type=float, default=0.5,
                       help='方法 A (fixed_point) 阻尼不动点混合因子 α ∈ (0, 1] (默认: 0.5)')
    parser.add_argument('--quiet', action='store_true', help='安静模式')
    parser.add_argument('--load', type=str, help='从文件加载结果 (例如: results/swb.dat)')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'gpu', 'cpu'],
                       help='计算设备: auto(自动), gpu(强制GPU), cpu(强制CPU) (默认: auto)')
    
    args = parser.parse_args()
    
    # 如果指定了加载文件，读取并显示结果
    if args.load:
        try:
            A1, A2, A3, B1, B2, B3, lambda_param = read_results_from_file(args.load)
            print("\n加载的优化结果:")
            print(f"  A1 = {np.real(A1):.6f}+{np.imag(A1):.6f}i")
            print(f"  A2 = {np.real(A2):.6f}+{np.imag(A2):.6f}i")
            print(f"  A3 = {np.real(A3):.6f}+{np.imag(A3):.6f}i")
            print(f"  B1 = {np.real(B1):.6f}+{np.imag(B1):.6f}i")
            print(f"  B2 = {np.real(B2):.6f}+{np.imag(B2):.6f}i")
            print(f"  B3 = {np.real(B3):.6f}+{np.imag(B3):.6f}i")
            print(f"  lambda = {lambda_param:.6f}")
            return
        except FileNotFoundError:
            print(f"错误: 文件 '{args.load}' 不存在")
            return
        except Exception as e:
            print(f"读取文件失败: {e}")
            return
    
    print("三角格子反铁磁体自旋子系统计算")
    print("=" * 50)
    
    result = run_complete_calculation(
        L1=args.L1,
        verbose=not args.quiet,
        device=args.device,
        mode=args.mode,
        beta=args.beta,
        solver=args.solver,
        mixing=args.mixing,
    )
    
    print("\n" + "=" * 50)
    print("计算完成！")

if __name__ == "__main__":
    main()