"""
主运行脚本 - Spectra计算流程 (JAX GPU加速版本)

Author: ZhouChk
JAX优化: GPU加速批量计算
"""

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import time
from typing import Tuple, Optional

# 导入各个模块
from IO import set_global_params
from bogoliubov_transform_jax import Bogoliubov_transform_2_jax
from spectral_calculation_jax import calculate_spectral_jax_vectorized
from lattice_utils import get_triangular_lattice_path, convert_to_cartesian_coordinates
from visualization import plot_dispersion, plot_spectral_intensity, plot_multiple_spectral_channels
from IO import write_results_to_file, read_results_from_file
import IO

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

def run_spectra_calculation_jax(L1: int,
                            A1: complex,
                            A2: complex,
                            A3: complex,
                            B1: complex,
                            B2: complex,
                            B3: complex,
                            lambda_param: float,
                            verbose: bool = True,
                            device: str = "auto",
                            beta: float = 100.0,
                            eta: float = 0.01,
                            d_omega: float = 0.01,
                            max_omega: float = 2.0,
                            mode: str = "zero_temp",
                            batch_size: int = 200):
    
    # 设置计算设备
    set_device_config(device)
    
    if verbose:
        print(f"执行模式: {mode}" + (f" (beta={beta}, T={1.0/beta:.4f})" if mode == "finite_temp" else " (T=0)"))
        print("步骤1: 设置系统参数")
    
    # 模型参数
    J1xy = J2xy = J3xy = 1.0
    J1z = J2z = J3z = 1.0  # 各向同性
    S = 0.5
    
    # 计算组合参数
    J1plus = (J1z + J1xy) / 2
    J2plus = (J2z + J2xy) / 2
    J3plus = (J3z + J3xy) / 2
    
    # 磁序参数
    Q1 = 2*np.pi/3
    Q2 = 4*np.pi/3
    
    # 晶格参数
    L2 = L1
    k1_1d = 2*np.pi/L1 * np.arange(L1)
    k2_1d = 2*np.pi/L2 * np.arange(L2)
    k1_2d, k2_2d = np.meshgrid(k1_1d, k2_1d, indexing='ij')
    k1 = k1_2d.flatten()
    k2 = k2_2d.flatten()
    Nsites = len(k1)
    h = 1.0 / Nsites

    [bond_tab, n_spin, n_bond] = IO.read_bond_table(filepath='bond.log')
    bond_tab_numeric = IO.convert_bond_table_to_jax_array(bond_tab)
    bond_tab_jax = jnp.asarray(bond_tab_numeric)
    
    # 设置全局参数
    
    set_global_params(J1plus=J1plus, J2plus=J2plus, J3plus=J3plus, bond_tab=bond_tab, bond_n=n_bond, spin_n=n_spin)
    if verbose:
        print(f"  晶格大小: {L1}x{L2}, 总格点数: {Nsites}")
        print(f"  交换耦合: J1={J1xy}, J2={J2xy}, J3={J3xy}")
        print(f"  自旋: S={S}")
    
    dispersion_success = False
    spectral_success = False


    # 计算色散关系
    if verbose:
        print("\n步骤3: 计算色散关系 (JAX GPU加速)")
    
    # 获取高对称点路径
    try:
        k_path, k_distances, k_tick_positions = get_triangular_lattice_path(L1)
        k_cartesian = convert_to_cartesian_coordinates(k_path)
        
        # 对于L1=10: n_points≈50, L1=20: n_points≈100, L1=50: n_points≈250
        n_points = min(len(k_cartesian), max(50, 5 * L1))
        indices = np.linspace(0, len(k_cartesian)-1, n_points, dtype=int)
        
        # 批量处理所有k点 (JAX加速)
        k_path_selected = k_cartesian[indices]
        kx_batch = jnp.array(k_path_selected[:, 0])
        ky_batch = jnp.array(k_path_selected[:, 1])
        
        if verbose:
            print(f"  批量计算 {n_points} 个k点...")
        
        # 使用JAX批量Bogoliubov变换计算本征值 (返回2个值: Ubov, ek)
        _, ek_batch = Bogoliubov_transform_2_jax(
            0, kx_batch, ky_batch, A1, A2, A3, B1, B2, B3, lambda_param, h,
            J1plus, J2plus, J3plus,
            bond_tab=bond_tab_jax,
            spin_n=n_spin,
            bond_n=n_bond,
            
        )

        print(f"A1={A1}, A2={A2}, A3={A3}, B1={B1}, B2={B2}, B3={B3}")
        print(f"lambda_param={lambda_param}, h={h}, J1plus={J1plus}, J2plus={J2plus}, J3plus={J3plus}")
        # 转换为NumPy用于绘图
        eigenvalues = np.array(ek_batch[:, :2])  # 取前两个能带
        print(f"  计算得到的前两个能带: {eigenvalues}")
        
        # 绘制色散关系
        import os
        os.makedirs('results', exist_ok=True)
        fig1 = plot_dispersion(
            k_distances[indices], eigenvalues, 
            k_tick_positions, ['X', 'M', 'Γ', "K'", 'M', 'Y', 'K'],
            title="Spinon Dispersion",
            save_path=f"results/dispersion_L{L1}.png"
        )
        
        if verbose:
            print("  色散关系计算完成并保存")
        dispersion_success = True
            
    except Exception as e:
        print(f"  色散关系计算失败: {e}")
    
    # 计算光谱函数
    if verbose:
        print(f"\n步骤4: 计算光谱函数 (模式: {mode})")
    
    if mode == "finite_temp":
        file_suffix = f"_ft_beta{beta:g}"
    elif mode == "gaussian":
        file_suffix = "_gaussian"
    else:
        file_suffix = ""
    
    try:
        # 光谱参数 - omega密度可以保持固定，k点密度随色散关系一致
        omega_max = max_omega
        d_omega = d_omega
        n_omega = int(omega_max / d_omega)
        
        omega_idx = np.linspace(0.01, omega_max, n_omega)
        
        # 使用与色散关系完全相同的k点（密度随L1增加）
        k_path_spectral = k_cartesian[indices]  # 使用相同的indices
        k_distances_spectral = k_distances[indices]  # 使用相同的k距离
        
        if verbose:
            print(f"  使用 {len(k_path_spectral)} 个k点, {n_omega} 个频率点进行光谱计算")
        
        # 定义实验室系通道（在 120° xy 平面序下，Sxx_lab == Syy_lab）
        channel_sx = np.array([[1, 0, 0],
                               [0, 0, 0],
                               [0, 0, 0]], dtype=float)
        channel_sz = np.array([[0, 0, 0],
                               [0, 0, 0],
                               [0, 0, 1]], dtype=float)
        
        if verbose:
            print(f"  计算 Sx_Channel (= Sy_Channel, 实验室系面内通道)...")
        spec_sx = calculate_spectral_jax_vectorized(
            k_path_spectral, omega_idx, eta, channel_sx,
            A1, A2, A3, B1, B2, B3, lambda_param, h,
            k1, k2, Q1, Q2,
            J1plus, J2plus, J3plus,
            batch_size=batch_size, beta=beta, mode=mode,
        )
        
        if verbose:
            print(f"  计算 Sz_Channel (实验室系面外通道)...")
        spec_sz = calculate_spectral_jax_vectorized(
            k_path_spectral, omega_idx, eta, channel_sz,
            A1, A2, A3, B1, B2, B3, lambda_param, h,
            k1, k2, Q1, Q2,
            J1plus, J2plus, J3plus,
            batch_size=batch_size, beta=beta, mode=mode,
        )
        
        # 实验室系中 S^{xx} = S^{yy}，总结构因子 S = S^{xx} + S^{yy} + S^{zz} = 2 S^{xx} + S^{zz}
        spec_sx_T = np.asarray(spec_sx.T)
        spec_sz_T = np.asarray(spec_sz.T)
        spec_sy_T = spec_sx_T.copy()
        spec_tot_T = 2.0 * spec_sx_T + spec_sz_T
        
        channel_names = ['Sx_Channel', 'Sz_Channel', 'Sy_Channel', 'Total_Channel']
        spectral_data_list = [spec_sx_T, spec_sz_T, spec_sy_T, spec_tot_T]
        
        # 统一物理归一化下的色标范围（对照 Thermal2024 Fig. 4 & 5: 单通道 0~2, 总谱 0~3）
        intensity_ranges = [(0, 2.0), (0, 2.0), (0, 2.0), (0, 3.0)]
        
        spectral_fig_path = f"results/spectral_L{L1}{file_suffix}.png"
        fig2 = plot_multiple_spectral_channels(
            k_distances_spectral, omega_idx,
            spectral_data_list, channel_names,
            k_tick_positions, ['X', 'M', 'Γ', "K'", 'M', 'Y', 'K'],
            main_title=f"Spectral Intensity (L={L1}, mode={mode})",
            omega_range=(0, omega_max),
            intensity_ranges=intensity_ranges,
            save_path=spectral_fig_path
        )
        
        # 保存光谱数据到文件
        for i, name in enumerate(channel_names):
            channel_data = spectral_data_list[i]  # (omega, k)
            spectral_output = {
                'k_path': k_path_spectral,  # (n_points, 2)
                'k_distances': k_distances_spectral,  # (n_points,)
                'omega_idx': omega_idx,  # (n_omega,)
                'spectral_intensity': channel_data,  # (n_omega, n_points)
                'k_tick_positions': k_tick_positions,
                'k_tick_labels': ['X', 'M', 'Γ', "K'", 'M', 'Y', 'K'],
                'mode': mode,
                'beta': beta,
            }
           
            # 使用numpy保存
            spectral_file = f'results/spectral_{name}_L{L1}{file_suffix}.dat'
            np.savez(spectral_file, **spectral_output)
            
            if verbose:
                print(f"  {name} 光谱数据已保存到 {spectral_file}.npz")
        if verbose:
            print(f"  光谱函数计算完成并保存至 {spectral_fig_path}")
        spectral_success = True
            
    except Exception as e:
        print(f"  光谱函数计算失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 保存高对称点索引到文件
    try:
        k_tick_labels = ['X', 'M', 'Γ', "K'", 'M', 'Y', 'K']
        k_indices = []
        
        # 根据 k_distances 和 k_tick_positions 找出对应的索引
        for pos in k_tick_positions:
            # 找最接近的k点索引
            idx = np.argmin(np.abs(k_distances_spectral - pos))
            k_indices.append(idx)
        
        # 保存到文件
        with open(f'results/k_indx_L{L1}.dat', 'w') as f:
            f.write("# High Symmetry Points K-indices\n")
            f.write("# Format: Label Index\n")
            for label, idx in zip(k_tick_labels, k_indices):
                f.write(f"{label} {idx}\n")
        
        if verbose:
            print(f"高对称点索引已保存到 results/k_indx_L{L1}.dat")
    except Exception as e:
        print(f"保存高对称点索引失败: {e}")
    
    if verbose:
        if dispersion_success and spectral_success:
            print("\n计算完成！")
            print(f"结果已保存为 results/dispersion_L{L1}.png 和 results/spectral_L{L1}{file_suffix}.png")
        elif dispersion_success and not spectral_success:
            print("\n计算结束：色散完成，光谱失败。")
            print(f"已保存色散图: results/dispersion_L{L1}.png")
        elif not dispersion_success and spectral_success:
            print("\n计算结束：色散失败，光谱完成。")
            print(f"已保存光谱图: results/spectral_L{L1}{file_suffix}.png")
        else:
            print("\n计算结束：色散与光谱均未成功完成。")
    
    return {
        'saddle_point': (A1, A2, A3, B1, B2, B3, lambda_param),
        'system_params': {
            'L1': L1, 'L2': L2, 'Nsites': Nsites,
            'J1xy': J1xy, 'J2xy': J2xy, 'J3xy': J3xy, 'S': S
        }
    }

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='SWB系统光谱计算')
    parser.add_argument('--L1', type=int, default=5, help='晶格大小 (默认: 5)')
    parser.add_argument('--mode', type=str, default='zero_temp',
                       choices=['zero_temp', 'finite_temp', 'gaussian'],
                       help='执行模式: zero_temp(默认,零温SP), finite_temp(有限温SP), gaussian(零温SP+1/N高斯修正)')
    parser.add_argument('--beta', type=float, default=100.0, help='逆温度 β=1/T，仅 finite_temp 模式生效 (默认: 100.0)')
    parser.add_argument('--eta', type=float, default=0.01, help='频率展宽 (默认: 0.01)')
    parser.add_argument('--domega', type=float, default=0.01, help='频率步长 (默认: 0.01)')
    parser.add_argument('--max_omega', type=float, default=2.0, help='最大频率 (默认: 2.0)')
    parser.add_argument('--batch_size', type=int, default=200, help='每批处理的频率点数 (默认: 200)')
    parser.add_argument('--quiet', action='store_true', help='安静模式')
    parser.add_argument('--load', type=str, default='', help='从文件加载鞍点结果 (默认: 按模式与L1自动选择)')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'gpu', 'cpu'],
                       help='计算设备: auto(自动), gpu(强制GPU), cpu(强制CPU) (默认: auto)')
    
    args = parser.parse_args()
    
    # 如果未指定加载路径，根据模式与 L1 生成默认路径
    if not args.load:
        if args.mode == 'finite_temp':
            args.load = f'results/swb_L{args.L1}_beta{args.beta:g}.dat'
        else:
            args.load = f'results/swb_L{args.L1}.dat'
    
    print("三角格子反铁磁体光谱计算")
    print("=" * 50)
    
    # 加载鞍点优化结果
    try:
        A1, A2, A3, B1, B2, B3, lambda_param = read_results_from_file(args.load)
        print("\n加载的鞍点优化结果:")
        print(f"  A1 = {np.real(A1):.6f}+{np.imag(A1):.6f}i")
        print(f"  A2 = {np.real(A2):.6f}+{np.imag(A2):.6f}i")
        print(f"  A3 = {np.real(A3):.6f}+{np.imag(A3):.6f}i")
        print(f"  B1 = {np.real(B1):.6f}+{np.imag(B1):.6f}i")
        print(f"  B2 = {np.real(B2):.6f}+{np.imag(B2):.6f}i")
        print(f"  B3 = {np.real(B3):.6f}+{np.imag(B3):.6f}i")
        print(f"  lambda = {lambda_param:.6f}")
        print()
    except FileNotFoundError:
        print(f"\n错误: 文件 '{args.load}' 不存在")
        if args.mode == 'finite_temp':
            print(f"请先运行: python run_swb_calculation_jax.py --L1 {args.L1} --mode finite_temp --beta {args.beta:g}")
        else:
            print(f"请先运行: python run_swb_calculation_jax.py --L1 {args.L1} --mode {args.mode}")
        return
    except Exception as e:
        print(f"\n读取文件失败: {e}")
        return
    
    # 运行光谱计算
    result = run_spectra_calculation_jax(
        L1=args.L1, 
        A1=A1, A2=A2, A3=A3, 
        B1=B1, B2=B2, B3=B3, 
        lambda_param=lambda_param, 
        verbose=not args.quiet,
        device=args.device,
        beta=args.beta,
        eta=args.eta,
        d_omega=args.domega,
        max_omega=args.max_omega,
        mode=args.mode,
        batch_size=args.batch_size,
    )
    
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main()