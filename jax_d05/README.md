# 三角格子反铁磁体 Schwinger Boson 计算程序 (`jax_d05`)

基于 JAX（支持 CPU/GPU 加速与双精度 `float64`/`complex128`）的二维三角格子 $S=1/2$ 反铁磁体 Schwinger Boson 平均场理论（SBMFT）及 $1/N$ 高斯涨落修正计算程序包。

---

## 核心功能

- **三种统一物理归一化模式（`--mode`）**（统一归一化为动态结构因子 $S(\mathbf{q}, \omega) = \frac{1}{\pi}\mathrm{Im}[\chi_{\text{Matsubara}}]$，满足 $S=1/2$ 求和规则）：
  - `zero_temp`（默认）：零温鞍点 + 零温鞍点级（SP）动态结构因子。
  - `finite_temp`：有限温鞍点（含热占据权重 $\coth(\beta\varepsilon_{\mathbf{k}}/2)$）+ 有限温 SP 光谱（含全部 16 组能带对与涨落-耗散因子 $\frac{1}{1-e^{-\beta\omega}}$）。
  - `gaussian`：复用零温鞍点参数，加入 13 个辅助场的 $1/N$ 高斯涨落（RPA）修正 $\chi^{\mathrm{fl}}_{II} = \Lambda_R^T (\Pi_0 - \Pi + \varepsilon I)^{-1}\Lambda_L$，消除 SP 伪模并恢复单磁振子束缚态极点（对应 Ghioldi et al., PRB 98, 184403）。
- **两种鞍点求解器（`--solver`）**：
  - `nelder_mead`（默认，方法 B）：`fsolve` + `trust-constr` + Nelder–Mead 通用残差优化器。
  - `fixed_point`（方法 A）：解析正定下界 $\lambda_{\min} = -\min_{\mathbf{k}}\mu_{\min}(H_0)$ + 设备端 `jax.lax.while_loop` 单调二分法 + 阻尼不动点迭代（Picard），大尺寸 $L$ 下速度提升数十倍。
- **实验室系自旋通道完整变换（120° $xy$ 平面磁序）**：
  - 面外通道：$S^{zz}_{\mathrm{lab}}(\mathbf{q},\omega) = \tilde{\chi}^{zz}(\mathbf{q},\omega)$
  - 面内通道：$S^{xx}_{\mathrm{lab}}(\mathbf{q},\omega) = S^{yy}_{\mathrm{lab}}(\mathbf{q},\omega) = \frac{1}{4}\bigl[\tilde{\chi}^{+-}(\mathbf{q}+\mathbf{Q},\omega) + \tilde{\chi}^{-+}(\mathbf{q}-\mathbf{Q},\omega)\bigr]$
  - 总动态结构因子：$S_{\mathrm{tot}} = 2 S^{xx}_{\mathrm{lab}} + S^{zz}_{\mathrm{lab}}$
- **JAX 性能优化**：
  - 向量化键哈密顿量构建（`build_bond_matrix_vec` 替代逐键循环）与 `eigvalsh` 厄米特征值分解；
  - 零温 SP 8 通道快速路径、高斯模式批量 GEMM 缩并、设备端 `jax.lax.scan` 动量路径扫描；
  - 默认频率批大小 `batch_size=200`，显著降低主机-设备调度开销。

---

## 环境依赖与安装

主要依赖见 [requirements.txt](requirements.txt)，详细步骤见 [INSTALL_GUIDE.md](INSTALL_GUIDE.md)：

- Python >= 3.10
- `jax`（CPU 或 CUDA GPU 版本）
- `numpy`, `scipy`, `matplotlib`, `seaborn`, `nlopt`

```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装 JAX（按需二选一）
pip install "jax[cpu]"     # CPU 版本
pip install "jax[cuda12]"  # NVIDIA CUDA 12 GPU 版本
```

---

## 快速开始

### 1. 运行三种物理模式

```bash
# 1. 默认模式：零温鞍点 + 零温 SP 光谱
python run_swb_calculation_jax.py --L1 20 --mode zero_temp
python run_spectra_calculation_jax.py --L1 20 --mode zero_temp

# 2. 有限温模式：例如 T = 0.1J (beta = 10)
python run_swb_calculation_jax.py --L1 20 --mode finite_temp --beta 10
python run_spectra_calculation_jax.py --L1 20 --mode finite_temp --beta 10

# 3. 零温 1/N 高斯涨落修正模式（自动复用零温鞍点文件 results/swb_L20.dat）
python run_spectra_calculation_jax.py --L1 20 --mode gaussian
```

### 2. 选择鞍点求解器（方法 B vs 方法 A）

```bash
# 默认使用方法 B (nelder_mead: fsolve + trust-constr + Nelder-Mead)
python run_swb_calculation_jax.py --L1 20 --mode zero_temp

# 使用方法 A (fixed_point: 解析 λ_min + 二分法 + 阻尼不动点迭代，适合大尺寸 L 或批量扫温)
python run_swb_calculation_jax.py --L1 20 --mode zero_temp --solver fixed_point --mixing 0.5
python run_swb_calculation_jax.py --L1 20 --mode finite_temp --beta 10 --solver fixed_point
```

| 求解器 (`--solver`) | 算法原理 | 特点与适用场景 |
| :--- | :--- | :--- |
| `nelder_mead`（**默认**，方法 B） | `fsolve` 寻下界 + `trust-constr` 求 $\lambda$ + Nelder–Mead 最小化残差 | 通用黑盒优化，适合相变临界区或非吸引型鞍点等不动点易震荡场景 |
| `fixed_point`（方法 A） | 解析下界 $\lambda_{\min}$ + `lax.while_loop` 二分求 $\lambda$ + 阻尼不动点更新 | 速度快 20–100 倍，精度高，适合常规相区、大晶格（$L\ge 20$）及多参数/多温度扫描；若在临界区震荡可适当减小 `--mixing`（如 `0.2`） |

### 3. 光谱后处理与单点谱线绘图

```bash
# 绘制指定通道的二维热力图与所有高对称点一维谱线
python plot_spectral_analysis.py --L1 20 --channel Total_Channel --plot-all

# 指定已保存的有限温或高斯修正数据文件
python plot_spectral_analysis.py --L1 20 --channel Sz_Channel --load results/spectral_Sz_Channel_L20_gaussian.dat.npz
```

---

## 命令行参数说明

### `run_swb_calculation_jax.py`（鞍点计算）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--L1` | `5` | 晶格线性尺寸（总格点数 $N_s = L_1^2$） |
| `--mode` | `zero_temp` | 执行模式：`zero_temp` / `finite_temp` / `gaussian` |
| `--solver` | `nelder_mead` | 鞍点求解器：`nelder_mead`（默认，方法 B）/ `fixed_point`（方法 A） |
| `--mixing` | `0.5` | 方法 A 阻尼混合系数 $\alpha \in (0, 1]$ |
| `--beta` | `100.0` | 逆温度 $\beta = 1/T$（仅 `finite_temp` 模式生效） |
| `--device` | `auto` | 计算设备：`auto` / `gpu` / `cpu` |
| `--load` | 无 | 读取并打印已有鞍点文件（如 `results/swb_L20.dat`） |
| `--quiet` | `False` | 安静模式，减少控制台输出 |

### `run_spectra_calculation_jax.py`（色散与光谱计算）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--L1` | `5` | 晶格线性尺寸 |
| `--mode` | `zero_temp` | 执行模式：`zero_temp` / `finite_temp` / `gaussian` |
| `--beta` | `100.0` | 逆温度 $\beta = 1/T$（仅 `finite_temp` 模式生效） |
| `--eta` | `0.01` | 频率展宽 $\eta$ |
| `--domega` | `0.01` | 频率步长 $\Delta\omega$ |
| `--max_omega` | `2.0` | 最大计算频率 $\omega_{\max}$ |
| `--batch_size` | `200` | 每批并行处理的频率点数（显存紧张时可适当调小） |
| `--load` | 自动推断 | 鞍点文件路径（默认按 `--mode` 与 `--L1` 自动匹配） |
| `--device` | `auto` | 计算设备：`auto` / `gpu` / `cpu` |
| `--quiet` | `False` | 安静模式 |

---

## 输出文件约定

所有计算输出默认保存在 `results/` 目录下：

- **鞍点参数文件**：
  - 零温 / 高斯模式：`results/swb_L{L1}.dat`
  - 有限温模式：`results/swb_L{L1}_beta{beta}.dat`
  - 优化轨迹日志：`opt.log`
- **色散与光谱图像**（统一物理归一化色标：单通道 `[0, 2.0]`，总通道 `[0, 3.0]`）：
  - 自旋子色散：`results/dispersion_L{L1}.png`
  - 光谱四通道拼图：`results/spectral_L{L1}{suffix}.png`
- **光谱原始数据（`.npz`）**：
  - `results/spectral_{Sx,Sz,Sy,Total}_Channel_L{L1}{suffix}.dat.npz`
  - 其中 `{suffix}` 在 `zero_temp` 为空，在 `finite_temp` 为 `_ft_beta{beta}`，在 `gaussian` 为 `_gaussian`。
  - 高对称点索引：`results/k_indx_L{L1}.dat`

---

## Python API 示例

```python
import numpy as np
import IO
from saddle_point_optimization_jax import optimize_saddle_point
from spectral_calculation_jax import (
    calculate_spectral_jax_vectorized,
    verify_gaussian_identities,
)

# 1. 构建动量网格与键表
L1 = 12
k1_1d = 2 * np.pi / L1 * np.arange(L1)
k1_2d, k2_2d = np.meshgrid(k1_1d, k1_1d, indexing="ij")
k1, k2 = k1_2d.flatten(), k2_2d.flatten()
h = 1.0 / len(k1)

bond_tab, n_spin, n_bond = IO.read_bond_table("bond.log")

# 2. 求解鞍点（solver="nelder_mead" 为默认方法 B；可切为 "fixed_point" 方法 A）
A1, A2, A3, B1, B2, B3, lam = optimize_saddle_point(
    k1, k2, h, x0=np.array([0.54, 0.30]),
    S=0.5, J1plus=1.0, J2plus=1.0, J3plus=1.0,
    bond_tab=bond_tab, bond_n=n_bond, spin_n=n_spin,
    mode="zero_temp", solver="nelder_mead",
)

# 3. 校验 1/N 高斯涨落物理恒等式（规范零模 & 电荷磁化率精确抵消）
checks = verify_gaussian_identities(
    q1=np.pi / 2, q2=np.pi / 3, omega=0.8, eta=0.01,
    A1=A1, B1=B1, lambda_param=lam, h=h, k1_all=k1, k2_all=k2,
)
print(checks)
```

---

## 文件结构

```text
jax_d05/
├── Hamiltonian_jax.py               # 向量化 Schwinger Boson 哈密顿量构建 (build_bond_matrix_vec / Ham_jax)
├── bogoliubov_transform_jax.py      # 批量 Bogoliubov 变换、正定约束检查与零温/有限温鞍点求和
├── saddle_point_optimization_jax.py # 鞍点优化器（支持方法 B nelder_mead 与方法 A fixed_point）
├── spectral_calculation_jax.py      # 多模式光谱计算（SP / 有限温 / 1/N 高斯修正 + lax.scan + 恒等式校验）
├── lattice_utils.py                 # 三角格子高对称点路径 (X-M-Γ-K'-M-Y-K) 与坐标转换
├── IO.py                            # 晶格/键表生成与结果读写
├── visualization.py                 # 色散与多通道光谱可视化
│
├── run_swb_calculation_jax.py       # 鞍点计算主入口脚本
├── run_spectra_calculation_jax.py   # 色散与光谱计算主入口脚本
├── plot_spectral_analysis.py        # 已保存光谱数据后处理与单点谱线绘图脚本
│
├── unit_vector.in                   # 晶格基矢输入
├── cellspin.in                      # 原胞自旋坐标输入
├── bond.log                         # 生成的 18 条近邻键表
├── requirements.txt                 # Python 依赖列表
├── setup.py                         # 安装配置
├── INSTALL_GUIDE.md                 # 详细安装指南
└── README.md                        # 本文档
```
