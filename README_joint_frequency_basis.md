> 当前 H/SE 接口说明：本文保留历史实验和内部输出字段名称。使用自能任务时必须设置 `setup.training_target: self_energy`，并使用新图键 `SEon/SEoff`（联合模型为 `SEon_real/SEoff_real`、`SEon_imag/SEoff_imag`）；`Hon/Hoff` 只表示静态哈密顿量。当前可运行入口见 `config_examples/benchmarks/` 与 `docs/REPRODUCIBILITY.md`。历史机器路径不作为复现要求。

# 联合实部/虚部频率基模型

本次增加可选的联合训练分支和通用的极点范围解析功能。旧配置默认不启用两项功能。

## 训练模式开关

在 `output_nets.HamGNN_out` 下设置：

```yaml
freq_basis_enabled: true
freq_basis_joint_real_imag: true
freq_basis_num: 48
freq_basis_include_static: false
add_H0: false
zero_point_shift: false
ham_only: true
soc_switch: false
spin_constrained: false
collinear_spin: false
calculate_band_energy: false
```

同时设置 `representation_nets.HamGNN_pre.use_omega_embedding: false`，并保持 `setup.num_frequency_heads: 0`。

- `freq_basis_joint_real_imag: false`（默认）：原来的单通道模型，继续分别运行 real 和 imag 配置。原输出字段、参数形状、归一化方式保持兼容。
- `freq_basis_joint_real_imag: true`：一个 HamGNN 结构表示、一个优化器、一个模型文件，同时计算实部和虚部。两部分使用同一个固定 `freq_basis_eps` 缓冲区，分别使用 onsite/offsite 系数输出头。原有头用于实部，新增头用于虚部。

每个矩阵分量分别计算：

`Re Σc(iω) = Σk A_k ε_k / (ω² + ε_k²)`

`Im Σc(iω) = Σk B_k (-ω) / (ω² + ε_k²)`

共享的是结构表示和极点尺度，`A_k`、`B_k` 是各自学习的系数。此实现没有增加正半定谱权重约束，也没有把两套系数强行设为相同，因此不等同于论文中的完整因果谱表示。极点不参与梯度更新。

联合分支只输出动态项：没有静态基函数、H0 和频率无关的归一化平移。实部与虚部分别使用各自的统计文件进行缩放；目标转换采用相同缩放的逆变换：

```yaml
normalize_hamiltonian: true
hamiltonian_stats_path: /path/to/real_stats.pt
hamiltonian_stats_path_imag: /path/to/imag_stats.pt
```

统计文件中的 shifts 会被联合分支忽略。旧单通道分支仍沿用原来的 scale+shift 行为。

## 数据与损失

联合数据需要 `Hon_real`、`Hoff_real`、`Hon_imag`、`Hoff_imag`。运行以下模块可从现有两份 NPZ 创建新的联合数据文件：

```bash
python -m HamGNN_v_2_1.data.joint_data \
  --real /data/home/df_iopcas_shenwd/HamGNN/test_QM9_basis/gen_data/graph_data_real.npz \
  --imag /data/home/df_iopcas_shenwd/HamGNN/test_QM9_basis/gen_data/graph_data_imag.npz \
  --output /data/home/df_iopcas_shenwd/HamGNN/test_QM9_basis/gen_data/graph_data_joint.npz
```

配对以样本 key 为准，检查非目标字段（原子、坐标、边、反向边、频率、重叠矩阵等）完全一致，检查目标形状和有限性。保留 real 文件的样本顺序，可以继续使用原 `split_by_structure_80_10_10_seed42.npz`。输出文件必须为新文件，不覆盖原数据。旁边的 `.pairing.json` 记录配对来源和样本顺序。

联合预测字段为 `hamiltonian_real`、`hamiltonian_imag`，并提供各自的 onsite/offsite、归一化球张量和可选解析导数。解析导数是对虚频坐标 `ω` 求导，不是对复变量 `z` 求导。两部分的 AO imaginary 对称化采用普通矩阵对称化，不走 SOC 的反对称虚部路径。

损失配置示例：

```yaml
losses_metrics:
  losses:
  - metric: mae
    prediction: hamiltonian_real
    target: hamiltonian_real
    loss_weight: 27.211
  - metric: mae
    prediction: hamiltonian_imag
    target: hamiltonian_imag
    loss_weight: 27.211
  metrics:
  - metric: mae
    prediction: hamiltonian_real
    target: hamiltonian_real
  - metric: mae
    prediction: hamiltonian_imag
    target: hamiltonian_imag
```

训练仍使用原有的 AO 稀疏度修正损失。为避免同名指标覆盖，联合分支的损失分项加 `loss_` 前缀。普通 AO metrics 继续按原规则包含 padding，不与修正后的 loss 分项混用。测试分别导出 `prediction_hamiltonian_real.npy`、`prediction_hamiltonian_imag.npy` 和对应 target 文件。

示例保留两项相同权重以便与原实验比较。它们不能自动平衡实部与虚部的相对难度；需要根据对照实验另调相对权重。此处未改变已有损失定义。

## 极点范围：两种训练模式通用

```yaml
freq_basis_range_mode: auto           # 默认 manual，兼容原 eps_min/eps_max
freq_basis_range_method: half_log_step
freq_basis_frequency_points: [0.0026638835897587806, 0.014251179889982599, ...]
freq_basis_spacing: log
```

`freq_basis_frequency_points` 是与自能频率同单位的虚频坐标 `ω`，不是整数频率序号。也可以用 `freq_basis_frequency_file` 指定 JSON 列表、包含 `frequency_points`/`omega` 列表的 JSON 对象或单列文本；两种输入不可同时设置。

当 `auto` 未给出这两种输入时，只从固定的训练划分读取 `data.w`，并保留已生成的划分供训练继续使用。不会读取验证集/测试集来估计范围。频率取绝对值、去掉零点、排序去重；非有限数报错，全零数据报错。

`half_log_step` 在两端各扩展半个对数间隔（至少两个不同的非零频率）：

`eps_min = w[0] / sqrt(w[1] / w[0])`

`eps_max = w[-1] * sqrt(w[-1] / w[-2])`

当前 QM9 的 16 个虚频点产生约 `0.0011517214428880573–217.06637620039433 Ha`，48 个极点按对数等距生成。另一种 `factor` 方法用 `w_min/factor` 与 `w_max*factor`，由 `freq_basis_range_factor` 控制（默认 2，必须大于 1；支持单一非零频率）。

`freq_basis_range_floor`、`freq_basis_range_ceiling` 默认都为空，需要时可显式限制范围。截断会记录在 metadata 中；截断后范围无效会报错。

模型保存 `freq_basis_eps` 和 `frequency_basis_metadata`，输出目录记录 `frequency_basis_resolved.json`（含实际极点列表）。恢复训练/测试以 checkpoint 中的实际极点为准；新的推理频率不会重新选极点。旧 checkpoint 通过现有 eps 缓冲区兼容；极点数量或训练分支不匹配会报错。

这是一种基于采样网格的初始化启发式。虚频点不能唯一确定真实激发谱的支撑范围；扩大范围也会减少固定极点数下的局部密度，不能保证精度改善。本次没有执行完整训练，不能据此认定 MAE 下降。

## 提供的示例与验证

- `config_examples/frequency_basis/config_qm9_joint_freqbasis_48_auto.yaml`：联合训练、48 极点、自动范围、动态相关项。
- `config_examples/frequency_basis/config_qm9_real_freqbasis_48_auto.yaml`：原 real 分支、48 极点、自动范围。
- `config_examples/frequency_basis/qm9_imaginary_frequency_points.json`：当前 16 个虚频点，单位 Ha。
- `scripts/test_joint_frequency_basis.py`：范围校验、数据配对、联合前向/反向、解析导数、动态尾部、归一化、导出、旧模式数值回归、模型保存加载和小模型优化步骤。

原来的训练配置和结果目录保留；联合示例写入新的 `test_QM9_basis/joint/basis_48_auto/train`。
