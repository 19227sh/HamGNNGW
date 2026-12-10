# HamGNN real/imag frequency basis 分离修改方案

## 0. 目标和范围

本版本从 /data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss 复制得到，目标为 /data/home/df_iopcas_shenwd/HamGNN/HamGNN_basis。

本次修改只改变 frequency basis 的频率核，使 real 和 imag 使用不同、与虚频轴谱表示相匹配的形式：

1. 保留 spectral_imag_kernel 作为虚部 kernel；
2. 新增 spectral_real_kernel 作为实部 kernel；
3. real 和 imag 仍使用同一个 HamGNN 输出模块，通过 YAML 的 freq_basis_type 区分；
4. 不修改 hamiltonian loss、spherical loss、KS diagonal loss、frequency weighting、merge_tensor_components 或 graph 格式；
5. 新增可选的 real 静态项，默认关闭；
6. 保持 add_H0: false、非 SOC、非 spin-constrained、zero_point_shift: false 的现有限制；
7. 旧 real checkpoint 不作为新 real kernel 的最终模型，real 需要重新训练。

## 1. 数学形式

谱表示在 z=i omega 上满足：

    1/(i omega-epsilon)
    = -epsilon/(omega^2+epsilon^2)
      - i omega/(omega^2+epsilon^2)

因此实部使用偶函数 kernel：

    phi_R(k, omega) = epsilon_k/(omega^2+epsilon_k^2)

    Sigma_hat_R(i omega)
    = C_R0 + sum_k C_Rk phi_R(k, omega)

虚部继续使用奇函数 kernel：

    phi_I(k, omega) = -omega/(omega^2+epsilon_k^2)

    Sigma_hat_I(i omega)
    = sum_k C_Ik phi_I(k, omega)

第一轮默认关闭静态项 C_R0：

    freq_basis_include_static: false

对应的解析导数为：

    d phi_R/d omega
    = -2 epsilon_k omega/(omega^2+epsilon_k^2)^2

    d phi_I/d omega
    = -(epsilon_k^2-omega^2)/(omega^2+epsilon_k^2)^2

当 freq_basis_num=48 时，epsilon_k 仍由 eps_min、eps_max 和 spacing 生成 48 个动态尺度。

## 2. YAML 参数

real 配置：

    freq_basis_enabled: true
    freq_basis_type: spectral_real_kernel
    freq_basis_num: 48
    freq_basis_eps_min: 0.01
    freq_basis_eps_max: 50.0
    freq_basis_spacing: log
    freq_basis_include_static: false
    freq_basis_output_derivative: false

imag 配置：

    freq_basis_enabled: true
    freq_basis_type: spectral_imag_kernel
    freq_basis_num: 48
    freq_basis_eps_min: 0.01
    freq_basis_eps_max: 50.0
    freq_basis_spacing: log
    freq_basis_include_static: false
    freq_basis_output_derivative: false

real 和 imag 必须继续使用各自的 hamiltonian_stats_path，不能混用 stats。

静态项开关含义：

- false：coefficient basis 数量为 freq_basis_num；
- true：在动态 basis 前加 phi_0=1，总数为 freq_basis_num+1；
- 静态项只允许 real 使用；
- 是否打开必须根据 real target 高频平台决定，add_H0=false 不自动等价于静态项为零。

## 3. 代码修改步骤

### 步骤 1：输出模块参数

文件：HamGNN_v_2_1/models/hamgnn_output.py

增加构造参数：

    freq_basis_include_static: bool = False

保存到 self.freq_basis_include_static，并计算：

    self.freq_basis_total_num = self.freq_basis_num
    if self.freq_basis_include_static:
        self.freq_basis_total_num += 1

初始化 coefficient irreps 和 irrep slices 时使用 freq_basis_total_num；freq_basis_num 仍表示动态 kernel 的数量。

### 步骤 2：实现 kernel 分支

修改 _frequency_basis_values：

    imag:
        basis = -w/(eps^2+w^2)
        deriv = -(eps^2-w^2)/(eps^2+w^2)^2

    real:
        basis = eps/(eps^2+w^2)
        deriv = -2*eps*w/(eps^2+w^2)^2

静态项打开时，在动态 basis 前拼接：

    basis_static = 1
    deriv_static = 0

固定顺序：

    [static, dynamic_1, ..., dynamic_Nb]

非法 kernel 或 imag+static 组合必须给出清晰错误。

### 步骤 3：修改 coefficient reshape

_apply_frequency_basis_to_coefficients 必须用：

    self.freq_basis_total_num

而不能固定使用 self.freq_basis_num。否则静态项打开会出现 coefficient 和 basis 维度不匹配。

### 步骤 4：保持 merge 和等变性

basis 线性组合仍然在每个原始 irrep 的 spherical component 内进行，之后继续：

1. split 为原始 hamiltonian irrep blocks；
2. merge_tensor_components；
3. reorder_matrix；
4. symmetrize。

frequency basis 是旋转标量，不改变 L,m 的 E3 变换规则。

### 步骤 5：传递 YAML 参数

文件：

    HamGNN_v_2_1/main.py
    HamGNN_v_2_1/config/config_parsing.py

增加 freq_basis_include_static 的默认值和 main 到 HamGNN_out 的传参。已有 freq_basis_type 传参链保持不变。

### 步骤 6：更新 README

在 README_loss_combo_freq_weight.md 末尾追加本版本的公式、配置、静态项语义和验证结果，不删除历史内容。

## 4. 不需要修改的部分

本版本不修改：

- merge_tensor_components；
- spherical component 顺序；
- hamiltonian 主损失；
- normalized spherical auxiliary loss；
- KS diagonal loss；
- frequency weighting；
- add_H0=false 的 target 定义；
- graph 数据格式；
- real/imag 分别训练的任务结构。

loss 接收到的仍是当前频率点的 hamiltonian 和可选的 hamiltonian_deriv。

## 5. 安装和验证

### 5.1 语法和公式测试

运行 compileall，并检查四个公式。用中心有限差分验证两个解析导数：

    phi'(w) ~= [phi(w+h)-phi(w-h)]/(2h)

测试 real kernel、imag kernel、real derivative、imag derivative 的最大绝对误差。

### 5.2 环境和包安装

复制 hamgnn_norm_loss 为 hamgnn_basis。使用新环境：

    /data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_basis

从以下目录安装：

    /data/home/df_iopcas_shenwd/HamGNN/HamGNN_basis

导入路径必须指向新目录，不能指向源目录或 HamGNN_radial。

### 5.3 smoke 测试

real 和 imag 各执行 1 epoch：

- real 能初始化 spectral_real_kernel；
- imag 能初始化 spectral_imag_kernel；
- forward 无 shape mismatch；
- hamiltonian 为有限值；
- 打开 derivative 时 hamiltonian_deriv 为有限值；
- loss、validation metric 和 checkpoint 正常。

### 5.4 形状检查

freq_basis_num=48 且 static=false 时：

- 每个 irrep coefficient basis 数量为 48；
- 最终 hamiltonian 仍是当前频率的一张矩阵；
- 最终矩阵 shape 与旧版本相同；
- real 和 imag prediction array shape 相同。

static=true 时仅 coefficient 从 48 变为 49，最终矩阵 shape 不变。

### 5.5 结果比较

修改后 real 必须重新训练。比较时固定数据划分、随机种子、batch、optimizer、epoch、loss 和 ridge Pade 参数。

谱函数固定使用：

    shift = 0.05 Ha
    erange = 20 eV
    resolution = 0.01 eV
    n_anacon = 16
    ridge lambda = 1e-6
    denominator weight = 10

记录 real/imag Hamiltonian MAE、high-frequency tail、QP MAE、HOMO/LUMO/GAP、spectral L1、RMSE、peak ratio 和 peak shift。

## 6. 预期和限制

预期：

- real 不再用奇函数 imag kernel 拟合偶函数实部；
- real 高频尾部更容易接近 1/omega^2；
- real 频率曲线表示和数值条件可能改善；
- Pade 输入的 real 局部抖动可能减少。

限制：

- real/imag 仍是独立网络，没有自动施加 Kramers-Kronig 一致性；
- kernel 形式改善不保证每个结构的谱函数都变好；
- 静态项必须由 target 高频极限决定；
- 旧 real checkpoint 不能作为新 kernel 的最终模型。

## 7. 完成判据

- change.md 已写入；
- 两个 kernel 都可由 YAML 选择；
- static=false 时 real/imag coefficient shape 一致；
- kernel 和 derivative 数值测试通过；
- hamgnn_basis 创建成功；
- 新包成功安装；
- real smoke 成功；
- imag smoke 成功；
- smoke loss 和 prediction 均有限；
- 源目录 HamGNN_w_norm_loss 未修改。


## 8. 本次环境安装的实际说明

远端共享文件系统上直接执行 `conda create --clone` 会长时间处于文件链接阶段，因此本次
使用了同一 conda 安装下的环境目录复制，并保留了 `conda-meta` 和新环境的 Python 可执行
文件。为了保证复制后的 Python 不继续使用旧环境的内置 prefix，重新写入了新环境独立的
`libpython3.9.so.1.0` 中的 prefix 字符串，使得：

    /data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_basis/bin/python -S -c \
        "import sys; print(sys.prefix)"

输出 `.../envs/hamgnn_basis`。

由于依赖环境体积很大，标准库和已验证的科学计算依赖通过同一文件系统的只读路径复用，
新版本 HamGNN 本身安装在新环境独立目录：

    .../envs/hamgnn_basis/lib/python3.9/site-packages_basis

对应的 `activate.d/hamgnn_basis_paths.sh` 会把新 HamGNN 目录放在 `PYTHONPATH` 前面，
并把新环境的 `lib` 放在 `LD_LIBRARY_PATH` 前面。这样训练时加载的是
`HamGNN_basis/HamGNN_v_2_1`，而不写入旧环境的 HamGNN editable link；旧环境的 link
已恢复为 `HamGNN_w_norm_loss`。
