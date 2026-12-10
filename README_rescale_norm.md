> 当前 H/SE 接口说明：本文保留历史实验和内部输出字段名称。使用自能任务时必须设置 `setup.training_target: self_energy`，并使用新图键 `SEon/SEoff`（联合模型为 `SEon_real/SEoff_real`、`SEon_imag/SEoff_imag`）；`Hon/Hoff` 只表示静态哈密顿量。当前可运行入口见 `config_examples/benchmarks/` 与 `docs/REPRODUCIBILITY.md`。历史机器路径不作为复现要求。

# HamGNN 中引入 onsite/offsite 分类型 E3 normalization/rescale 的设计说明

本文档说明如何把 DeePTB 中“对 onsite 和 offsite 元素分类统计，用均值、方差或范数做缩放”的思路迁移到 HamGNN 中。

重点结论：

- 这个思路可以用于 HamGNN。
- 最佳插入位置是 `onsite_hamiltonian_network` / `offsite_hamiltonian_network` 输出 spherical components 之后，`merge_tensor_components` 合成 AO Hamiltonian 矩阵之前。
- 不建议直接对最终 `nao_max x nao_max` AO 矩阵元素逐元素做 mean/std，因为那会破坏或至少不显式保证 E3 等变性。
- 对 `L=0` scalar irrep 可以做 shift 和 scale；对 `L>0` 非标量 irrep 只能做 scale，不能加 shift。

本文档只给出分析与代码修改建议，不表示当前代码已经完成这些修改。

---

## 1. HamGNN 当前 Hamiltonian 输出路径

HamGNN 当前核心流程如下：

```text
data
  -> representation network
  -> graph_representation["node_attr"], graph_representation["edge_attr"]
  -> onsite_hamiltonian_network / offsite_hamiltonian_network
  -> spherical components
  -> merge_tensor_components
  -> AO-space onsite/offsite Hamiltonian blocks
  -> reorder_matrix
  -> symmetrize
  -> orbital mask
  -> concatenate_hamiltonians_by_crystal
  -> loss
```

对应主要文件：

```text
HamGNN_v_2_1/models/Model.py
HamGNN_v_2_1/models/hamgnn_conv.py
HamGNN_v_2_1/models/hamgnn_output.py
utils_openmx/graph_data_gen.py
```

`Model.forward` 先调用 representation，再调用 output module：

```python
representation = self.representation(batch)
predictions = self.output_module(batch, representation)
```

位置：

```text
HamGNN_v_2_1/models/Model.py
```

representation 输出 onsite/offsite 所需的 E3 特征：

```python
graph_representation["node_attr"] = graph[AtomicDataDict.NODE_FEATURES_KEY]
graph_representation["edge_attr"] = graph[AtomicDataDict.EDGE_FEATURES_KEY]
```

位置：

```text
HamGNN_v_2_1/models/hamgnn_conv.py
```

非 SOC、非 magnetic 的标准 Hamiltonian 输出路径在 `HamGNNPlusPlusOut.forward` 中：

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
node_spherical_components = torch.split(
    node_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

offsite 路径：

```python
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)
edge_spherical_components = torch.split(
    edge_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
offsite_hamiltonian = self.merge_tensor_components(edge_spherical_components)
```

位置：

```text
HamGNN_v_2_1/models/hamgnn_output.py
```

输入数据中 target 已经天然分成 onsite/offsite：

```python
Hon = torch.FloatTensor(H[:pos.shape[0], :])
Hoff = torch.FloatTensor(H[pos.shape[0]:, :])
Son = torch.FloatTensor(S[:pos.shape[0], :])
Soff = torch.FloatTensor(S[pos.shape[0]:, :])
```

位置：

```text
utils_openmx/graph_data_gen.py
```

因此 HamGNN 的数据结构和 DeePTB 的统计思路天然匹配：

```text
onsite:  按原子类型 Z_i 分类统计 Hon
offsite: 按 bond 类型 (Z_i, Z_j) 分类统计 Hoff
```

---

## 2. 为什么最佳位置是 spherical components 之后、merge 之前

### 2.1 Hamiltonian block 的 irreps 展开

考虑一个轨道块。左侧轨道角动量为 \(l_i\)，右侧轨道角动量为 \(l_j\)。AO Hamiltonian 子块为

$$
H^{(ij)}
\in
\mathbb{R}^{(2l_i+1)\times(2l_j+1)}.
$$

这个矩阵块可以按不可约表示分解成 spherical components：

$$
\mathbf{c}^{(ij)}_L
\in
\mathbb{R}^{2L+1},
\qquad
L = |l_i-l_j|,\ldots,l_i+l_j.
$$

用 Clebsch-Gordan 系数合成 AO 矩阵，可以写成

$$
H^{(ij)}_{m_i m_j}
=
\sum_{L=|l_i-l_j|}^{l_i+l_j}
\sum_{M=-L}^{L}
C^{LM}_{l_i m_i,\, l_j m_j}
c^{(ij)}_{LM}.
$$

把 `merge_tensor_components` 记作线性映射 \(\mathcal{M}\)，则

$$
H^{(ij)}
=
\mathcal{M}
\left(
\bigoplus_L \mathbf{c}^{(ij)}_L
\right).
$$

HamGNN 里的 `merge_tensor_components` 就是在做这个 CG merge。

### 2.2 spherical components 的旋转规律是清楚的

对旋转 \(R\in SO(3)\)，第 \(L\) 阶 spherical component 的变换为

$$
\mathbf{c}^{(ij)}_L
\mapsto
D^{(L)}(R)\mathbf{c}^{(ij)}_L.
$$

对应 AO 矩阵块的旋转变换为

$$
H^{(ij)}
\mapsto
D^{(l_i)}(R)^{\mathsf{T}}
H^{(ij)}
D^{(l_j)}(R).
$$

`merge_tensor_components` 是等变线性映射，因此满足

$$
\mathcal{M}
\left(
\bigoplus_L D^{(L)}(R)\mathbf{c}^{(ij)}_L
\right)
=
D^{(l_i)}(R)^{\mathsf{T}}
\mathcal{M}
\left(
\bigoplus_L \mathbf{c}^{(ij)}_L
\right)
D^{(l_j)}(R).
$$

这就是为什么 spherical components 是做 normalization/rescale 的自然坐标系：每个通道属于哪个 irrep 是明确的。

---

## 3. 合法的 E3 rescale 形式

对 onsite，类型标签为原子种类：

$$
t = Z_i.
$$

对 offsite，类型标签为有向 bond 类型：

$$
t = (Z_i,Z_j).
$$

对第 \(L\) 阶、第 \(a\) 个 multiplicity 的 spherical component，推荐 rescale 形式为

$$
\widetilde{\mathbf{c}}^{(a)}_{t,L}
=
s^{(a)}_{t,L}\mathbf{c}^{(a)}_{t,L}
+
\delta_{L0}\mu^{(a)}_{t}.
$$

其中：

- \(s^{(a)}_{t,L}\) 是按元素类型或 bond 类型统计得到的 scale。
- \(\mu^{(a)}_{t}\) 是 scalar 通道的 shift。
- \(\delta_{L0}\) 表示只有 \(L=0\) 时才加 shift。
- 对 \(L>0\) 的非 scalar irrep，必须没有 shift。

也可以写成模型输出 normalized component，再映射回物理单位：

$$
\mathbf{c}^{\mathrm{phys},(a)}_{t,L}
=
s^{(a)}_{t,L}\mathbf{c}^{\mathrm{norm},(a)}_{t,L}
+
\delta_{L0}\mu^{(a)}_{t}.
$$

这样 loss 仍然可以在物理单位的 Hamiltonian 矩阵上计算；模型内部学的是更均衡的 normalized 输出。

---

## 4. 等变性论证

定义 rescale 映射 \(F_t\)：

$$
F_t
\left(
\mathbf{c}^{(a)}_L
\right)
=
s^{(a)}_{t,L}\mathbf{c}^{(a)}_L
+
\delta_{L0}\mu^{(a)}_t.
$$

检查等变性要求：

$$
F_t
\left(
D^{(L)}(R)\mathbf{c}^{(a)}_L
\right)
=
D^{(L)}(R)
F_t
\left(
\mathbf{c}^{(a)}_L
\right).
$$

左边为

$$
F_t
\left(
D^{(L)}(R)\mathbf{c}^{(a)}_L
\right)
=
s^{(a)}_{t,L}D^{(L)}(R)\mathbf{c}^{(a)}_L
+
\delta_{L0}\mu^{(a)}_t.
$$

右边为

$$
D^{(L)}(R)
F_t
\left(
\mathbf{c}^{(a)}_L
\right)
=
D^{(L)}(R)
\left(
s^{(a)}_{t,L}\mathbf{c}^{(a)}_L
+
\delta_{L0}\mu^{(a)}_t
\right).
$$

展开得到

$$
D^{(L)}(R)
F_t
\left(
\mathbf{c}^{(a)}_L
\right)
=
s^{(a)}_{t,L}D^{(L)}(R)\mathbf{c}^{(a)}_L
+
\delta_{L0}D^{(L)}(R)\mu^{(a)}_t.
$$

当 \(L>0\) 时，

$$
\delta_{L0}=0,
$$

所以两边都等于

$$
s^{(a)}_{t,L}D^{(L)}(R)\mathbf{c}^{(a)}_L.
$$

当 \(L=0\) 时，

$$
D^{(0)}(R)=1,
$$

所以

$$
D^{(0)}(R)\mu^{(a)}_t
=
\mu^{(a)}_t.
$$

因此对所有 \(L\) 都有

$$
F_t
\left(
D^{(L)}(R)\mathbf{c}^{(a)}_L
\right)
=
D^{(L)}(R)
F_t
\left(
\mathbf{c}^{(a)}_L
\right).
$$

再接上 merge 映射：

$$
\mathcal{M}
\left(
F_t
\left(
\rho(R)\mathbf{c}
\right)
\right)
=
\mathcal{M}
\left(
\rho(R)F_t(\mathbf{c})
\right)
=
\Gamma(R)\mathcal{M}
\left(
F_t(\mathbf{c})
\right).
$$

其中 \(\rho(R)\) 是 spherical components 空间的旋转表示，\(\Gamma(R)\) 是 AO 矩阵空间的旋转表示。

所以在 spherical components 上做上述 rescale，再 merge 成矩阵，整体仍然等变。

---

## 5. 为什么不建议在最终 AO 矩阵上逐元素 rescale

假设在 merge 之后，对 AO matrix 逐元素做

$$
\widetilde{H}
=
A\odot H+B,
$$

其中 \(A\) 和 \(B\) 是逐 AO 矩阵元素统计得到的 scale 和 shift。

等变性要求

$$
\Phi
\left(
D_i(R)^{\mathsf{T}}HD_j(R)
\right)
=
D_i(R)^{\mathsf{T}}
\Phi(H)
D_j(R).
$$

代入 \(\Phi(H)=A\odot H+B\)，得到

$$
A\odot
\left(
D_i(R)^{\mathsf{T}}HD_j(R)
\right)
+
B
=
D_i(R)^{\mathsf{T}}
\left(
A\odot H+B
\right)
D_j(R).
$$

这个条件对任意 \(H\) 和任意 \(R\) 一般不成立。

把矩阵拉平成向量

$$
\mathbf{h}
=
\operatorname{vec}(H),
$$

旋转作用为

$$
\mathbf{h}
\mapsto
\Gamma(R)\mathbf{h}.
$$

逐元素 scale 等价于一个对角矩阵

$$
S
=
\operatorname{diag}(a_1,a_2,\ldots,a_n).
$$

等变性要求

$$
S\Gamma(R)
=
\Gamma(R)S,
\qquad
\forall R.
$$

但是 AO basis 中的 \(p_x,p_y,p_z\) 或 \(d\) 轨道分量会在旋转下相互混合。一个任意逐元素 scale \(S\) 通常不会和所有 \(\Gamma(R)\) 交换。

根据 Schur 引理，在不可约表示块内，能和所有旋转表示交换的线性算符只能是单位矩阵的标量倍：

$$
S_L
=
s_L I_{2L+1}.
$$

这正好对应 spherical components 空间中的按 irrep 整体 scale：

$$
\mathbf{c}_L
\mapsto
s_L\mathbf{c}_L.
$$

因此，矩阵空间中“合法的等变 rescale”本质上等价于：

```text
先切换到 irreps/spherical components 空间
再按每个 irrep 整体做 scale
scalar 通道才允许 shift
```

---

## 6. 统计量应该如何定义

### 6.1 scalar 通道

对 \(L=0\) 的 scalar component，可以统计均值和标准差。

对类型 \(t\)、第 \(a\) 个 scalar multiplicity：

$$
\mu^{(a)}_{t}
=
\frac{1}{N_t}
\sum_{n=1}^{N_t}
c^{(a)}_{t,0,n}.
$$

标准差：

$$
\sigma^{(a)}_{t}
=
\sqrt{
\frac{1}{N_t-1}
\sum_{n=1}^{N_t}
\left(
c^{(a)}_{t,0,n}
-
\mu^{(a)}_{t}
\right)^2
+\epsilon
}.
$$

推荐 scalar rescale：

$$
c^{\mathrm{phys},(a)}_{t,0}
=
\sigma^{(a)}_t
c^{\mathrm{norm},(a)}_{t,0}
+
\mu^{(a)}_t.
$$

### 6.2 非 scalar 通道

对 \(L>0\)，不建议统计方向均值。应统计旋转不变的范数尺度。

第 \(n\) 个样本的范数：

$$
r_{t,L,n}^{(a)}
=
\left\|
\mathbf{c}^{(a)}_{t,L,n}
\right\|_2.
$$

scale 可以使用平均范数：

$$
s^{(a)}_{t,L}
=
\frac{1}{N_t}
\sum_{n=1}^{N_t}
r_{t,L,n}^{(a)}.
$$

也可以使用 RMS 形式：

$$
s^{(a)}_{t,L}
=
\sqrt{
\frac{1}{N_t}
\sum_{n=1}^{N_t}
\frac{
\left\|
\mathbf{c}^{(a)}_{t,L,n}
\right\|_2^2
}{
2L+1
}
+\epsilon
}.
$$

DeePTB 的思路更接近使用 norm 的统计量。HamGNN 中建议先用 `norm_ave` 或 RMS norm 作为非 scalar scale。

因为

$$
\left\|
D^{(L)}(R)\mathbf{c}_L
\right\|_2^2
=
\mathbf{c}_L^{\mathsf{T}}
D^{(L)}(R)^{\mathsf{T}}
D^{(L)}(R)
\mathbf{c}_L
=
\left\|
\mathbf{c}_L
\right\|_2^2,
$$

范数是旋转不变量，不会引入方向偏好。

---

## 7. 统计对象：原始 Hamiltonian 还是 residual Hamiltonian

HamGNN 有一个重要配置：

```yaml
output_nets:
  HamGNN_out:
    add_H0: true_or_false
```

如果 `add_H0: false`，模型直接预测完整 Hamiltonian：

$$
H^{\mathrm{target}}
=
H.
$$

统计目标应为：

$$
H_{\mathrm{on}}^{\mathrm{stat}}
=
H_{\mathrm{on}},
\qquad
H_{\mathrm{off}}^{\mathrm{stat}}
=
H_{\mathrm{off}}.
$$

如果 `add_H0: true`，当前 forward 逻辑是模型先预测 residual，然后再加上 `Hon0` / `Hoff0`：

```python
if self.add_H0:
    onsite_hamiltonian = onsite_hamiltonian + data.Hon0

if self.add_H0:
    offsite_hamiltonian = offsite_hamiltonian + data.Hoff0
```

因此统计目标应改为 residual：

$$
H_{\mathrm{on}}^{\mathrm{stat}}
=
H_{\mathrm{on}}-H_{\mathrm{on},0},
$$

$$
H_{\mathrm{off}}^{\mathrm{stat}}
=
H_{\mathrm{off}}-H_{\mathrm{off},0}.
$$

否则会把 \(H_0\) 的大尺度也统计进去，导致模型 residual 输出的 scale 不匹配。

### 7.1 `add_H0: false` 时的专门修改措施

由于当前实际训练通常使用：

```yaml
output_nets:
  HamGNN_out:
    add_H0: false
```

所以第一版实现建议完全按照“模型直接输出完整物理 Hamiltonian”的路线来做。此时不要把问题理解成 residual learning，也不要在统计阶段减去 `Hon0` / `Hoff0`。

数学上，令神经网络输出的 normalized spherical components 为

$$
\widehat{\mathbf{c}}_{\tau,L,a}^{\mathrm{norm}}
\in
\mathbb{R}^{2L+1},
$$

其中 \(\tau\) 表示类型。对 onsite，\(\tau=Z_i\)；对 offsite，\(\tau=(Z_i,Z_j)\)，如果代码中区分有向边，则应保持和 `edge_index` / `edge_attr` 完全一致的有向类型约定。\(L\) 是 spherical tensor 阶数，\(a\) 是同一个 \(L\) 下的重复通道编号。

`add_H0: false` 时 rescale 后得到的就是完整 Hamiltonian 的物理 spherical components：

$$
\widehat{\mathbf{c}}_{\tau,L,a}^{\mathrm{phys}}
=
s_{\tau,L,a}
\widehat{\mathbf{c}}_{\tau,L,a}^{\mathrm{norm}}
+
\delta_{L0}
\boldsymbol{\mu}_{\tau,0,a}.
$$

这里

$$
\delta_{L0}
=
\begin{cases}
1, & L=0,\\
0, & L>0,
\end{cases}
$$

所以只有 scalar irreps 允许加 shift。对 \(L>0\)，只能乘一个按类型和通道定义的标量 \(s_{\tau,L,a}\)，不能加非零均值向量。

随后再通过 `merge_tensor_components` 合成 AO Hamiltonian block：

$$
\widehat{H}_{ij}^{\mathrm{phys}}
=
\mathcal{M}_{ij}
\left(
\left\{
\widehat{\mathbf{c}}_{\tau,L,a}^{\mathrm{phys}}
\right\}_{L,a}
\right).
$$

最终 loss 直接和数据中的完整目标比较：

$$
\mathcal{L}
=
\left\|
\widehat{H}^{\mathrm{phys}}
-
H
\right\|^2.
$$

因此 `add_H0: false` 时，训练链路应为：

```text
network output normalized spherical components
  -> type-wise E3 rescale to physical spherical components
  -> merge_tensor_components
  -> physical AO Hamiltonian matrix
  -> loss with data.Hon / data.Hoff
```

不要变成：

```text
network output
  -> merge_tensor_components
  -> AO matrix
  -> add Hon0 / Hoff0
```

也不要变成：

```text
network output
  -> predict H - H0
  -> rescale residual
  -> add H0
```

后两种路线只适合 `add_H0: true` 或 residual learning，不适合当前常用的 `add_H0: false`。

统计阶段也要和这个目标严格一致。对 onsite：

$$
H_{\mathrm{on}}^{\mathrm{stat}}
=
H_{\mathrm{on}},
$$

对 offsite：

$$
H_{\mathrm{off}}^{\mathrm{stat}}
=
H_{\mathrm{off}}.
$$

把完整矩阵 block 投影或反变换到 spherical components 后，记真实分量为

$$
\mathbf{c}_{n,\tau,L,a}^{\mathrm{stat}}
=
\mathcal{M}^{-1}
\left(
H_{n,\tau}^{\mathrm{stat}}
\right)_{L,a}.
$$

scalar 通道建议统计均值和标准差：

$$
\mu_{\tau,0,a}
=
\frac{1}{N_{\tau,0,a}}
\sum_{n\in\mathcal{D}_{\tau}}
c_{n,\tau,0,a}^{\mathrm{stat}},
$$

$$
s_{\tau,0,a}
=
\sqrt{
\frac{1}{N_{\tau,0,a}}
\sum_{n\in\mathcal{D}_{\tau}}
\left(
c_{n,\tau,0,a}^{\mathrm{stat}}
-
\mu_{\tau,0,a}
\right)^2
+
\epsilon
}.
$$

非 scalar 通道建议只统计 RMS scale：

$$
s_{\tau,L,a}
=
\sqrt{
\frac{1}{N_{\tau,L,a}}
\sum_{n\in\mathcal{D}_{\tau}}
\frac{
\left\|
\mathbf{c}_{n,\tau,L,a}^{\mathrm{stat}}
\right\|_2^2
}{
2L+1
}
+
\epsilon
},
\qquad
L>0.
$$

对应到代码修改，`add_H0: false` 的版本应优先这样落地：

```python
if add_H0:
    Hon_stat = data.Hon - data.Hon0
    Hoff_stat = data.Hoff - data.Hoff0
else:
    Hon_stat = data.Hon
    Hoff_stat = data.Hoff
```

在你常用的 `add_H0: false` 配置下，真正会走的是：

```python
Hon_stat = data.Hon
Hoff_stat = data.Hoff
```

forward 中也应保持：

```python
onsite_components_norm = self.onsite_hamiltonian_network(...)
onsite_components_phys = self.onsite_rescale(
    onsite_components_norm,
    onsite_type_index,
)
onsite_hamiltonian = merge_tensor_components(
    torch.split(onsite_components_phys, self.hamiltonian_irreps_dimensions, dim=-1),
    ...
)

if self.add_H0:
    onsite_hamiltonian = onsite_hamiltonian + data.Hon0
```

当 `self.add_H0 == False` 时，上面最后的 `if self.add_H0` 不执行，所以 `merge_tensor_components` 的输入必须已经是完整 Hamiltonian 的 physical spherical components，而不是 residual。

offsite 同理：

```python
offsite_components_norm = self.offsite_hamiltonian_network(...)
offsite_components_phys = self.offsite_rescale(
    offsite_components_norm,
    edge_type_index,
)
offsite_hamiltonian = merge_tensor_components(
    torch.split(offsite_components_phys, self.hamiltonian_irreps_dimensions, dim=-1),
    ...
)

if self.add_H0:
    offsite_hamiltonian = offsite_hamiltonian + data.Hoff0
```

因此，对于当前常用配置，最小实现可以先不处理 `Hon0` / `Hoff0` 的统计，只需要保证统计文件的 metadata 中明确写入：

```json
{
  "add_H0": false,
  "target": "full_hamiltonian",
  "onsite_source": "Hon",
  "offsite_source": "Hoff"
}
```

训练时如果发现 config 中 `add_H0` 和统计文件里的 `"add_H0"` 不一致，建议直接报错，而不是静默加载：

```python
if self.add_H0 != stats["add_H0"]:
    raise ValueError(
        "Hamiltonian rescale stats were computed with a different add_H0 setting."
    )
```

---

## 8. 需要修改的代码位置建议

以下是建议修改位置，不是已经完成的代码变更。

### 8.1 新增 rescale 模块

建议新增文件：

```text
HamGNN_v_2_1/nn/rescale.py
```

建议包含两个模块：

```text
E3PerSpeciesScaleShift
E3PerEdgeSpeciesScaleShift
```

或一个统一模块：

```text
E3TypeScaleShift
```

核心功能：

- 输入 flat spherical components，shape 为 `[n_items, irreps.dim]`。
- 根据 `self.hamiltonian_irreps` 构造每个 irrep 的 slice。
- 根据类型索引选择对应 scale/shift。
- 对所有 irreps 整体乘 scale。
- 只对 `L=0` scalar slice 加 shift。

伪代码：

```python
class E3TypeScaleShift(torch.nn.Module):
    def __init__(self, irreps, scales, shifts=None):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.register_buffer("scales", scales)
        if shifts is not None:
            self.register_buffer("shifts", shifts)
        else:
            self.shifts = None

        self.irrep_slices = self.irreps.slices()
        self.scalar_irrep_indices = [
            i for i, (_, ir) in enumerate(self.irreps)
            if ir.l == 0
        ]

    def forward(self, x, type_index):
        # x: [n_items, irreps.dim]
        # type_index: [n_items]
        y = x.clone()

        for ir_idx, s in enumerate(self.irrep_slices):
            y[:, s] = y[:, s] * self.scales[type_index, ir_idx].view(-1, 1)

        if self.shifts is not None:
            scalar_count = 0
            for ir_idx, s in enumerate(self.irrep_slices):
                _, ir = self.irreps[ir_idx]
                if ir.l == 0:
                    y[:, s] = y[:, s] + self.shifts[type_index, scalar_count].view(-1, 1)
                    scalar_count += 1

        return y
```

实际实现时需要注意 multiplicity。如果 `irreps` 中某一项是 `mul x Lp`，有两种实现方式：

- 按 `self.hamiltonian_irreps` 当前展开顺序，每个 irrep entry 一个 scale。
- 或按 multiplicity 展开后，每个 `(L,a)` 一个 scale。

为了和 `torch.split(..., self.hamiltonian_irreps_dimensions.tolist())` 当前逻辑一致，推荐先保持“每个 irrep entry 一个 scale”的实现。

### 8.2 新增统计脚本或数据统计函数

建议新增文件：

```text
HamGNN_v_2_1/data/hamiltonian_statistics.py
```

或者新增独立脚本：

```text
scripts/compute_e3_hamiltonian_stats.py
```

职责：

1. 读取训练集，不要读 validation/test，避免数据泄漏。
2. 读取 `Hon` / `Hoff`，必要时读取 `Hon0` / `Hoff0`。
3. 根据 `add_H0` 决定统计完整 Hamiltonian 还是 residual。
4. 根据 `z` 对 onsite 分类。
5. 根据 `edge_index` 和 `z` 对 offsite 分类。
6. 使用与 output module 完全一致的 basis/order，把 AO matrix 展开成 spherical components。
7. 对 scalar 通道统计 mean/std。
8. 对非 scalar 通道统计 norm scale。
9. 保存为 `.pt` 文件。

推荐保存格式：

```python
stats = {
    "ham_type": ham_type,
    "nao_max": nao_max,
    "irreps": str(hamiltonian_irreps),
    "add_H0": add_H0,
    "onsite": {
        "scales": onsite_scales,   # [num_atom_types, num_irrep_entries]
        "shifts": onsite_shifts,   # [num_atom_types, num_scalar_entries]
        "counts": onsite_counts,
    },
    "offsite": {
        "scales": offsite_scales,  # [num_atom_types, num_atom_types, num_irrep_entries]
        "shifts": offsite_shifts,  # [num_atom_types, num_atom_types, num_scalar_entries]
        "counts": offsite_counts,
    },
}

torch.save(stats, stats_path)
```

offsite 可以用二维类型索引：

$$
t_{\mathrm{off}}
=
(Z_i,Z_j).
$$

实现上可以存成：

```python
offsite_scales[Zi, Zj, ir_idx]
offsite_shifts[Zi, Zj, scalar_idx]
```

这样 forward 时无需维护额外 pair-to-index 字典。

### 8.3 统计时如何从矩阵转回 spherical components

HamGNN 中已有类似逻辑：

```text
HamGNN_v_2_1/physics/matrix_operations.py
```

其中 `TensorExpansion.forward` 做的是：

```python
x = x.reshape(-1, self.row.dim, self.col.dim)
x = self._change_index_inv(x)
...
output_blocks.append(torch.einsum("nij, kij -> nk", block, cg_coeffs))
expanded_output = torch.cat(...)
```

它的作用是把 AO 矩阵展开为 irreps/spherical components。

但是要非常小心：

- `TensorExpansion` 里的 basis order 必须和 `HamGNNPlusPlusOut.merge_tensor_components` 使用的 basis order 完全一致。
- 当前 `HamGNN_w_norm` 可能已经修改过 `hamgnn_output.py` 里的 `index_change`、`minus_index`、`basis_def`。
- 如果 `physics/matrix_operations.py` 没有同步这些改动，直接复用可能会统计错通道。

更稳的设计：

```text
把 basis_def、row、col、index_change、minus_index 抽成一个共享 helper
HamGNNPlusPlusOut 和 TensorExpansion 都调用同一份 basis 定义
```

建议新增：

```text
HamGNN_v_2_1/physics/basis_spec.py
```

或在现有模块中抽出：

```python
get_basis_spec(ham_type, nao_max)
```

返回：

```python
row, col, basis_def, index_change, minus_index
```

### 8.4 修改 `HamGNNPlusPlusOut.__init__`

目标文件：

```text
HamGNN_v_2_1/models/hamgnn_output.py
```

建议在 `HamGNNPlusPlusOut.__init__` 中新增参数：

```python
normalize_hamiltonian: bool = False
hamiltonian_stats_path: Optional[str] = None
normalize_overlap: bool = False
overlap_stats_path: Optional[str] = None
```

在初始化完 `self.hamiltonian_irreps` 后加载统计量：

```python
if normalize_hamiltonian:
    stats = torch.load(hamiltonian_stats_path, map_location="cpu")
    self.onsite_hamiltonian_rescale = E3PerSpeciesScaleShift(...)
    self.offsite_hamiltonian_rescale = E3PerEdgeSpeciesScaleShift(...)
else:
    self.onsite_hamiltonian_rescale = None
    self.offsite_hamiltonian_rescale = None
```

推荐这些 scale/shift 用 `register_buffer`，不要默认作为可训练参数。原因：

- 这些是训练集统计量，不是模型自由参数。
- 放 buffer 后会进入 checkpoint。
- `.to(device)` 时会自动迁移。

### 8.5 修改 `HamGNNPlusPlusOut.forward`

#### 8.5.1 非 SOC、非 magnetic 标准路径

目标位置：

```text
HamGNN_v_2_1/models/hamgnn_output.py
```

当前逻辑：

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
node_spherical_components = torch.split(...)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

建议改成：

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)

if self.onsite_hamiltonian_rescale is not None:
    node_spherical_harmonics = self.onsite_hamiltonian_rescale(
        node_spherical_harmonics,
        data.z,
    )

node_spherical_components = torch.split(
    node_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

offsite 当前逻辑：

```python
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)
edge_spherical_components = torch.split(...)
offsite_hamiltonian = self.merge_tensor_components(edge_spherical_components)
```

建议改成：

```python
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)

if self.offsite_hamiltonian_rescale is not None:
    source_indices, target_indices = data.edge_index
    edge_spherical_harmonics = self.offsite_hamiltonian_rescale(
        edge_spherical_harmonics,
        data.z[source_indices],
        data.z[target_indices],
    )

edge_spherical_components = torch.split(
    edge_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
offsite_hamiltonian = self.merge_tensor_components(edge_spherical_components)
```

这个位置正好在：

```text
network output -> spherical components
```

和

```text
merge_tensor_components
```

之间，因此是最佳位置。

#### 8.5.2 overlap 路径

如果 `ham_only: false`，HamGNN 也会预测 overlap：

```python
node_spherical_harmonics = self.onsite_overlap_network(node_attr)
...
edge_spherical_harmonics = self.offsite_overlap_network(edge_attr)
```

如果要 normalize overlap，必须用独立统计量：

```text
overlap onsite stats != hamiltonian onsite stats
overlap offsite stats != hamiltonian offsite stats
```

原因是 overlap 的物理尺度和 Hamiltonian 完全不同，onsite overlap 还带有接近 identity 的结构。

建议第一阶段只做 Hamiltonian，不做 overlap。

#### 8.5.3 SOC 路径

SOC 有两类：

```text
soc_basis == "so3"
soc_basis == "su2"
```

`so3` 路径仍然有：

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)
```

可以类似插入 rescale。

`su2` 路径使用：

```python
onsite_hamiltonian = self.hamiltonian_decomposition.get_H(node_spherical_harmonics)
```

这个分支的 `irreps_out` 变成 `2*self.hamiltonian_irreps_su2`，统计和 rescale 要按 spinful irreps 重新定义。建议第二阶段再做，第一阶段不要贸然覆盖。

### 8.6 修改 `main.py`

目标文件：

```text
HamGNN_v_2_1/main.py
```

构建 output module 的地方现在是：

```python
output_module = HamGNNPlusPlusOut(
    irreps_in_node=graph_representation.irreps_node_features,
    irreps_in_edge=graph_representation.irreps_node_features,
    ...
)
```

建议从 config 传入：

```python
normalize_hamiltonian=output_params.normalize_hamiltonian,
hamiltonian_stats_path=output_params.hamiltonian_stats_path,
normalize_overlap=output_params.normalize_overlap,
overlap_stats_path=output_params.overlap_stats_path,
```

### 8.7 修改 config 默认值

目标文件：

```text
HamGNN_v_2_1/config/config_parsing.py
```

建议新增默认项：

```python
config_default_output_nets["HamGNN_out"]["normalize_hamiltonian"] = False
config_default_output_nets["HamGNN_out"]["hamiltonian_stats_path"] = None
config_default_output_nets["HamGNN_out"]["normalize_overlap"] = False
config_default_output_nets["HamGNN_out"]["overlap_stats_path"] = None
```

YAML 使用示例：

```yaml
output_nets:
  HamGNN_out:
    normalize_hamiltonian: true
    hamiltonian_stats_path: ./hamiltonian_e3_stats.pt
    normalize_overlap: false
    overlap_stats_path: null
```

---

## 9. 训练流程建议

推荐流程：

```text
1. 准备 graph_data.npz
2. 按训练 split 划分 train/val/test
3. 只在 train set 上统计 Hon/Hoff 的 E3 components
4. 保存 hamiltonian_e3_stats.pt
5. 训练时加载 stats
6. 模型输出 normalized spherical components
7. rescale 到 physical spherical components
8. merge 成 AO Hamiltonian
9. 对 physical Hamiltonian 计算原有 loss
```

不要在全数据集上统计，否则 validation/test 信息会泄漏到模型中。

---

## 10. 推荐最小实现范围

第一阶段建议只做：

- 非 SOC。
- 非 spin-constrained。
- `ham_only: true`。
- Hamiltonian only，不处理 overlap。
- 使用当前 `data.Hon` / `data.Hoff`。
- 如果 `add_H0: true`，统计 residual。

也就是优先覆盖这段主路径：

```text
HamGNN_v_2_1/models/hamgnn_output.py
standard non-magnetic case
```

对应 forward 里的：

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
...
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)
```

第二阶段再考虑：

- overlap normalization。
- SOC `so3`。
- SOC `su2`。
- spin-constrained 的 `J` / `K` / weight networks。
- band-energy loss 下的联合缩放策略。

---

## 11. 需要特别检查的工程风险

### 11.1 basis/order 必须一致

统计脚本从 AO matrix 得到 spherical components 的顺序，必须和 forward 中 `merge_tensor_components` 的顺序完全互逆。

需要重点检查：

```text
self.row
self.col
self.index_change
self.minus_index
self.basis_def
self.hamiltonian_irreps
self.hamiltonian_irreps_dimensions
```

如果这些在不同文件里定义了两份，就容易出现统计通道和模型输出通道不一致。

### 11.2 padding zero 不能参与统计

HamGNN 的 `Hon/Hoff` 是 `[n_items, nao_max**2]`，无效轨道位置被填 0。

统计时不能把这些 padding zero 当作真实物理样本，否则会显著低估 mean/std/norm。

必须按 `basis_def` 构造 mask：

```text
onsite mask:  basis_def[Z_i] x basis_def[Z_i]
offsite mask: basis_def[Z_i] x basis_def[Z_j]
```

### 11.3 offsite 的方向性

当前 `data.edge_index` 是有向边，`Hoff` 对应有向 block。

因此 offsite 类型建议先使用有向 pair：

$$
t = (Z_i,Z_j).
$$

如果后续想让 \((Z_i,Z_j)\) 和 \((Z_j,Z_i)\) 共享统计量，需要额外保证和 `inv_edge_idx`、Hermitian symmetrization 的约定一致。

### 11.4 `build_internal_graph` 情况

如果 `build_internal_graph: true`，representation 中的 `edge_attr` 可能经过 `matching_edges` 筛选。

需要确认：

```text
len(edge_attr) == data.edge_index.shape[1]
```

如果不相等，offsite rescale 的类型索引也必须同步使用匹配后的边。

当前配置中通常是：

```yaml
build_internal_graph: False
```

所以第一阶段风险较小。

### 11.5 checkpoint 兼容性

新增 buffer 后，老 checkpoint 可能缺少这些 key。

建议：

- 默认 `normalize_hamiltonian: false`。
- 只有开启时才注册 rescale buffer，或允许 `strict=False` 加载旧 checkpoint。
- stats 文件中保存 `ham_type`、`nao_max`、`irreps`，加载时 assert 一致。

---

## 12. 建议验证实验

### 12.1 等变性 smoke test

对同一个 structure 随机旋转 \(R\)，检查：

```text
先旋转输入再 forward
```

和

```text
先 forward 再按 AO 规则旋转 Hamiltonian
```

是否一致。

理论目标：

$$
H(Rx)
\approx
D(R)^{\mathsf{T}}H(x)D(R).
$$

rescale 前后都应通过该测试。

### 12.2 统计 sanity check

检查每类统计量：

```text
onsite counts per Z
offsite counts per (Zi, Zj)
scalar mean/std
non-scalar norm scale
```

如果某类 count 很少，建议 fallback：

```text
优先用 pair-specific stats
count 不足时退回 atom-pair family 或 global stats
```

### 12.3 loss scale check

训练初期比较：

```text
without rescale
with E3 rescale
```

看：

- training loss 是否下降更平滑。
- onsite/offsite error 是否更均衡。
- 小量级 offsite 元素是否不再被大 onsite diagonal 项淹没。

---

## 13. 最小伪代码总览

### 13.1 forward 中的目标形态

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
if self.onsite_hamiltonian_rescale is not None:
    node_spherical_harmonics = self.onsite_hamiltonian_rescale(
        node_spherical_harmonics,
        data.z,
    )
node_spherical_components = torch.split(
    node_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

```python
edge_spherical_harmonics = self.offsite_hamiltonian_network(edge_attr)
if self.offsite_hamiltonian_rescale is not None:
    source_indices, target_indices = data.edge_index
    edge_spherical_harmonics = self.offsite_hamiltonian_rescale(
        edge_spherical_harmonics,
        data.z[source_indices],
        data.z[target_indices],
    )
edge_spherical_components = torch.split(
    edge_spherical_harmonics,
    self.hamiltonian_irreps_dimensions.tolist(),
    dim=-1,
)
offsite_hamiltonian = self.merge_tensor_components(edge_spherical_components)
```

### 13.2 统计中的目标形态

```python
if add_H0:
    Hon_stat = data.Hon - data.Hon0
    Hoff_stat = data.Hoff - data.Hoff0
else:
    Hon_stat = data.Hon
    Hoff_stat = data.Hoff

Hon_e3 = tensor_expansion(Hon_stat)
Hoff_e3 = tensor_expansion(Hoff_stat)

onsite_type = data.z
edge_src, edge_dst = data.edge_index
offsite_type = (data.z[edge_src], data.z[edge_dst])

update_stats(Hon_e3, onsite_type)
update_stats(Hoff_e3, offsite_type)
```

---

## 14. 总结

HamGNN 的输出结构非常适合引入 DeePTB 风格的 E3 normalization/rescale：

```text
node spherical components  -> onsite stats/rescale
edge spherical components  -> offsite stats/rescale
```

最佳位置是：

```text
network output 之后
merge_tensor_components 之前
```

原因是这个位置的特征仍然按 E3 irreps 分块，能够严格做到：

$$
\widetilde{\mathbf{c}}^{(a)}_{t,L}
=
s^{(a)}_{t,L}\mathbf{c}^{(a)}_{t,L}
+
\delta_{L0}\mu^{(a)}_{t}.
$$

该操作满足

$$
F_t
\left(
D^{(L)}(R)\mathbf{c}^{(a)}_L
\right)
=
D^{(L)}(R)
F_t
\left(
\mathbf{c}^{(a)}_L
\right),
$$

再经过等变的 CG merge 后，整体 Hamiltonian 输出仍保持等变。

如果直接在 AO 矩阵元素上做逐元素 mean/std，则一般要求

$$
S\Gamma(R)
=
\Gamma(R)S,
\qquad
\forall R,
$$

这对任意逐元素 scale 不成立，因此不推荐。

最终建议：

```text
先实现非 SOC、ham_only、Hamiltonian-only 的 E3 rescale。
统计只使用 train set。
统计对象根据 add_H0 决定是完整 H 还是 residual H-H0。
scale/shift 放在 spherical components 空间。
loss 仍然在 physical Hamiltonian 矩阵空间计算。
```
## 追加方案: normalized spherical-component loss

本节记录一个独立实验方案: 在复制目录
`/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss` 中实现新的 loss, 使用新环境
`/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_norm_loss` 运行。这个方案的目标是让训练直接优化
E3 归一化后的 spherical components, 而不是只在 merge 后的 AO matrix 物理空间计算误差。

### 1. 当前逻辑与目标逻辑

当前 E3 rescale 的 forward 逻辑是:

```math
c_{\alpha m}^{\mathrm{phys}}
=
s_{\tau,\alpha} c_{\alpha m}^{\mathrm{norm}}
+
\delta_{L_\alpha,0}\mu_{\tau,\alpha}.
```

其中:

- `\alpha` 表示一个 irrep block, 例如某个 orbital-pair 对应的 `L` 通道。
- `m=-L_\alpha,\ldots,L_\alpha`, 同一个 irrep 共有 `2L_\alpha+1` 个分量。
- `\tau` 对 onsite 表示原子种类 `Z_i`, 对 offsite 表示原子对 `(Z_i,Z_j)`。
- `s_{\tau,\alpha}` 是 E3 stats 中该 type/irrep 的 scale。
- `\mu_{\tau,\alpha}` 是 shift, 只能作用在 `L=0` 标量通道。

当前训练若直接使用物理 AO matrix loss, 等价于优化:

```math
\mathcal L_{\mathrm{phys}}
=
\left\|
H_{\mathrm{pred}}^{\mathrm{phys}}
-
H_{\mathrm{target}}^{\mathrm{phys}}
\right\|.
```

或者如果在物理 spherical components 上看, 等价于:

```math
\mathcal L_{\mathrm{phys}}
=
\left\|
c_{\mathrm{pred}}^{\mathrm{phys}}
-
c_{\mathrm{target}}^{\mathrm{phys}}
\right\|
=
\left\|
s
\left(
c_{\mathrm{pred}}^{\mathrm{norm}}
-
c_{\mathrm{target}}^{\mathrm{norm}}
\right)
\right\|.
```

所以大尺度通道会主导 loss, 小尺度通道尤其是 imaginary self-energy 的小矩阵元仍然可能学不好。

新的目标 loss 应该是:

```math
\mathcal L_{\mathrm{norm}}
=
\left\|
c_{\mathrm{pred}}^{\mathrm{norm}}
-
\frac{
c_{\mathrm{target}}^{\mathrm{phys}}-\mu
}{
s
}
\right\|
=
\left\|
c_{\mathrm{pred}}^{\mathrm{norm}}
-
c_{\mathrm{target}}^{\mathrm{norm}}
\right\|.
```

等价地, 从物理误差角度看:

```math
\mathcal L_{\mathrm{norm}}
=
\left\|
\frac{
c_{\mathrm{pred}}^{\mathrm{phys}}
-
c_{\mathrm{target}}^{\mathrm{phys}}
}{
s
}
\right\|.
```

这会把不同 irrep/type 的误差按统计尺度归一化, 使训练不再被数值幅度最大的矩阵元垄断。

### 2. 推荐修改文件

建议只在新复制源码目录中修改:

```text
/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss
```

不要修改正在运行任务使用的:

```text
/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm
```

建议涉及的文件:

```text
HamGNN_v_2_1/nn/rescale.py
HamGNN_v_2_1/models/hamgnn_output.py
HamGNN_v_2_1/models/Model.py
HamGNN_v_2_1/utils/losses.py
```

### 3. 在 `rescale.py` 中增加 inverse rescale

文件:

```text
/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss/HamGNN_v_2_1/nn/rescale.py
```

当前 `E3TypeScaleShift.forward()` 做的是:

```math
c^{\mathrm{phys}}_{\alpha m}
=
s_{\tau,\alpha}
c^{\mathrm{norm}}_{\alpha m}
+
\delta_{L_\alpha,0}\mu_{\tau,\alpha}.
```

需要增加 inverse:

```math
c^{\mathrm{norm}}_{\alpha m}
=
\frac{
c^{\mathrm{phys}}_{\alpha m}
-
\delta_{L_\alpha,0}\mu_{\tau,\alpha}
}{
s_{\tau,\alpha}
}.
```

实现建议:

- 给 `E3TypeScaleShift` 增加 `inverse(self, y, type_index)`。
- 先按 `type_index` 选择 `scales` 和 `shifts`。
- 对所有 irrep block 先复制输入 `x = y.clone()`。
- 对 `L=0` 的 scalar block 减去 shift。
- 对所有 irrep block 除以对应 scale。
- scale 必须是 irrep-wise scalar, 即同一个 `L` block 的 `2L+1` 个 `m` 分量共享同一个 scale。

同时给 wrapper 增加 inverse:

```text
E3PerSpeciesScaleShift.inverse(x, atomic_numbers)
E3PerEdgeSpeciesScaleShift.inverse(x, source_atomic_numbers, target_atomic_numbers)
```

其中 offsite 仍然使用:

```math
\mathrm{pair\_index}
=
Z_{\mathrm{source}} N_{\mathrm{type}}
+
Z_{\mathrm{target}}.
```

### 4. 在 `hamgnn_output.py` 中暴露 normalized prediction

文件:

```text
/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss/HamGNN_v_2_1/models/hamgnn_output.py
```

重点位置是 non-magnetic, non-SOC 分支。目前逻辑类似:

```python
node_spherical_harmonics = self.onsite_hamiltonian_network(node_attr)
node_spherical_harmonics = self._apply_onsite_hamiltonian_rescale(node_spherical_harmonics, data)
node_spherical_components = torch.split(node_spherical_harmonics, self.hamiltonian_irreps_dimensions.tolist(), dim=-1)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

建议改成逻辑分离:

```python
node_spherical_norm = self.onsite_hamiltonian_network(node_attr)
node_spherical_phys = self._apply_onsite_hamiltonian_rescale(node_spherical_norm, data)
node_spherical_components = torch.split(node_spherical_phys, self.hamiltonian_irreps_dimensions.tolist(), dim=-1)
onsite_hamiltonian = self.merge_tensor_components(node_spherical_components)
```

offsite 同理:

```python
edge_spherical_norm = self.offsite_hamiltonian_network(edge_attr)
edge_spherical_phys = self._apply_offsite_hamiltonian_rescale(edge_spherical_norm, data, source_indices, target_indices)
edge_spherical_components = torch.split(edge_spherical_phys, self.hamiltonian_irreps_dimensions.tolist(), dim=-1)
offsite_hamiltonian = self.merge_tensor_components(edge_spherical_components)
```

这样:

- `*_spherical_norm` 用于 normalized loss。
- `*_spherical_phys` 继续用于 merge 成物理 AO matrix。
- 原来的 `hamiltonian` 输出仍然保持物理量, 后续谱函数和测试流程不用改变。

### 5. target normalized spherical components 的构造

target 原始数据在 batch 中是物理 AO matrix, 因此需要先展开到 spherical components:

```math
c_{\mathrm{on,target}}^{\mathrm{phys}}
=
\operatorname{expand}
\left(
H_{\mathrm{on,target}}^{\mathrm{phys}}
\right),
```

```math
c_{\mathrm{off,target}}^{\mathrm{phys}}
=
\operatorname{expand}
\left(
H_{\mathrm{off,target}}^{\mathrm{phys}}
\right).
```

代码上使用已有函数:

```python
target_onsite_phys = self.expand_tensor_components(data.Hon, matrix_is_reordered=True)
target_offsite_phys = self.expand_tensor_components(data.Hoff, matrix_is_reordered=True)
```

`matrix_is_reordered=True` 很关键, 因为 `data.Hon/data.Hoff` 是数据集里的 AO/DFT 顺序, 而 `merge_tensor_components()` 内部使用的是 HamGNN 的 angular-momentum 顺序。已有的 `expand_tensor_components()` 会先调用 `inverse_reorder_matrix()` 保证展开顺序和当前 merge 完全一致。

然后对 target 做 inverse rescale:

```python
target_onsite_norm = self.onsite_hamiltonian_rescale.inverse(target_onsite_phys, data.z)
target_offsite_norm = self.offsite_hamiltonian_rescale.inverse(
    target_offsite_phys,
    data.z[source_indices],
    data.z[target_indices],
)
```

最后在 output `result` 中返回:

```python
result.update({
    "onsite_hamiltonian_spherical_norm": node_spherical_norm,
    "onsite_hamiltonian_spherical_norm_target": target_onsite_norm,
    "offsite_hamiltonian_spherical_norm": edge_spherical_norm,
    "offsite_hamiltonian_spherical_norm_target": target_offsite_norm,
})
```

### 6. `add_H0: false` 的重点处理

当前最常用的是:

```yaml
add_H0: false
```

这种情况下网络预测的是完整的目标矩阵, 不是 residual。因此 target 必须直接用:

```math
H_{\mathrm{on,target}}^{\mathrm{phys}}
=
\texttt{data.Hon},
```

```math
H_{\mathrm{off,target}}^{\mathrm{phys}}
=
\texttt{data.Hoff}.
```

不要减去 `Hon0/Hoff0`:

```math
c_{\mathrm{on,target}}^{\mathrm{norm}}
=
\mathcal R^{-1}_{Z_i}
\left[
\operatorname{expand}
\left(
\texttt{data.Hon}
\right)
\right],
```

```math
c_{\mathrm{off,target}}^{\mathrm{norm}}
=
\mathcal R^{-1}_{(Z_i,Z_j)}
\left[
\operatorname{expand}
\left(
\texttt{data.Hoff}
\right)
\right].
```

如果误写成:

```math
\operatorname{expand}
\left(
\texttt{data.Hon}-\texttt{data.Hon0}
\right)
```

就会把完整 self-energy/W 问题错误地变成 residual 问题, 训练目标会错位。

只有在:

```yaml
add_H0: true
```

并且网络设计确实是预测 residual 时, 才应使用:

```math
H_{\mathrm{on,target}}^{\mathrm{res}}
=
\texttt{data.Hon}-\texttt{data.Hon0},
```

```math
H_{\mathrm{off,target}}^{\mathrm{res}}
=
\texttt{data.Hoff}-\texttt{data.Hoff0}.
```

### 7. 修改 `Model.py` 让 loss target 可以来自 predictions

文件:

```text
/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss/HamGNN_v_2_1/models/Model.py
```

当前 `calculate_loss()` 中 target 固定来自 batch:

```python
target = batch[loss_dict["target"]]
```

为了支持 output module 运行时构造出的 normalized target, 建议改成:

```python
target_key = loss_dict["target"]
if target_key in predictions:
    target = predictions[target_key]
else:
    target = batch[target_key]
```

这样配置文件中可以写:

```yaml
- metric: irrep_mse
  prediction: onsite_hamiltonian_spherical_norm
  target: onsite_hamiltonian_spherical_norm_target
  loss_weight: 1.0
```

而不需要改 dataset 格式。

### 8. loss metric 建议使用 irrep-wise L2/MSE

不建议直接用普通逐元素 MAE:

```math
\sum_m |\Delta c_{Lm}|.
```

原因是旋转会混合同一 `L` 下的 `m` 分量, L1 范数一般不严格保持旋转不变。

对每个 irrep block 推荐使用:

```math
\mathcal L_L
=
\frac{1}{2L+1}
\sum_{m=-L}^{L}
\left|
\Delta c_{Lm}
\right|^2,
```

其中:

```math
\Delta c_{Lm}
=
c^{\mathrm{norm}}_{Lm,\mathrm{pred}}
-
c^{\mathrm{norm}}_{Lm,\mathrm{target}}.
```

总 loss:

```math
\mathcal L_{\mathrm{norm}}
=
\sum_{\alpha}
w_\alpha
\frac{1}{2L_\alpha+1}
\sum_{m=-L_\alpha}^{L_\alpha}
\left|
c^{\mathrm{norm}}_{\alpha m,\mathrm{pred}}
-
c^{\mathrm{norm}}_{\alpha m,\mathrm{target}}
\right|^2.
```

这个形式对旋转不变。因为:

```math
\Delta \mathbf c_L(RX)
=
D^{(L)}(R)
\Delta \mathbf c_L(X),
```

且 `D^{(L)}(R)` 是正交/酉表示:

```math
\left\|
D^{(L)}(R)
\Delta \mathbf c_L
\right\|_2^2
=
\left\|
\Delta \mathbf c_L
\right\|_2^2.
```

因此:

```math
\mathcal L_{\mathrm{norm}}(RX)
=
\mathcal L_{\mathrm{norm}}(X).
```

实现建议:

- 在 `utils/losses.py` 中增加一个 `IrrepMSELoss` 或 `IrrepRMSELoss`。
- 该 loss 需要知道 `hamiltonian_irreps_dimensions` 或等价的 block 切片。
- 最小实现可先用 `nn.MSELoss()` 对完整 spherical vector 做 MSE, 这已经比物理 AO loss 更接近 normalized 目标。
- 更严格实现应按 irrep block 分组, 每个 block 内对 `2L+1` 个分量做 L2/MSE, 再对 block 求平均。

### 9. 推荐配置形式

只使用 normalized spherical loss:

```yaml
losses:
  - metric: irrep_mse
    prediction: onsite_hamiltonian_spherical_norm
    target: onsite_hamiltonian_spherical_norm_target
    loss_weight: 1.0

  - metric: irrep_mse
    prediction: offsite_hamiltonian_spherical_norm
    target: offsite_hamiltonian_spherical_norm_target
    loss_weight: 1.0
```

如果担心只约束 spherical space 后 AO matrix 数值略有偏差, 可以保留一个小权重物理矩阵 loss:

```yaml
losses:
  - metric: irrep_mse
    prediction: onsite_hamiltonian_spherical_norm
    target: onsite_hamiltonian_spherical_norm_target
    loss_weight: 1.0

  - metric: irrep_mse
    prediction: offsite_hamiltonian_spherical_norm
    target: offsite_hamiltonian_spherical_norm_target
    loss_weight: 1.0

  - metric: mae
    prediction: hamiltonian
    target: hamiltonian
    loss_weight: 0.05
```

对 imaginary self-energy 建议先从 normalized-only 或 normalized-dominant 开始, 因为目标就是降低小尺度 imaginary channel 被大矩阵元淹没的问题。

### 10. 与 E3 stats 的关系

这个 loss 必须配合对应数据 part 的 stats 文件。例如 imaginary self-energy 应使用 imag-only stats:

```text
/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/imag/hamiltonian_e3_stats_imag_addH0_false.pt
```

并在 config 中启用:

```yaml
normalize_hamiltonian: true
hamiltonian_stats_path: /data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/imag/hamiltonian_e3_stats_imag_addH0_false.pt
```

注意:

- real 和 imag 不建议共用 stats。
- `add_H0: false` 的训练必须使用 `add_H0: false` 语义生成的 stats。
- 如果以后训练 `add_H0: true` residual, stats 也必须对 residual 重新生成。

### 11. 测试清单

修改代码后至少做以下测试。

1. inverse rescale 一致性:

```math
c^{\mathrm{phys}}
\xrightarrow{\mathcal R^{-1}}
c^{\mathrm{norm}}
\xrightarrow{\mathcal R}
\tilde c^{\mathrm{phys}},
```

要求:

```math
\max
\left|
\tilde c^{\mathrm{phys}}
-
c^{\mathrm{phys}}
\right|
```

接近浮点误差。

2. expand/merge 一致性:

```math
H
\xrightarrow{\operatorname{expand}}
c
\xrightarrow{\operatorname{merge}}
\tilde H.
```

对 `data.Hon/data.Hoff` 测试时必须使用 `matrix_is_reordered=True`, 并在 merge 后重新 `reorder_matrix()`。误差应接近此前的
`random_internal_expand_merge_max_abs ~ 1e-6` 量级。

3. normalized loss 零误差测试:

人工设置:

```math
c_{\mathrm{pred}}^{\mathrm{norm}}
=
c_{\mathrm{target}}^{\mathrm{norm}},
```

则:

```math
\mathcal L_{\mathrm{norm}}
\approx
0.
```

4. 单 batch forward/backward smoke test:

- 使用 `/data/home/df_iopcas_shenwd/HamGNN/test_QM9_single/real/w_0/graph_data.npz` 或 H2O 的一个结构。
- 检查 forward 输出包含四个新 key:
  - `onsite_hamiltonian_spherical_norm`
  - `onsite_hamiltonian_spherical_norm_target`
  - `offsite_hamiltonian_spherical_norm`
  - `offsite_hamiltonian_spherical_norm_target`
- 检查 loss finite, 无 NaN/Inf。
- 检查 `hamiltonian` 仍然是物理 AO matrix 输出。

5. 一轮训练 smoke test:

- 使用新环境 `hamgnn_norm_loss`。
- sbatch 中设置:

```bash
PYTHONPATH=/data/home/df_iopcas_shenwd/HamGNN/HamGNN_w_norm_loss
/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_norm_loss/bin/python -m HamGNN_v_2_1.main --config ...
```

- 不要指向旧目录 `HamGNN_w_norm`, 避免实验污染。

### 12. 预期效果与边界

预期效果:

- 小尺度 imaginary self-energy channels 在训练中获得更均衡的梯度。
- loss 不再主要由数值最大的 AO matrix 元素主导。
- forward 输出的 `hamiltonian` 仍然是物理量, 后续谱函数流程可以复用。

边界:

- 这个 loss 只能改善 component/channel 尺度不均衡问题。
- 谱函数最终还强烈依赖 KS basis 下 diagonal self-energy 的准确性。
- 如果 normalized loss 后谱函数仍差, 下一步应考虑增加 KS-diagonal self-energy loss 或频率/能量窗口相关 loss。
