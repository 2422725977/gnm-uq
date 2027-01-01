# GNM 选题关卡实验总结（Gate Experiment Summary）

- **日期**：2026-12-23
- **GNM 版本**：commit `69a73d4`（Head v4，`K=253` 身份分量，`V=17821` 顶点）
- **脚本**：[`experiments/gate_experiment.py`](../experiments/gate_experiment.py)、[`experiments/render_results.py`](../experiments/render_results.py)
- **原始数据**：[`results/gate.json`](gate.json)、[`results/gate.md`](gate.md)
- **设定**：正交相机（1300 px/m），仅身份（表情 = 0），729 个前脸关键点，3 个随机种子，500 张无标签图（供 `temp_ml` 与 `gls_eb`），1000 张测试图，有标签校准集 `n_cal ∈ {100, 400, 2000}` 按 50/50 划分为 fit / conformal。噪声为异方差 + 空间高斯核（`σ0=1.5 px`, `nugget=0.3`, `ℓ=2 cm`, `κ=0.8`, `report_jitter=0.15`）并**刻意加入参数族之外的分区域刚体平移噪声**（`region_sd=0.6 px`），模拟模型错设。

## 结论：通过可行性关卡（GO，建议进入真实数据验证）

### 1. 全局温度缩放不够用（回应 R2-M1）

| 问题 | 实验证据 |
|---|---|
| **无标签全局温度 `temp_ml` 完全失效** | τ_ML 仅 1.03–1.04，90% 测量区间实际覆盖仅 0.23–0.43，区间宽度 1.12–1.13 mm（几乎等于朴素方法）。原因：空间相关让正交高频方向的残差方差小于边际方差（受 `nugget=0.3` 压低），边际似然把相关性误读为低噪声。 |
| **有标签全局温度 `temp_cov` 既宽又不均** | τ_cov 需放大到 7.1–8.4 倍；跨测量不均衡（`outer_eye_dist` 仅 0.82–0.84，而 `nose_width` / `mouth_width` 达 0.92–0.94）；RMSE 停留在 1.19–1.26 mm；平均区间宽 4.01–4.40 mm。 |
| **在朴素或温度缩放上叠加共形仍宽** | 因点估计本身忽略误差相关、效率较低，共形校准后平均宽度仍为 3.94–4.68 mm（GNM 风格 `power=0.25` 叠加共形为 4.45–5.25 mm）。 |

### 2. 参数化经验贝叶斯 GLS（无标签）+ Split Conformal 表现最好

- **`gls_eb` 仅用 500 张无标签图**即可恢复噪声参数：`s = 1.28–1.29`（真 `1/κ = 1.25`）、`ρ = 0.66`（真 `1-nugget = 0.70`）、`ℓ = 1.84–1.85 cm`（真 `2.0 cm`），CPU 耗时仅 12–13 s/seed。
- **点估计误差显著下降**：平均测量 RMSE 从 `1.20–1.23 mm`（朴素）/ `1.36–1.40 mm`（GNM 风格 `power=0.25`）降至 **`0.68–0.69 mm`**（下降 **43.5–44.3%**，接近 oracle `0.51–0.52 mm`）。
- **无标签 raw 区间仍会欠覆盖**（0.53–0.86），因为区域刚体平移不在 SE 核参数族内。
- **叠加 split conformal 后**，覆盖率稳定在 0.89–0.94，且区间宽度大幅收窄：

| `n_cal`（50/50 划分） | `naive` + conf | `gnm_style` + conf | `temp_cov` raw / conf | `gls_lw` + conf | `gls_fa` + conf | **`gls_eb` + conf** | `oracle` + conf |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100（50 fit / 50 conf） | 4.44 mm | 5.25 mm | 4.40 / 4.68 mm | 4.72 mm | 4.06 mm | **2.48 mm** | 1.83 mm |
| 400（200 fit / 200 conf） | 4.04 mm | 4.58 mm | 4.01 / 3.95 mm | 3.21 mm | 2.92 mm | **2.30 mm** | 1.75 mm |
| 2000（1000 fit / 1000 conf） | 3.94 mm | 4.45 mm | 4.06 / 3.96 mm | 2.48 mm | 2.40 mm | **2.24 mm** | 1.70 mm |

- 相对于 `naive` + conf，`gls_eb` + conf 区间收窄 **43.0–44.2%**；相对于 `gnm_style` + conf 收窄 **49.6–52.8%**；相对于 `temp_cov` raw/conf 收窄 **41.8–47.0%**。
- 对比需要标签的非参数协方差估计：`gls_lw` 在 `n_fit=50` 时因维数过高（`2N=1458`）反而比朴素方法宽 6.3%，到 `n_fit=1000` 才收窄 37.0%；`gls_fa` 在 `n_fit=1000` 时收窄 39.1%，仍略差于零标签的 `gls_eb`。

### 3. 一个意外但有解释力的发现：跨区域 vs 同区域测量

核对 `head_sparse_68.txt` 与 `gnm_head_v4.npz` 的 `vertex_groups` 发现：

- `outer_eye_dist`（36–45）：分属 `right_orbital_region` 与 `left_orbital_region`（**跨区域**），独立区域平移不抵消 → `gls_eb` raw 覆盖仅 0.53–0.57，`temp_cov` 仅 0.82–0.84。
- `face_height`（27–8）：分属 `middle_brow_region` 与 `chin_region`（**跨区域**）→ `gls_eb` raw 覆盖 0.75–0.76。
- `nose_width`（31–35）：同属 `nose_region`（**同区域**），平移误差在距离中抵消 → `gls_eb` raw 覆盖 0.85–0.86。
- `mouth_width`（48–54）：同属 `upper_lip_region`（**同区域**）→ `gls_eb` raw 覆盖 0.76–0.77。

这说明**单靠平滑核不够（必须叠加共形），单靠共形不够宽度最优（必须先做相关感知 GLS）**——两层缺一不可。

### 4. Sandwich 校正的定位

`sandwich_lw` 不改变点估计（RMSE 仍为 1.20–1.23 mm），但当 `n_fit=1000` 时 raw 覆盖达 0.88–0.90（width 3.88 mm），比 `temp_cov` 更均匀（0.83–0.94）。可作为无需改动拟合点估计时的事后诊断/替代基线，但效率不如 `gls_eb`。

## 局限（下一步必须解决）

1. 当前为**全合成、线性、正交相机、固定姿态、表情 = 0、无遮挡**实验；真实拟合是非线性 JAX Fitter（含姿态/焦距/表情耦合与 L1 鲁棒项）。
2. 当前 `sigma_hat` 在单个 seed 内跨图像固定；真实图像上 `σ̂` 随遮挡/光照逐图变化，EB 边际似然需改为逐图求和（`A_i` 为第 `i` 张图 MAP 处雅可比）。
3. 尚未接入真实 GLR 预测的关键点与真实 3D 真值数据集（NoW / FaceScape / REALY 需尽早申请）。
4. 未报告 `gls_eb` 在真实数据上的"口内/眼部先验主导指数"，需结合可见性指标。
5. 未测试非高斯/厚尾噪声（Student-t）及非正态先验敏感性，也未区分联合覆盖与边际覆盖。
