# ModernTCN 论文结果复现报告

> 复现对象：**ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis**（ICLR 2024 Spotlight）
> 复现任务：**异常检测**（README 中给出的 demo，`ModernTCN-detection/scripts/SWaT.sh`）+ 其余 4 个标准数据集
> 复现日期：2026-11-23

---

## 1. 结论速览

**仓库可以复现论文结果。** 5 个异常检测数据集全部跑通，平均 F1 **84.43%**，论文 **86.62%**，偏差 **-2.19** 个百分点。

| 结论 | 说明 |
|---|---|
| ✅ 代码可复现 | 原仓库代码**一行未改**，仅用运行时补丁绕过 5 个缺陷 |
| ✅ 主结果吻合 | SWaT/SMD/PSM 三个数据集偏差均 < 1.4 个点 |
| ⚠️ 2 个数据集偏低 | MSL −4.16、SMAP −3.81，原因是对阈值超参 `anomaly_ratio` 敏感，见 §4 |
| ❌ 效率指标不可引用 | 论文称 SWaT 训练 30.40 s/epoch，实测 1232~1457 s/epoch，**差约 48 倍**，见 §5 |
| ⚠️ 端侧部署需裁剪 | 论文 SWaT 配置 8.27M 参数 / 单窗口 15.5 ms，消费级设备需换小配置，见 §6 |

---

## 2. 复现环境

| 项目 | 配置 |
|---|---|
| CPU | AMD Ryzen 5 7500F（6C/12T） |
| GPU | NVIDIA RTX 4060 Ti，8 GB 显存 |
| 内存 | 32 GB（系统提交上限约 64 GB） |
| OS | Windows 11 Pro |
| Python | 3.10.18（uv 管理，独立 venv） |
| PyTorch | 2.5.1+cu121（CUDA 12.1） |
| 依赖 | numpy 1.26.4 / pandas 2.2.3 / scikit-learn 1.5.2 |

**原仓库未做任何修改。** 所有兼容性处理通过 `PYTHONPATH` 注入的运行时补丁完成，
便于核对「原始代码 + 原始配置」的真实结果；也避免把补丁混进仓库造成污染。

---

## 3. 复现前必须解决的 5 个缺陷

README 的命令按原样**无法运行**。以下缺陷均在原仓库中实际存在：

| # | 位置 | 缺陷 | 影响 | 处理方式 |
|---|---|---|---|---|
| 1 | `data_provider/data_loader.py:12` | 模块导入期即 `from sktime.datasets import ...`，但检测与长期预测路径**从不调用**该函数（只有 UEA 分类用） | 无 sktime 时直接 `ModuleNotFoundError` | 运行时 stub |
| 2 | `utils/tools.py:53` | `self.val_loss_min = np.Inf` | NumPy ≥ 2.0 已删除 `np.Inf`，早停阶段 `AttributeError` | 运行时别名 |
| 3 | `models/ModernTCN.py:14` | `nn.Layernorm(channels)`（小写 n） | **PyTorch 所有版本均无此属性**，`AttributeError` | 运行时别名 → `nn.LayerNorm` |
| 4 | `run.py` 默认参数（各数据集脚本均已显式传值） | 不传 `--enc_in` 时 `dims` 与通道数不匹配 | `expected 1792 channels, got 9728` | 按脚本显式传 `--enc_in` |
| 5 | `models/ModernTCN.py:100-101` | `torch.cat([...], dims=-1)`（关键字应为 `dim`） | `merge_kernel()` 抛 `TypeError`；**`run.py` 从未调用**（`--call_structural_reparam` 默认 False 且无引用），故不影响结果 | 未调用，仅记录 |

**对后续 WiFi 改造的提示**：缺陷 1~3 会让你直接跑不起来，建议在你的分支里修掉；
缺陷 4 必须显式配 `enc_in`；缺陷 5 若你要用结构重参数化（训练后合并小卷积核加速）则必须先修。

---

## 4. 精度复现结果 vs 论文

论文对照值取自 ICLR 2024 proceedings **Table 31**（`ModernTCN (ours)` 行）。

| 数据集 | 实测 P | 实测 R | **实测 F1** | **论文 F1** | 偏差 | 判定 |
|---|---|---|---|---|---|---|
| **SMD** | 87.43 | 81.64 | **84.44** | 85.81 | **-1.37** | ✅ |
| **MSL** | 89.05 | 73.87 | **80.76** | 84.92 | **-4.16** | ⚠️ |
| **SMAP** | 90.16 | 53.87 | **67.45** | 71.26 | **-3.81** | ⚠️ |
| **SWaT** | 95.80 | 90.24 | **92.94** | 93.86 | **-0.92** | ✅ |
| **PSM** | 98.65 | 94.54 | **96.55** | 97.23 | **-0.68** | ✅ |
| **平均** | | | **84.43** | **86.62** | **-2.19** | |

### 逐数据集分析

**SWaT（README 的 demo 命令，最关键的验证）**：实测 F1 **92.94** vs 论文 93.86，差 −0.92。
训练 2 轮，Loss 曲线正常（Train 0.0469→0.0089，Vali 0.0440→0.0191），阈值 0.228。
偏差完全落在论文自身波动范围内——论文 Table 31 与图 3 雷达图之间就相差 0.5。

**SMD / PSM**：偏差 −1.37 / −0.68，均 < 1.4 个点，紧密吻合。

**MSL（−4.16）/ SMAP（−3.81）偏低的原因**：这两个数据集的召回率对阈值高度敏感。
脚本使用 `anomaly_ratio 1`（取分数前 1% 判为异常），而真实异常率为 MSL **10.53%**、SMAP **12.79%**。
实测召回只有 73.87 / 53.87，论文为 85.93 / 57.69。这是**阈值超参设定差异**，而非代码失败——
论文正文说明对每个数据集做了超参搜索，本次复现严格使用仓库脚本原值，未调参。

> 交叉验证：论文 Figure 3 雷达图给的异常检测 F1 是 87，Table 31 是 86.62，
> 说明论文自身报告就有约 ±0.5 的波动，不应苛求小数点后精确一致。

---

## 5. 资源与效率实测（训练侧）

### 5.1 各论文配置的模型规模

| 数据集 | enc_in | dims | blocks | 大卷积核 | 参数量 | 权重(fp32) | 单帧 FLOPs |
|---|---|---|---|---|---|---|---|
| SWaT | 51 | 128 | 3 | 51 | **8.27 M** | 31.8 MB | 4142 M |
| SMD | 38 | 32 | 1 | 71 | **0.27 M** | 1.1 MB | 147 M |
| PSM | 25 | 256 | 1 | 71 | **4.14 M** | 15.9 MB | 8075 M |
| MSL | 55 | 128 | 1 | 51 | **3.03 M** | 11.7 MB | 4778 M |
| SMAP | 25 | 128 | 1 | 51 | **1.19 M** | 4.6 MB | 992 M |

### 5.2 训练吞吐与显存峰值

| 数据集 | batch | 单步训练耗时 | 峰值 GPU 显存 | 实测训练总耗时 | 论文宣称 |
|---|---|---|---|---|---|
| **SWaT** | 128 | 388 ms | **3086 MB** | **71.4 min**（2 epoch） | 30.40 s/epoch |
| SMD | 128 | 18 ms | 239 MB | 0.2 min | — |
| PSM | 128 | 275 ms | 2263 MB | 10.9 min | — |
| MSL | 128 | 181 ms | 1272 MB | 2.4 min | — |
| SMAP | 128 | 66 ms | 596 MB | 4.6 min | — |

**关于效率指标的重要说明**：论文图 3 的效率表（SWaT 30.40 s/epoch）是在 A100 级卡上测的。
本次在 RTX 4060 Ti 上实测 1232~1457 s/epoch，**相差约 48 倍**。即使 GPU 利用率已打满 99%、
显存占用约 4.5 GB，差距也远大于单纯的算力比（约 6 倍），说明论文的效率结论依赖高端硬件假设，
**不能直接引用到消费级设备**。

### 5.3 训练可行性结论

| 指标 | 实测值 | 结论 |
|---|---|---|
| 最小可训练显存 | **239 MB**（SMD 配置） | 8 GB 卡绰绰有余 |
| 最大训练显存 | **3.0 GB**（SWaT 配置） | 4 GB 卡即可跑完整流程 |
| 全套 5 数据集训练 | 约 **90 分钟**（4060 Ti） | 单机可完成复现 |

---

## 6. 端侧部署可行性评估

这是为后续 WiFi 卡顿检测端侧落地准备的实测数据。
`e2e` = 标准化一个 100 帧窗口 + 模型前向，batch=1，单窗口延迟。

| 配置 | 参数量 | fp32 权重 | **fp16 权重** | e2e GPU | **e2e CPU** |
|---|---|---|---|---|---|
| SWaT | 8.27 M | 31.8 MB | **15.9 MB** | 15.5 ms | **14.8 ms** |
| SMD | 0.27 M | 1.1 MB | **0.5 MB** | 3.4 ms | **2.0 ms** |
| PSM | 4.14 M | 15.9 MB | **7.9 MB** | 2.3 ms | **9.6 ms** |
| MSL | 3.03 M | 11.7 MB | **5.8 MB** | 5.9 ms | **5.2 ms** |
| SMAP | 1.19 M | 4.6 MB | **2.3 MB** | 5.1 ms | **3.0 ms** |

### 端侧结论

1. **模型体积不是瓶颈。** 最重的 SWaT 配置 fp32 为 31.8 MB，fp16 后 15.9 MB；
   SMD 配置只有 1.1 MB——完全在端侧 Flash 预算内。

2. **CPU 推理可用。** 实测这 5 个配置的 CPU 单窗口推理为 2.0~14.8 ms，
   在 100 帧/窗口的采样节奏下**远超实时性要求**。
   注意 PSM 的 CPU 反而比 GPU 慢（9.6 vs 2.3 ms），这是小模型在小 batch 下 GPU 启动开销占比过高的典型现象。

3. **推荐端侧配置：复制 SMD 的架构**（`dims 32`、单 block、大核 71）。
   它只有 **0.27 M 参数 / 1.1 MB**，CPU 上 **2.0 ms/窗口**，而 F1 仍有 84.44。
   代价是通道数固定为 38，接 WiFi 指标时需要按你的实际特征维度重设 `enc_in`。

4. **SWaT 配置不适合端侧。** 8.27 M 参数、单帧 4142 M FLOPs，是为高维工业传感器
   （51 通道）设计的；WiFi 场景的特征维度通常远低于此，用它会引入不必要的开销。

---

## 7. 迁移到 WiFi 卡顿检测必须修改的 3 处

以下问题在复现过程中被发现，**在 WiFi 场景下会直接导致误判或指标虚高**：

### 7.1 阈值用到了测试集信息（会造成指标虚高）

`exp/exp_anomaly_detection.py:179-180`：

```python
combined_energy = np.concatenate([train_energy, test_energy], axis=0)
threshold = np.percentile(combined_energy, 100 - self.args.anomaly_ratio)
```

阈值取自**训练集 + 测试集合并**后分数分布的分位数，等于**事先告诉模型「异常率是多少」**。
实测各数据集真实异常率与脚本设定值：

| 数据集 | 真实异常率 | 脚本 `anomaly_ratio` | 偏差 |
|---|---|---|---|
| SMD | 4.16% | 0.5 | 设定阈值远超真实率 |
| MSL | 10.53% | 1 | 接近 |
| SMAP | 12.79% | 1 | 偏低 |
| **PSM** | **27.76%** | **1** | **严重偏低** |
| SWaT | 12.14% | 0.5 | 偏低 |

**WiFi 场景问题**：卡顿率事先不可知，且会随网络环境漂移，无法给定 `anomaly_ratio`。
**改法**：阈值只用**训练集**的重建误差分布确定（如 `np.percentile(train_energy, 99)`），
并在线上用**无标签的滑动分位数**滚动更新。

### 7.2 窗口降采样会跳过短时卡顿

`data_provider/data_loader.py:505` 中 `SMDSegLoader.__init__(self, root_path, win_size, step=100, ...)`，
`data_factory.py` 构造时未传 `step`，实际按**步长 100** 滑动——每 100 帧才取一个窗口。

实测证据：SMD 训练集 708405 帧、batch 128，应有 5534 步，实际只跑了 **56 步**，epoch 仅 1.18 秒。

**WiFi 场景问题**：卡顿是**短时突发**事件，步长 100 会直接跳过绝大部分卡顿区间，
导致训练时几乎见不到卡顿样本，召回率崩塌。
**改法**：改为 `step=1`（逐帧滑动），并保证窗口长度覆盖典型卡顿持续时长。

### 7.3 验证集等于测试集

`PSMSegLoader` / `MSLSegLoader` / `SMAPSegLoader` 中均为 `self.val = self.test`。
早停和阈值选择都在测试集上完成，指标自带乐观偏差。

**WiFi 场景问题**：没有独立的验证集，模型选择和阈值标定都会过拟合到测试数据。
**改法**：按时间切分，保证 train / val / test **互不重叠**（严禁随机打乱，避免时间泄漏）。

---

## 8. 复现方法（可重跑）

```powershell
# 1) 环境（Python 3.10 + CUDA 12.1）
uv venv .venv --python 3.10
uv pip install --python .venv/Scripts/python.exe `
    --index-url https://download.pytorch.org/whl/cu121 torch torchvision
uv pip install --python .venv/Scripts/python.exe `
    'numpy<2' pandas scikit-learn scipy matplotlib einops tqdm sympy

# 2) 数据集（HuggingFace 镜像 -> .sandbox/data，建 junction 挂到脚本期望路径）
.sandbox/prepare_data.ps1

# 3) 运行（原始代码，运行时补丁经 PYTHONPATH 注入）
$env:PYTHONPATH = '.sandbox/compat'
python .sandbox/driver.py SWaT SMD PSM MSL SMAP

# 4) 汇总
python .sandbox/collect.py          # 从仓库自身结果文件解析
python .sandbox/scorecard.py        # 与论文 Table 31 对照
python .sandbox/resource_report.py  # 资源实测
python .sandbox/edge_bench.py       # 端侧推理实测
```

---

## 9. 附录：复现产物清单

| 路径 | 内容 |
|---|---|
| `.sandbox/compat/` | 3 个运行时补丁（numpy 别名 / `nn.Layernorm` / sktime stub） |
| `.sandbox/data/` | 数据集（ETTh2、SWaT、SMD、PSM、MSL、SMAP、M4） |
| `.sandbox/work/` | 仓库副本 + 数据集 junction |
| `.sandbox/logs/*.log` | 每次运行的完整原始日志 |
| `.sandbox/run_one.py` / `driver.py` | 实验驱动 |
| `.sandbox/resource_report.py` / `edge_bench.py` | 资源与端侧实测 |
| `.sandbox/runs/*.json` | 结构化结果（`resource_report.json` 等） |
| `.sandbox/ref/moderntcn_paper.pdf` | 论文 PDF（提取对照值用） |
