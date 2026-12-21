# Wi-Fi 当前卡顿检测

## 生产复测 v2

源仓库与 `WiFi-field-v2.zip` 共用 `field_trial_v2`，每秒判断刚结束的这一秒是否卡顿。**ModernTCN 恢复固定门限 0.60**，两棵树沿用 v1 的判定方式。三个 ONNX 文件的权重保持不变。手机接入时需同步更新图外判定代码和配置，单独执行 ONNX 只得到风险分。

| 方案 | 当前风险门限 | 补报条件 |
|---|---:|---|
| ModernTCN | 固定 0.60 | 无 |
| HistGBDT | 原阈值 − 0.10，约 0.461 | AP 断流，或应用等级 5 且有发少收 |
| CatBoost | 原阈值 − 0.05，约 0.557 | AP 断流，或应用等级 5 且有发少收 |

1. 主 Wi-Fi 未连接或当前秒没有有效输入时，跳过推理并清空历史。重新开始采样后，历史不足 15 秒时在左侧补整行 NaN，JSON 中以 `null` 表示。用 0 填满缺失行会让程序误以为已有完整观测。
2. **ModernTCN** 在连续观测不足 3 秒时返回风险分、`stalled=null` 和 `reason="warming"`。这两秒不计入命中、误报或正常秒。从第 3 秒起，分数大于等于 0.60 即判卡顿，低于 0.60 即判正常。空闲时同样比较分数，不根据流量改变门限，不延续上一秒的报警。
3. **HistGBDT 和 CatBoost** 在 15 秒窗口内至少有一次有效差分显示收包或发包时才可报警。先比较分数与门限，再检查下文 AP 断流辅助，最后检查应用等级补报。等级补报要求当前秒主 Wi-Fi 的最后一条有效应用上报为 5、收发差分有效、发包速率大于 0、下行低于 8,192 B/s。无上报时省略 `level` 或传 `None`。等级 4 和缺报均不撤销原报警。

集成时调用 `detector.evaluate(history, level=level)`，返回风险分 `risk`、实际门限 `threshold`、最终判定 `stalled`、补报标志 `assisted` 和原因 `reason`。`model` 表示按分数判定，`warming` 表示采样中。仅树模型使用 `ap`（断流补报）、`level`（等级 5 且有发少收）和 `idle`（没有有效收发）。端侧需移植包内 `wifi_qoe/field_trial.py`，使用树模型时还需 `wifi_qoe/outage.py`。

## 模型文件

三个模型可独立使用，按需加载一个即可。`current/manifest.json` 提供输入顺序和基础阈值，只有两棵树需要按上表调整阈值。文件体积不含推理库和运行内存。

| 模型 | 只检测当前秒 | ONNX 输入 | 读取的风险分 | 文件大小 |
|---|---|---|---|---:|
| ModernTCN | `modern_tcn_t0.onnx` | `history [1, 15, 15]` | `risk[0, 0]` | 73,768 B，72.0 KiB |
| HistGBDT | `hist_gbdt_t0.onnx` | `features [1, 210]` | `probabilities[0, 1]` | 107,550 B，105.0 KiB |
| CatBoost | `catboost_t0.onnx` | `features [1, 210]` | `probabilities[0, 1]` | 157,312 B，153.6 KiB |

两个树模型输出正常和卡顿两个类别的概率，两列均对应当前秒。取卡顿概率，再按上面的规则判定。图内的 `label` 没有使用这套阈值。ModernTCN 在导出时仅保留当前秒分类输出。

## 运行便携包

在解压目录执行以下命令。示例在 Python 3.12、NumPy 1.26.4 和 ONNX Runtime 1.22.1 的电脑 CPU 上验证。无需训练库。

```bash
python -m pip install numpy==1.26.4 onnxruntime==1.22.1
python -m current.detect modern_tcn
python -m current.detect hist_gbdt
python -m current.detect catboost
python -m current.detect hist_gbdt current/example.json
python -m current.detect hist_gbdt current/example.json --level 5
```

默认使用 `current/example.json` 的一个已提取窗口。将该路径换成自己的 JSON 文件即可。持续运行时，先调用一次 `detector = Detector("hist_gbdt")`，每秒调用 `risk, stalled = detector.predict(history, level=level)`。从 `current.detect` 导入 `Detector`。需要在源仓库根目录运行时，模块名改用 `wifi_models.results.current.detect`。

### AP 断流辅助

手机连接 Wi-Fi 时，只有 HistGBDT 和 CatBoost 启用接入点（AP）断流辅助。若模型风险低于门限且由辅助规则报差，`assisted` 为 `true`。

规则使用标准化前的 15 列输入。最近 6 秒至少有 5 次有效差分，当前秒有效，最多允许缺一次轮询。有效秒下行均低于 2 KiB/s，至少 2 秒仍发包。还需满足以下任一条件：此前 9 秒中至少 2 秒下行达到 512 KiB/s，或最近 6 秒有效发包速率之和至少 6 且大于收包速率之和的 3 倍。连接状态变化、计数回退和断开会中断历史。调用方遇到主接口断开或采样断档时应清空窗口。此规则使用过一段人工断网日志做设计，需在正常分段下载和空闲场景继续验证。

## 输入的 15 项指标

`history` 为从旧到新排列的 15 行，每行代表一秒的 15 项数值。用源仓库 `wifi_qoe/stream.py` 的 `FeatureState.update` 提取特征，再按以下顺序选列。示例接收的是已提取的数值，不直接读取日志文本。表中的 log1p 表示 ln(1 + x)，示例文件已做此变换。

| 序号 | 字段 | 输入值 |
|---:|---|---|
| 1 | ul_delay | 上行时延取非负值后做 log1p |
| 2 | rx | 每秒接收字节数做 log1p |
| 3 | tx | 每秒发送字节数做 log1p |
| 4 | rx_pps | 每秒接收包数做 log1p |
| 5 | tx_pps | 每秒发送包数做 log1p |
| 6 | tx_fail | 每秒发送失败计数增量按时间折算后做 log1p |
| 7 | has_delta | 本秒收发计数差分是否有效，1 表示有效 |
| 8 | rx_drop | 此前至多 12 次有效下行速率的峰值与当前速率分别做 log1p 后相减，负值记 0 |
| 9 | rtt | Wi-Fi 网络往返时延做 log1p |
| 10 | app_rtt | 应用往返时延做 log1p |
| 11 | has_rtt | 本秒是否匹配到网络或应用往返时延，1 表示有 |
| 12 | scan | 主接口本秒是否开始扫描 |
| 13 | wpa | 主接口本秒是否出现连接状态机状态变化 |
| 14 | disconnect | 主接口本秒是否出现 CTRL-EVENT-DISCONNECTED 事件 |
| 15 | poll_age | 距离最近一次有效主接口轮询的秒数 |

缺少有效差分时，第 2 至 8 项按解析器规则填 0。缺失的时延项填 0。冷启动在窗口左侧补整行 null，时间中断或本秒输入无效时清空历史，不给无输入的当前秒打分。断开事件与持续断开状态是两件事，实时处理应优先单列已确认的断开状态。

ModernTCN 图内完成标准化。两个树模型在图外用 float32 对每列计算 `(x - mean) / scale`，限制到 [-4, 4]，再将 NaN 置 0。按顺序拼接末秒、最近 3 秒均值减前 12 秒均值、最近 3 秒、5 秒、15 秒各自的均值、总体标准差、最小值和最大值。共 14 组，每组 15 个数。具体实现见 `wifi_models/transforms.py` 的 `statistics`。

## 在源仓库重新校验并打包

在仓库根目录执行以下命令。校验直接读取随仓日志切片、看板权重和 `wifi_models/results/current/` 下的三个 ONNX 文件，无需重训或训练缓存。

```bash
python -m pip install -r wifi_models/requirements.txt onnxruntime==1.22.1
python -m wifi_models.export_current
```

脚本先检查 ModernTCN 冷启动前 3 秒，再对留出集逐秒比较 ONNX 与看板推理。当前随仓切片共 1,313 个窗口，风险分绝对误差上限为 `2e-6`，实际阈值、是否卡顿和判定原因须一致。通过后生成 `wifi_models/results/WiFi-field-v2.zip`，校验统计保存在 `wifi_qoe/work/onnx-verification.json`。该校验只验证实现一致性，不衡量对新场景的预测准确率。

若需重新转换权重，先准备可信的本地训练目录，其中应包含两种树模型在种子 `20261216` 下的 `model.joblib`。ModernTCN 读取 `wifi_qoe/results/hilog.pt`。以下命令仅在训练后需要，生成的模型和清单先放入独立目录。

```bash
python -m pip install onnx==1.17.0 skl2onnx==1.19.1
python -m wifi_models.export_onnx --run wifi_models/runs/bundled --out wifi_models/runs/onnx
```

替换随仓权重时，同步更新看板权重、`current/` 下的三个 ONNX 和 `manifest.json`，再执行上述打包校验。

手机推理库需要支持所用算子。两类树模型使用 ONNX-ML 的 TreeEnsembleClassifier，HistGBDT 用版本 1，CatBoost 用版本 2。手机上的兼容性、时延、内存和功耗仍待实测。
