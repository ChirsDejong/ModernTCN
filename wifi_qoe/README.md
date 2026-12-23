# 单份 hilog 的自动化回放

[环境准备](../README.md) · [人工标注](ANNOTATE.md) · [实时看板](LIVE.md) · [历史标签来源](cases.md) · [训练清单](LABELING.md) · [OpenHarmony 指标](openharmony.md)

从仓库根目录运行。`intake` 一次接收一个采集目录、一层 `hilog` 目录或单个文件。目录内按 `hilog.*.txt` 读取，支持日志轮转。压缩文件需先解压。以下脚本可直接运行，输入和输出路径可以带空格。

```bash
set -e
log="wifi_qoe/demo_logs/capture_08"
out="wifi_qoe/work/replay/capture_08"
python -m wifi_qoe.intake "$log" --out "$out"
```

需要预标候选而不启动浏览器时，运行 `python -m wifi_qoe.annotate --input "$log" --work wifi_qoe/work/review/capture_08 --prepare-only`。候选表 `suggestions.csv` 仅作人工核对线索。去掉 `--prepare-only` 可继续标注。

## 接入标注与计分

- `--labels` 接受标注页导出的单窗口 CSV。实时页也可导出 `session,start,end` 三列，表示只确认这些卡顿区间。标注使用手机本地时间，精确到毫秒，包含开始、不含结束。重叠或相接的卡顿区间合并。
- 勾选“已核对整段”后，CSV 增加 `window_start,window_end,confidence`。`high` 表示卡顿，`ignore` 表示跳过，`normal` 表示单行覆盖整段正常。三列表也可同时传 `--window-start` 和 `--window-end` 指定已完整核对的时间范围，格式如 `"2026-12-01 15:52:16"`。
- 与卡顿相交的自然秒算卡顿。只有核对范围内完整、有效且未标卡顿的秒才算正常。断档超过 5 秒时按多段展示，不允许一次标注跨越断档。主接口断开或没有有效输入的秒跳过推理。
- 例子使用 12 月 21 日的人工断网记录。需要本机保留对应原始采集，历史回放页可直接查看该案例。

```bash
python -m wifi_qoe.intake wifi_qoe/demo_logs/LOG_2026_1221_120336 --labels wifi_qoe/ap_1221.csv --out wifi_qoe/work/replay/ap_1221
```

## 脚本读取结果

程序退出码为 0 时读取 `summary.json` 或标准输出。参数错误、时间不匹配、无有效主 Wi-Fi 轮询等情况返回非零退出码，此时不要读取同目录的旧结果。文件均在本机生成，回放页无需后台服务。

| 字段 | 含义 |
|---|---|
| `seconds`、`labelled_seconds` | 输出覆盖的秒数和已核验秒数。跨长断档时不会为间隔生成整段空行 |
| `models.<模型>.scored_seconds`、`alarms` | 有结果的秒数和报差秒数，包含未标注时段 |
| `covered_events`、`hit_events` | 至少有一秒可判的卡顿段数，其中至少一次报差的段数 |
| `tp`、`fn`、`fp`、`tn` | 命中、漏报、误报、正确判正常的秒数。没有相应对照数据时为 `null` |
| `recall`、`false_positive_rate` | 命中秒 / 可判卡顿秒，误报秒 / 可判正常秒。分母为零时为 `null` |

`seconds.csv` 中 `truth` 空白表示未标注或已排除，`state` 区分 `scored`、`down` 和 `unknown`。每种模型的 `stalled` 是当前秒最终判定。`reason` 为 `model` 时按模型分数判断，`ap` 为树模型断流补报，`level` 为等级 5 结合有发少收补报，`idle` 为窗口内没有有效收发。`qoeLevel` 是应用上报等级，`qoe_slow` 沿用服务接收或状态机处理任一命中就计 1 的合并口径。末尾两列 `qoe_received_ms`、`app_slow_ms` 对应看板的 `QOE_SLOW`、`APP_SLOW`，记录各阶段在本秒内首次出现的毫秒值，空白表示未见该阶段日志。详见[判定说明](LIVE.md)。

ModernTCN 从连续取得的第 3 个样本起按固定门限 0.60 逐秒判定。冷启动或断档后头两秒的 `modern_tcn_reason` 为 `warming`，保留风险分，`modern_tcn_stalled` 留空，统计时跳过。树模型可在同一秒出结果，三者的可判秒数可能不同。回放下方对比表只统计三者都可判的秒。

## 重建随仓回放

仅在更新脱敏样本或看板模板时执行。提取器只处理索引中的设备，避免新日志混入历史结果。12 月 17 日只有历史存档，该场景只能查看已有 ModernTCN 记录。12 月 21 日使用已保存的数值切片。

```bash
python -m wifi_qoe.prepare --root wifi_qoe/demo_logs
python -m wifi_qoe.panel --root wifi_qoe/demo_logs
```

[回放页](results/replay.html)默认展示三模型当前权重和 v2 判定。“回测结果”保留原分组训练或留后验证的归档得分。在开发集上回放当前权重时，模型可能已见过相应场景。
