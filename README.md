# Wi-Fi 卡顿检测

用同一份 OpenHarmony hilog 比较 **ModernTCN、HistGBDT 和 CatBoost**。回放、实时看板和部署包默认使用 `field_trial_v2`，每秒只判断当前是否卡顿。ModernTCN 使用权重中保存的固定门限 0.60，前两秒只采样。两棵树保留断流和应用等级辅助。看板另有第 3 秒预警，供历史对照。

[打开 24 个历史窗口的离线回放](wifi_qoe/results/replay.html) · [三模型回测结果](wifi_models/results/FIELD_TRIAL.md) · [端侧 ONNX 包](wifi_models/results/WiFi-field-v2.zip) · [macOS 和 Windows 一键启动、配置与批量验证](wifi_qoe/LAUNCH.md)

## 第一次运行

在仓库根目录使用 Python 3.11 或 3.12。仅打开已生成的离线回放时，直接用浏览器打开 HTML 即可。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 每次收到一份新日志

以下命令使用随仓脱敏样例。将 `wifi_qoe/demo_logs/capture_08` 换成采集目录、其下的 `hilog` 目录或单个解压后的日志文件。文件名缺少年份时加 `--year 2026`，年份与设备时间一致。

**有人工记录或需要核对视频时**，用[标注页](wifi_qoe/ANNOTATE.md)检查预标、补标或修改起止时间。导出 CSV 后点“生成三模型回放”，再点“打开回放”。只有确认整段都核对过时才勾选“已核对整段”。

```bash
python -m wifi_qoe.annotate --input wifi_qoe/demo_logs/capture_08
```

**直接生成三模型结果时**，每次传入一份采集。有标注可在同一命令后加 `--labels 导出文件.csv`。[批量回放](wifi_qoe/LAUNCH.md#批量验证支持到哪一步)可循环调用，每份采集使用不同的输出目录，重跑会更新该目录的三份结果。

```bash
python -m wifi_qoe.intake wifi_qoe/demo_logs/capture_08 --out wifi_qoe/work/replay/capture_08
```

| 文件 | 用途 |
|---|---|
| `replay.html` | 离线拖动时间轴，查看三个模型、系统 QoE、标注和异常原因 |
| `seconds.csv` | 逐秒读取输入观测、三模型的分数、门限、判定和原因 |
| `summary.json` | 统计有效秒、报警、命中和误报，命令成功时也向标准输出写入一行 JSON |

没有标注时只看报警，未核验时段不计对错。只标卡顿时可看命中与漏报，误报率为 `null`。[自动化参数和统计口径](wifi_qoe/README.md)

## 实时看板

```bash
python -m wifi_qoe.live --mock
python -m wifi_qoe.live --usb
```

任选一条运行。模拟模式按手机时间播放历史日志。USB 真机模式需要 hdc 和已授权的测试手机。两种模式均可手动标记和导出 CSV，关闭服务前先导出。[实时对照和设备接入](wifi_qoe/LIVE.md)

## 仓库结构

- [wifi_models/](wifi_models/README.md) 按模型分目录，保留论文代码、三款权重、回测和端侧部署说明。
- [wifi_qoe/](wifi_qoe/README.md) 负责日志解析、标注、逐秒判断、看板及测试。历史回放来自脱敏切片、已核验标签和必要的历史分数。
- 原始采集建议放在仓库外。`wifi_qoe/work/` 保存本地标注和回放，`wifi_models/runs/` 保存训练实验。两者都不会提交。**清理工作目录前请先备份个人草稿和导出。**
