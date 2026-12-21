# Windows 启动说明

只查看已生成的回放时用浏览器打开 HTML 即可。标注、重新推理和实时监测需要先在仓库根目录准备一次环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| 入口 | 双击 | 把一份日志拖到脚本上 |
|---|---|---|
| [WiFi-QoE-Label.cmd](../WiFi-QoE-Label.cmd) | 选择已有场景或新设备 | 仅打开指定采集的[标注页](ANNOTATE.md) |
| [WiFi-QoE-Replay.cmd](../WiFi-QoE-Replay.cmd) | 打开[历史回放](results/replay.html) | 生成三模型结果，打开 `wifi_qoe\work\replay` 子目录的回放 |
| [WiFi-QoE.cmd](../WiFi-QoE.cmd) | 模拟实时监测，缺少环境时打开历史回放 | — |
| [WiFi-QoE-USB.cmd](../WiFi-QoE-USB.cmd) | 连接已授权的 USB 手机，需安装 hdc | — |

标注和实时看板需要保持启动窗口打开，按 Ctrl+C 停止服务。回放脚本也可按顺序传入日志和标注 CSV。自动化建议直接调用 [wifi_qoe.intake](README.md)，可指定固定的输出目录。

```powershell
.\WiFi-QoE-Replay.cmd "D:\logs\LOG_2026_1221_120336" "D:\labels\reviewed.csv"
```
