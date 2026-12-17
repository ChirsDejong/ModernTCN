# Windows 一键启动

在资源管理器打开仓库根目录（本机为 `D:\ModernTCN`）。**日常使用双击对应的脚本即可，不用输入命令。**

| 要做什么 | 双击 | 卡顿对照从哪里来 |
|---|---|---|
| 汇报技术方案 | [WiFi-QoE-Report.cmd](../WiFi-QoE-Report.cmd) | 浏览器打开 8 页报告，点击案例可直接开始回放。见 [换机演示](DEMO.md) |
| 看已有案例，拖动时间轴 | [WiFi-QoE-Replay.cmd](../WiFi-QoE-Replay.cmd) | 打开打包好的[离线回放页](results/replay.html)。按案例标明播放标注、游戏时延或候选现象 |
| 没手机，体验实时监测 | [WiFi-QoE.cmd](../WiFi-QoE.cmd) | 原速输入本地历史 hilog，实时算分。对照取自 [holdout.csv](holdout.csv) 里的历史播放器事件 |
| 审核预标注、补标和导出 | [WiFi-QoE-Label.cmd](../WiFi-QoE-Label.cmd) | 从本地日志找候选，再由人工确认。详见[标注工具](ANNOTATE.md) |
| 接 USB 手机看模型输出 | [WiFi-QoE-USB.cmd](../WiFi-QoE-USB.cmd) | **无实时真值**。请自行对照手机画面或录屏，工具不投屏、不判定预测对错 |

离线回放可以直接双击 `wifi_qoe\results\replay.html`，只需浏览器。汇报页也可直接双击，不用 Python。模拟、标注和 USB 需要本地环境，运行时会启动本地服务并打开网页。使用时保留启动窗口，浏览器没有自动打开时复制窗口打印的本机网址。关闭服务可在窗口按 Ctrl+C。

标注工具扫描 `上网慢日志` 中已有案例和新增设备目录。草稿放在 `wifi_qoe\work\baseline`，复核导出文件在该目录下的 `exports`。新导出不会自动改写已有回放页或训练表。

## 换电脑时

- 仓库不包含本机的 `.venv`、原始日志或 `wifi_qoe\work`。模拟与标注自动使用随仓脱敏日志，无需原始大包。未准备环境时，双击默认脚本会转入免安装的离线回放。USB 模式另需 hdc 与手机授权，见[实时监测说明](LIVE.md)。
- 若尚无 Python 环境，可在仓库根目录用 Windows PowerShell 一次性准备。以下示例使用已安装的 Python 3.10 和 CPU 版 PyTorch。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

已有可运行的训练环境时无需重新安装。请保留仓库原有 `ModernTCN-classification` 目录和 `wifi_qoe\results` 内的模型权重。
