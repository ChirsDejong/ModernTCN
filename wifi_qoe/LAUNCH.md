# Wi-Fi 看板启动、配置与回放验证

**生产复测只选「生产复测 v2」，优先小范围验证 HistGBDT。** 看历史结果直接双击回放脚本。新采集解压后可直接推理，评估误报率还需要核对正常时段。

## 双击哪个脚本

脚本都在仓库根目录。实时看板和回放看板有独立入口。

| 用途 | macOS | Windows | 打开后 |
|---|---|---|---|
| 真机实时 | [WiFi-QoE-USB.command](../WiFi-QoE-USB.command) | [WiFi-QoE-USB.cmd](../WiFi-QoE-USB.cmd) | 通过 hdc（设备调试工具）监听已授权的 USB 手机 |
| 模拟实时 | [WiFi-QoE.command](../WiFi-QoE.command) | [WiFi-QoE.cmd](../WiFi-QoE.cmd) | 逐秒输入样例日志，无需手机 |
| 离线回放 | [WiFi-QoE-Replay.command](../WiFi-QoE-Replay.command) | [WiFi-QoE-Replay.cmd](../WiFi-QoE-Replay.cmd) | 打开[已生成的 24 个历史窗口](results/replay.html)，无需 Python 或后台服务 |

实时、标注和新日志推理需要先在仓库根目录准备一次环境。macOS 按[首次运行说明](../README.md#第一次运行)创建 `.venv`。Windows 可用 PowerShell 执行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

实时看板会自动打开浏览器，保留启动窗口，按 Ctrl+C 停止。Windows 模拟入口在缺少 Python 环境时会自动打开历史回放。真机需要电脑能找到 `hdc`，并在手机上完成调试授权。若提示未找到工具，可将环境变量 `HDC_PATH` 设为 hdc 可执行文件的绝对路径，重启看板。详见[真机连接](LIVE.md#有手机后)。

## 三个选项怎么选

“补报”指模型已判正常，但额外证据让看板把这一秒改判为卡顿。**v2 是部署包使用的整套方案。** 实时页勾选 v2 后另外两项停用。要单独试验，在实时页取消 v2，或在回放页切换到「当前权重 · 固定阈值」，再勾选一项或两项。

| 选项 | 哪些模型受影响 | 当前秒怎么判 | 适用场景 |
|---|---|---|---|
| 生产复测 v2 | 全部，按模型分别处理 | ModernTCN 预热两秒后只按 0.60 判定。HistGBDT 和 CatBoost 门限分别降至约 0.461 和 0.557，最近 15 秒无有效收发时抑制报警。只有这两种树模型在分数未达门限时，先查 AP 断流，再查当秒是否同时满足 qoelevel 5、有效发包、下行低于 8 KiB/s | 与部署包对齐，推荐用于生产复测 |
| AP 断流辅助 | 三个模型都可补报 | 手机仍连着接入点（AP），近 6 秒中至少 5 秒有有效收发统计，下行均低于 2 KiB/s，至少 2 秒发包，还需近期高速下载或发包显著多于收包等证据 | 验证热点外网中断时能否更早报警。仅凭低速无法确认断网 |
| qoelevel 5 补报 | 三个模型都可补报 | 当秒最后一次主流量走 Wi-Fi 的有效应用上报为 5 就补报，无需检查是否发包或下行速率 | 测算应用报慢能多抓多少卡顿，同时检查新增误报 |

例如，三个模型已完成预热，分数都为 0.30，手机在发包，应用报 5，未触发 AP 断流。下行为 **100 KiB/s** 时，v2 三个模型均判正常，直接开启等级补报则三个都报警。下行降到 **4 KiB/s** 时，v2 的两种树模型会补报，ModernTCN 仍判正常。

两个实验开关只调整已有的当前秒判定和页面统计，原始分数、第 3 秒预警、两条慢网曲线保持不变。切换页面选项不会改写部署包或导出的 CSV、JSON。两项同时触发时优先显示 AP 原因。

[分模型回测表](LIVE.md#生产怎么选)中，v2 下 HistGBDT 在 11 月和 12 月两批的秒级 F1（综合命中和误报的指标）均最高。12 月单批最高的是 ModernTCN 双开，但同一组合在 11 月比 v2 多误报 300 秒。只看断网响应可单测 AP 辅助。更在意误报时，建议把 CatBoost 一起带到新设备上验证。

## 新日志需要做什么

1. **解压并保留原始时间戳。** 每次采集单独放一个目录，可直接传采集目录、其中的 `hilog/` 或单个文本日志。工具按时间读取同次采集的 `hilog.*.txt` 轮转文件，无需手工合并、切秒、提取特征或重新训练。文件名缺少年份时传 `--year 2026`，按实际年份替换。需要有效的主 Wi-Fi 轮询记录（如 `SignalPoll`），只保留慢网通知无法推理。
2. **按验证目标准备标注。** 无标注也能看曲线、报警和原因。只提供 `session,start,end` 可核对已标卡顿的命中和漏报。统计误报率还需在[标注页](ANNOTATE.md)核对整段，确认哪些秒正常。每份 CSV 对应一次采集的一个核对窗口，预标候选需人工确认。
3. **生成并打开新回放。** 在仓库根目录激活环境后，运行下方命令。有标注时追加 `--labels 标注.csv`。打开输出目录中的 `replay.html`，同目录还有逐秒明细 `seconds.csv` 和汇总 `summary.json`。双击根目录的回放脚本仍打开随仓历史页。

```bash
python -m wifi_qoe.intake wifi_qoe/demo_logs/capture_08 --out wifi_qoe/work/replay/capture_08
```

Windows 还可以把一份日志拖到 [WiFi-QoE-Label.cmd](../WiFi-QoE-Label.cmd) 进行标注，或拖到 [WiFi-QoE-Replay.cmd](../WiFi-QoE-Replay.cmd) 生成并打开新回放。双击标注脚本可选择场景。回放脚本第二个参数是标注 CSV。

```powershell
.\WiFi-QoE-Replay.cmd "D:\logs\LOG_2026_1221_120336" "D:\labels\reviewed.csv"
```

## 批量验证支持到哪一步

- **批量预标已支持。** `python -m wifi_qoe.annotate --root 上网慢日志 --prepare-only` 可扫描多份采集并生成 `suggestions.csv`。
- **批量回放可用循环逐份运行。** `intake` 一次处理一份采集，直接传多份采集的父目录不会递归回放。当前没有自动匹配各份标注、汇总跨采集指标的一键入口。[重建历史页](README.md#重建随仓回放)只处理已登记的场景。

下面的 macOS 示例在仓库根目录运行，两份样例各自输出一套 v2 结果。要计分，先准备同名标注文件，再在命令末尾、`|| break` 之前加上 `--labels "labels/$name.csv"`。

```bash
for name in capture_08 capture_09; do
  .venv/bin/python -m wifi_qoe.intake "wifi_qoe/demo_logs/$name" --out "wifi_qoe/work/replay/$name" || break
done
```

**带标注实测。** 将 [holdout.csv](holdout.csv) 按 `ecnu_roam_video` 和 `ecnu_roam_pm_video` 拆开，分别配给 `capture_08` 和 `capture_09`。每份输出 813 秒，HistGBDT 共命中 32/52 段卡顿，命中 114 秒、误报 63 秒。逐秒比对发现，历史页将两个核对窗口各自首尾的不足一秒也计为正常，新导入只计完整正常秒。因此正常秒分母分别为 1,079 和 1,075。

后续批量统计建议统一使用 [intake 的计分口径](README.md#脚本读取结果)，只读本次运行成功的结果。同一份采集的重叠窗口要去重，不同设备同期采集可分别计入。每个模型分别累加误报秒和正确判正常秒，用 `Σfp / (Σfp + Σtn)` 算误报率。没有核对正常时段的采集跳过该指标，避免把未知当作零误报。
