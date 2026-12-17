# 用 OpenHarmony WiFi 日志逐秒判断体验好差

**[8 页技术汇报](results/briefing.html) · [换机演示](DEMO.md) · [一键入口](LAUNCH.md)** · [卡顿时段标注](ANNOTATE.md) · [离线回放](results/replay.html)

真机 USB 只有预测与观测，没有实时标注。模拟手机的对照来自历史播放器事件。人工补标只需填开始和结束时间。

**[双击启动实时面板](../WiFi-QoE.cmd)** · [模拟手机与 USB 接入](LIVE.md) · [手机部署模型](MOBILE.md)

仓库已带 22 个窗口需要的脱敏日志。缺少原始采集时，回放、模拟和标注会自动读取演示切片。训练仍使用完整原始日志。

默认使用 hilog，按手机日志时间判断当前一秒的网络体验，并预测第 3 秒的状态。体验质量（QoE）以视频是否缓冲、冻结为主要参照，包含应用取数和服务器供数的影响。结果适合旁路观察，尚不能据此自动触发漫游、重扫或切换蜂窝。

[回测报告与时间线](REPORT.md) · [案例和标签](cases.md) · [各层日志覆盖](coverage.md) · [WiFi 源码和端侧接入](openharmony.md)

## 先看回放

**回放、模拟、USB 实盘都显示系统上报。** `QOE_SLOW=1` 表示慢网，`QOE_SLOW=0` 表示正常，`QOE_SLOW=NA` 表示没有有效上报。来自 Wi-Fi 主流量通道的应用质量等级，和模型判断分开显示。实时服务每个结算秒打印一行，100 毫秒预判不重复打印。命令行回放、标准输入和导出的 CSV 在最后一列输出 `QOE_SLOW`。半秒模式沿用最近完整自然秒的上报。

**[打开离线回放面板](results/replay.html)**。也可在资源管理器双击 `wifi_qoe\results\replay.html`，不需要启动服务。除 22 个历史窗口外，使用本机完整原始采集生成时还会附上[12 月 17 日实盘断网](results/replay.html#case=outage&sec=24)，独立标注见 [outage.csv](outage.csv)，不参加训练。按空格播放或暂停，拖动进度条或点击曲线定位，可直接跳到下一处误报、漏报、卡顿或低速提示。

- 默认选择“当前模型 + 规则”，将 hilog 模型的动态阈值与延续判定直接和应用等级 5 的 `QOE_SLOW` 比较。打开[两台手机汇总](results/replay.html#case=ecnu_roam_pm_video&group=1)，用“下一处分歧”核查当前场景。上表只要求双方同秒均可判且有标注。“规则”轨道是[独立纯规则](rules.py)，不限制这张表的样本。WiFiPro 和 DPS 两行单列接收事件与厂商通知。详见[策略对比报告](QOE_COMPARISON.md)。
- 回放面板逐秒显示生成页面时的电脑推理耗时和场景 P95，即 95% 的调用不超过的时长。原留组或留后分数没有计时，显示同秒当前权重复算耗时供参考，半秒归档无计时。详情见[实时计时口径](LIVE.md)。
- [随仓回测报告与数据](results/rule_backtest/README.md) · [卷积核、输入与采样实验](results/rule_backtest/EXPERIMENTS.md)。本机用 `python -m wifi_qoe.rule_backtest` 回测原始日志，无需训练。重跑结果在 `wifi_qoe/work/rule_backtest/`。只用 11 月数据选择单一低速门槛，12 月直接验证。切片不重复计入。无有效轮询的采集只做覆盖统计，未标注的时间不统计误报。

- 先选华师大 Mate90 PM 和 Mate90 两个漫游直播窗口。在 hilog 下切换“回测结果”“半秒更新”和两种控制误报的实验，对比同场两台设备。整秒模式以观测秒和标注重叠计分。半秒模式按出分时刻是否仍在卡顿计分。
- 选 XT2 窗口 6，点击“下一条线索”再点“下一处低速”。可看到 22:52:15.247 的主接口快提示、模型判断、收包量与最近一次应用占比。事件仅是候选暂停，不按视频真值计分。
- “回测结果”使用封存的留组或留后分数。“当前权重 · 固定阈值”按当前解析器重新推理并加入断开规则。真实输入从日志按时间计算，离线页面只播放已生成的结果，不会连接设备或上传日志。

[字段与每轮实验](STRATEGY.md) · [标注模板](label_template.csv) · [数据迭代](LABELING.md) · [训练计时](TRAINING.md) · [部署资源](DEPLOYMENT.md)

## 高频输入和对照

[100 ms SignalPoll 实验](CADENCE.md) 需要配套 Wi-Fi 服务。USB 可在新轮询到达时预判，原有模型、动态阈值和曲线按秒结算。USB 与回放都显示[Wi-Fi QoE 上报及原始通道分数](LIVE.md)，绿色阶梯线为 1 卡、0 不卡。演示时可选择标有“QoE”的回放场景，或在实时模拟中点击“淘宝直播 · QoE 对照”。用新日志更新同一批案例时，依次运行 `python -m wifi_qoe.prepare` 和 `python -m wifi_qoe.panel`，旧缓存缺少上报字段。

[动态阈值与前台视频操作实验](ADAPTIVE.md) 使用 `--adaptive`，保留 hilog 风险分并逐秒打印两个阈值。离线回放可用 `--activity` 提供明确的亮灭屏和暂停、播放操作。实时面板的 USB 和模拟模式默认按动态阈值判定，固定阈值仅供对照。命令行回放默认仍用固定阈值。

```powershell
Set-Location D:\ModernTCN
$py = '.\.venv\Scripts\python.exe'
& $py -m wifi_qoe --case ecnu_roam_pm_video --half-second --speed 1
& $py -m wifi_qoe --case ecnu_roam_video --relative site_limit
& $py -m wifi_qoe --case ecnu_roam_pm_video --relative pooled
$xt = '.\wifi_qoe\demo_logs\capture_02'
& $py -S -m wifi_qoe.fast --input $xt
```

上述命令彼此独立。`--half-second` 用同一个模型交错计算两个 1 秒窗口，第一列为窗口起点，约 1 秒后出分。`--relative` 在原分数上做设备内比较。`site_limit` 限制各场景误报，`pooled` 限制总体误报。两项只用于默认 hilog，互斥。`wifi_qoe.fast` 是不依赖 PyTorch 的主接口即时收包提示，不等待应用统计。可用 `--input -` 实时输入。解释见 [反馈频率](CADENCE.md) 和 [供数慢实验](RX_STUDY.md)。

## 更新自己的数据

先按 [标注规范](LABELING.md) 和 [模板](label_template.csv) 整理新增事件。推荐用独立目录比较候选结果，原模型保持不变。去掉 `--add` 可用现有数据重跑。

```powershell
& $py -m wifi_qoe.labels --add .\new_labels.csv
& $py -m wifi_qoe.iterate --add .\new_labels.csv --out wifi_qoe\work\exp01
```

新目录保存两张标注表、数值缓存、三组训练结果和 `results\replay.html`。新面板包含本次数据计算的三组模型、主接口快提示和日志中可用的原始 QoE 判定。专项实验依赖指定对照场景，不会自动挪用旧数据。若单独更新本仓回放，先按下方步骤更新主结果，按需执行 `wifi_qoe.rx_study`、`wifi_qoe.relative`、`wifi_qoe.half_second` 重新统计专项结果，最后执行 `& $py -m wifi_qoe.panel`。如果更换数据集，优先用独立目录流程。

## 直接运行

在 PowerShell 中进入实际仓库。已有 3 份训练好的权重，不用先训练。默认尽快输出，追加 `--speed 1` 按原速播放，`--speed 10` 为十倍速。日志缺整秒时跳过空档重新计时。按 Ctrl+C 停止。

```powershell
Set-Location D:\ModernTCN
$py = '.\.venv\Scripts\python.exe'
& $py -m wifi_qoe --case taobao_w1 --speed 1
```

比较同一段复测。`--fused` 加入内核日志 kmsg。`--framework` 仅把框架侧信号、流量、扫描和状态特征送入模型，去掉厂商的往返时延和重传率字段。输出文件保存为带 UTF-8 签名的 CSV，可直接用 Excel 打开。指定已有文件会覆盖。

```powershell
& $py -m wifi_qoe --case ecnu_roam_pm_video --output wifi_qoe\work\pm_hilog.csv
& $py -m wifi_qoe --case ecnu_roam_pm_video --fused --output wifi_qoe\work\pm_fused.csv
& $py -m wifi_qoe --case ecnu_roam_pm_video --framework --output wifi_qoe\work\pm_framework.csv
```

常用案例有 `ecnu_live`、`ecnu_weak`、`sjtu`、`fudan`、`fudan_patch`、`taobao_w1`、`taobao_w2`、`ecnu_roam_video`、`ecnu_roam_pm_video`、`shu_game`、`dns_w1` 至 `dns_w4`、`xt2_w1` 至 `xt2_w6`。案例名只负责找目录和播放起止时间，模型用窗口前已到达的日志预热。对新日志使用 `--input`，无需任何标注表。

```powershell
$device = '.\wifi_qoe\demo_logs\capture_08'
& $py -m wifi_qoe --input $device
& $py -m wifi_qoe --input "$device\hilog" --kmsg "$device\kmsg"
```

`--input` 可传单台设备目录、hilog 目录或单个文本文件。识别 `hilog.*.txt` 和 `hilog_kmsg.*`，按文件名中日期和时刻排序，轮转编号从 999 回到 000 不影响顺序。文件名不含 `YYYYMMDD-HHMMSS` 时需指定 `--year 2026`。每组只处理一台设备。不能将不同手机的文件混在同一输入目录。

## 实时输入

`--input -` 持续从标准输入读原始文本。以下示例监视本机正在追加的文件，换成实际的文件路径即可。若已配置设备工具，也可以把设备的 hilog 文本输出直接通过管道送入相同命令。

```powershell
Get-Content -LiteralPath 'D:\logs\live_hilog.txt' -Tail 0 -Wait -Encoding utf8 |
    & $py -m wifi_qoe --input - --year 2026
```

每行开头形如 `11-19 20:02:01.263`。按设备本地时间处理，标准输入默认本年，跨年需分段指定年份。收到下一秒的首行才结算上一秒，结束输入时结算最后一秒。已输出秒的迟到行舍弃。没有任何输入时不凭空补行，长时间断档后清空历史。融合实时流需让两种原始记录按时间进入同一个管道，加 `--fused`，内核行时间戳后应为 `<数字>`。离线的两目录输入能自动合并。

**接口识别。** 用连接回调标明主接口 wlan0，单独排除淘宝案例中的第二接口 wlan1。其他设备均保留各自的主接口。只截取一小段且没有连接回调时，还可依据同秒 `AIWifiInfo` 的四个收发计数匹配，属于推断。日志既无接口标识也无匹配证据时，结果会是未知。框架版也需要能识别主接口。正式接入应直接在 WiFi 服务采集处传入接口名。

## 如何读一行输出

| 列 | 含义 |
|---|---|
| 观测秒 | 例如 20:02:01 代表从 20:02:01.000 到 20:02:02.000 前的观测 |
| 当前、当前风险分 | 到秒尾判断刚过去的一秒。默认分数达到 0.60 报差。分数越高越危险，未校准为真实概率 |
| 第3秒、第3秒风险分 | 对上例的 20:02:04 这一秒判断，默认达到 0.52 报差。从出分到目标秒开始约 2 秒，另有采集延迟 |
| 依据 | 明确断开且尚未重连时直接输出差，依据为已断开。没有可靠轮询或超过 4 秒未更新时输出未知。两种情况均不填风险分 |
| 内核匹配 | 1 表示本秒找到了主接口唯一对应的内核样本。0 表示未使用或未匹配，不能解释成零重传 |

`--case` 和 `--input` 使用全量重训权重。要看**未参与训练的场次**，请打开 [11 月逐秒留组回测](results/hilog.csv) 和 [12 月逐秒验证](results/dec_hilog.csv)。11 月演示回放与留组分数不同是预期行为。

## 重做实验

新环境使用 Python 3.10、NumPy 1.26.4 和 PyTorch 2.5.1 即可运行此模块。本机 `D:\ModernTCN\.venv` 已迁移原环境的 51 个包，使用 PyTorch 2.5.1+cu121。WiFi QoE 训练自动按 CUDA、MPS、CPU 的顺序选择可用设备。Mac 上的 MPS（Metal Performance Shaders）让 PyTorch 使用 Apple GPU。回放和实时推理仍使用 CPU。

在 Mac 的仓库根目录可以先查看训练设备。备齐与标注表匹配的完整原始日志后，再执行第二条命令。看到 `training on mps` 表示正在用 Apple GPU 训练。输出目录须为新目录，已有模型会保留。

```bash
.venv/bin/python -c 'from wifi_qoe.train import training_device; print(training_device())'
.venv/bin/python -m wifi_qoe.iterate --root ./上网慢日志 --out wifi_qoe/work/mac01
```

```powershell
& $py -m wifi_qoe.prepare
& $py -m wifi_qoe.train
& $py -m wifi_qoe.evaluate
& $py -m unittest discover -s wifi_qoe -v
```

- `prepare` 逐设备读取原始日志，缓存数值和时间到 `wifi_qoe/work`。更换日志或修改解析代码后先重做这一步。
- `train` 训练三组并更新 `results` 内的权重、调参记录和逐秒预测。`--mode hilog` 可单独重训一组。`evaluate` 读取三组结果和独立标签表，更新验证指标及事件明细。数据不在默认位置时三步均可加 `--root`。
- `results/round1_*.json` 是第一轮实验记录。图和文字报告是本次实验快照。原始日志、工作缓存和虚拟环境不纳入 Git。
- 代码复用 [原仓库分类模型](../ModernTCN-classification/models/ModernTCN.py)，入口为 [model.py](model.py)。窗口每秒向前移动一格，只用当时已收到的数据。两个输出分别学习当前秒和第 3 秒是否处于卡顿，逐秒回测不使用事后扩展预测区间的修正。
