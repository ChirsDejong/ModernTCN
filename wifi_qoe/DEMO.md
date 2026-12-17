# 换一台电脑，怎样演示

## 开会前

```powershell
git clone --depth 1 https://github.com/ChirsDejong/ModernTCN.git
Set-Location ModernTCN
```

**只做汇报和回放，不用装 Python、下载数据集或接手机。** 在资源管理器双击 [WiFi-QoE-Report.cmd](../WiFi-QoE-Report.cmd)，或直接用浏览器打开 [briefing.html](results/briefing.html)。请保留目录结构，这样汇报可以打开回放和证据文件。GitHub 网页里看到的 HTML 源码需要先下载到本机。

## 现场建议顺序

1. 用左右方向键切换 8 页报告，右下角可全屏或打印为 PDF。第 2 页拖动滑块，看相同信号强度下收包和风险分怎样变化。
2. 点击报告中的“打开离线演示”，新标签页会定位华师大 Mate90 PM 的 15:52:14 并原速播放。约 6 秒后进入首段播放器缓冲，能看到模型在起始秒漏报，随后连续报差。没有浏览器弹出窗口时，直接双击 [WiFi-QoE-Replay.cmd](../WiFi-QoE-Replay.cmd)，选同一案例再点“下一段卡顿”。
3. 切到同场 Mate90，看 4/24 与 24/28 的设备差异。切到 XT2 窗口 6，点“下一条线索”再点“下一处低速”，查看 22:52:15.247 的补充提示。这个时段只有候选暂停证据。
4. 关闭回放标签页，继续按报告顺序汇报。第 5 页是同输入计算开销对照，第 6 页是独立日期复测，第 7 页展示局限。建议下一步只旁路记录，先在真机上验证，不联动切网。

浏览器回放展示的是已计算的逐秒结果，页面不执行模型。电脑还没有 `.venv` 时，默认的 `WiFi-QoE.cmd` 也会转到离线回放。

## 需要现场跑模型时

先按 [Windows 启动说明](LAUNCH.md) 装好 CPU 版环境。Python 会优先找完整的 `上网慢日志`。默认目录缺失或没有相应 hilog 时，自动选择 [demo_logs](demo_logs/index.json) 的脱敏切片，不需要另拷数 GB 的原始日志。自定义的 `--root` 不会悄悄换源。原始目录不完整时，可显式指定演示目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m wifi_qoe --case ecnu_roam_pm_video --speed 1
& $py -m wifi_qoe --case taobao_w1 --fused --speed 5
& $py -m wifi_qoe --root wifi_qoe\demo_logs --case xt2_w6
```

三条命令可以分别运行。有环境时也可直接双击 [WiFi-QoE.cmd](../WiFi-QoE.cmd)，它会用历史 hilog 模拟手机，电脑载入权重实时推理。双击 [WiFi-QoE-Label.cmd](../WiFi-QoE-Label.cmd) 可复核日志预标。真机 USB 模式需要设备和 hdc，它不会拿演示数据冒充真机。

## 这次随仓带了什么

| 用途 | 文件 | 范围 |
|---|---|---|
| 默认模型、框架字段版、时间轴和播放器预标 | 20 份 hilog | 主接口连接、收发与时延数值、扫描状态、播放缓冲与冻结证据 |
| 融合版和标注页网络佐证 | 17 份 kmsg | 可供主接口匹配的驱动轮询、查询耗时、扫描、漫游 |
| 目录定位 | 1 份 index.json | 将既有案例的目录模式对应到 11 个匿名采集目录 |

共 6.73 MiB，覆盖 22 个案例窗口。重叠窗口复用同一段采集。为计算 60 秒相对风险和前序差分，每窗向前最多取 100 秒，末尾多保留 1 秒供结算。跨窗播放事件仅补充必要的结束通知，不能作为预测输入。没有 kmsg 的时段保持缺失，例如 XT2 窗口 3–5。

按允许的数值字段重建日志。设备目录、接入点、应用与播放流使用局部代号，保留设备墙钟和测量值。`tick` 只表示该半秒原本有日志，不是新测量。原始日志全文、抓包、驱动转储、个人标注草稿、虚拟环境、第三方工具包均未随仓上传。切片中的文件序号和行号与原始报告的行号不同。

切片适合演示、推理和标注。训练、完整复测、原始全时段统计和重新生成专项研究仍需原始日志。默认训练样本加载会阻止误用演示缓存。

## 核对结果和复验方法

完整输入与演示包逐窗对照 22/22 一致，包含普通和融合输入、半秒两相、即时低速提示、播放器候选区间、内核匹配，以及模拟手机用到的筛选流。按窗口计 8,545 个观测秒，包含重叠时段。全包 73,294 行通过字段格式白名单检查。

拥有完整日志的机器可从仓库根目录复验。新生成目录必须不存在，避免覆盖已有文件。新切片应在完成对照、字段检查和人工复核后再考虑分享。

```powershell
& $py -m wifi_qoe.check_demo
& $py -m wifi_qoe.pack_demo --out wifi_qoe\work\demo_candidate
& $py -m wifi_qoe.check_demo --demo wifi_qoe\work\demo_candidate
```

结构对照详见 [模型对照脚本](compare_models.py) 和 [同轮计时数据](results/model_comparison.json)。原工业 SWaT 示例只比结构，速度采用原分类分支的 SelfRegulationSCP1 配置，双方统一 15 秒 × 15 列输入和 2 个输出。参考配置未训练，只用于比较计算开销。报告里的 1.094 毫秒来自这次交替测试。此前 [部署报告](DEPLOYMENT.md) 的 0.707 毫秒是另一次独立测量，不混用这两次结果计算降幅。使用 `& $py -m wifi_qoe.compare_models --vectors` 可用 5 个随仓验证样例重复计时，窗口集合和硬件不同，耗时会变化。
