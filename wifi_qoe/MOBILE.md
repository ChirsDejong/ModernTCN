# 手机上的 WiFi 体验模型准备

本次导出和对照使用 `D:\ModernTCN` 下的默认 hilog 权重。**已在这台电脑上完成两种格式的数值核对。手机系统的推理接口、算子兼容性、延迟、功耗和内存仍需真机验证。** 通过 USB 把日志送到电脑实时显示时，仍由电脑执行模型，手机无需安装下表文件。

| 文件 | 大小 | 适用场景 |
|---|---:|---|
| [hilog.pt](results/hilog.pt) | 83,162 B | 原始 PyTorch 检查点，包含 17,330 个参数的权重、模型配置、特征次序、归一化参数和判定阈值。需配合本仓分类器代码加载 |
| [hilog.onnx](results/mobile/hilog.onnx) | 80,972 B | 可交换的计算图和权重，ONNX 算子集版本 13。可给兼容推理引擎或模型转换工具使用。[输入和校验信息](results/mobile/manifest.json) |
| [hilog.ms](results/mobile/hilog.ms) | 89,624 B | MindSpore Lite 2.6.0 的 MindIR Lite 模型。端侧可优先试此版本。[输入和校验信息](results/mobile/lite_manifest.json) |

## 端侧接入

[华为 MindSpore Lite 接入指南](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/mindspore-lite-guidelines/) 给出引擎用法。实际接口及版本需以目标固件为准。[本地实时监测](LIVE.md) 支持先用模拟设备复核业务流程。

1. 在 WiFi 系统服务里按主接口采集。复用 [stream.py](stream.py) 的时间对齐、同链路计数差分和特征处理逻辑。[取数位置](openharmony.md) 和 [计数口径](COUNTERS.md) 有逐项说明。避免仅凭网络配置编号选接口。试验机上的往返时延字段如果在商用机缺失，应重新测量其影响。
2. 按下表组织 `history`。输入为 32 位浮点数，形状 `[1, 15, 15]`，连续 225 个数共 900 字节。第 1 维表示单次推理，第 2 维是由早到晚的 15 个观测秒，最后一维是每秒 15 个特征。**行表示时间，列表示特征**，两者长度相同，接反时引擎可能不会报错。
3. 两种计算图均包含用训练均值和尺度归一化、裁剪到正负 4 以及输出风险分的 sigmoid 函数。调用端只需完成下表的原始特征处理。历史不足 15 秒时，在开头用清单 `input.means` 对应的每列均值补齐。ONNX 也允许空历史用 NaN（缺失浮点值）表示。**.ms 必须输入有限数值，不可传 NaN。**
4. 输出 `risk` 为 `float32[1,2]`。`risk[0][0] >= 0.60` 报当前体验差，`risk[0][1] >= 0.52` 提示第 3 秒可能差。例如输入最后一秒从 20:02:01 开始，约 20:02:02 出分，第二项针对 20:02:04 这秒。风险分未校准成真实概率。
5. 端侧另保留主接口断开及未知判断。已明确断开时直接报差且不预测未来。没有可靠轮询或超过 4 秒未更新则输出未知。缺失整秒或无法构造有效观测时重置历史。先旁路记录对照，暂不据此触发扫描或切网。

下表的 `L(x)` 表示自然对数 `log(1+x)`。流量、包速和发送失败速度由两次主接口轮询计数差除以真实间隔得到，间隔只接受 0.2–4 秒。变更接入点、网络配置、频率、链路类型或任一累计计数回退时，视为本次差分无效。

| 列号，从 0 开始 | 字段 | 填入数值 |
|---|---|---|
| 0 | ul_delay | L(非负上行时延原值) |
| 1、2 | rx、tx | L(接收字节/秒)、L(发送字节/秒) |
| 3、4 | rx_pps、tx_pps | L(接收包/秒)、L(发送包/秒) |
| 5、6 | tx_fail、has_delta | L(发送失败/秒)、差分有效标志。差分无效时 1–6 列全为 0 |
| 7 | rx_drop | 过去最多 12 次有效下行速率的峰值经 L 变换后减本次 L(下行速率)，最小取 0。缺少有效差分时填 0 |
| 8、9、10 | rtt、app_rtt、has_rtt | L(网络往返时延)、L(应用往返时延)、至少一项可用标志。缺失项填 0 |
| 11、12、13 | scan、wpa、disconnect | 主接口开始扫描、连接状态变化、断开事件各用 0 或 1 |
| 14 | poll_age | 距最近可靠轮询的整秒数，取值 0–4 |

**先验证数值再测真机。** [五个测试向量](results/mobile/vectors.json) 包括历史不满和四种当前、未来判断组合。向量中的 `null` 用该列均值填充，`risk` 为 PyTorch 数据，`bad` 为两项阈值判断。接入手机引擎后先输入这些向量，比较输出和标签，再把手机实时计算的每秒 15 列与桌面结果并排核对。若字段或阈值更新，重新导出并核对源检查点的 SHA-256 文件指纹。向量与推理图没有应用名、网络地址或日志原文。

## 本机核验

用 11 组真实日志缓存组装出 21,336 个可以打分的窗口，其中 268 个历史不满 15 秒。仅比较模型实际参与的窗口，跳过明确断开与无效观测。以原 [Predictor.score](predict.py) 的两个风险分为参照，逐个窗口计算。

| 桌面 CPU 后端 | 当前最大绝对误差 | 第 3 秒最大绝对误差 | 任一判断有差异的窗口 |
|---|---:|---:|---:|
| Windows ONNX Runtime 1.20.1 | 7.75 × 10⁻⁷ | 1.02 × 10⁻⁶ | 0 / 21,336 |
| WSL Ubuntu x86_64 MindSpore Lite 2.6.0 | 2.45 × 10⁻⁶ | 2.15 × 10⁻⁶ | 0 / 21,336 |

误差向上取整展示。ONNX Runtime 单线程 CPU 的纯模型调用中位数 0.091 毫秒，95 分位 0.136 毫秒，去掉前 50 次调用。这里不含日志传输、特征提取和界面开销，不能直接换算成手机耗时。0 个判断差异表示格式转换保持原模型输出，体验预测本身的准确率请看 [回测](REPORT.md)。

**转换中发现两个兼容问题。** 本机 2.6.0 转换器不接受默认 ONNX 内的 IsNaN 和 IsInf。因此专门生成有限输入的临时图，并把一个单独的推理态批归一化层改写为等价的逐通道乘加。默认图优化在测试向量上仍产生明显误差，最终使用 `--optimize=none` 再逐条复验。若换版本、开启加速或进行量化，需要重新核验，不能仅根据转换返回成功就判断可用。

## 复现

转换工具和验证依赖全部放在 `wifi_qoe/work`，不改已有虚拟环境。以下命令使用当前 Windows、Python 3.10.18、NumPy 1.26.4 和 PyTorch 2.5.1 环境。若未准备日志缓存，先执行 `& $py -m wifi_qoe.prepare`。

```powershell
Set-Location D:\ModernTCN
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path 'wifi_qoe/work/onnx_tools').Path
& $py -m wifi_qoe.export_mobile --lite
```

去掉 `--lite` 只更新 ONNX 和测试向量。重新生成后要核对两个清单中的 `source_sha256` 是否仍相同。若需在新电脑还原本机的工具目录，先从仓库根目录执行以下步骤。仅导出 ONNX 时第一条命令就够。转换 .ms 另需现有 WSL Ubuntu、gcc，以及官方 [MindSpore Lite 2.6.0 下载页](https://www.mindspore.cn/lite/docs/zh-CN/r2.6.0/use/downloads.html) 中 Linux x86_64 **端侧**工具包。桌面 C 验证程序见 [lite_verify.c](results/mobile/lite_verify.c)，接口用法参考 [官方 C 推理示例](https://www.mindspore.cn/lite/docs/zh-CN/master/infer/quick_start_c.html)。

```powershell
uv pip install --python .venv/Scripts/python.exe --target wifi_qoe/work/onnx_tools --only-binary :all: --no-deps onnx==1.17.0 onnxruntime==1.20.1 protobuf==5.29.5 flatbuffers==25.2.10 coloredlogs==15.0.1 humanfriendly==10.0
New-Item -ItemType Directory -Path wifi_qoe/work/lite -Force | Out-Null
Push-Location wifi_qoe/work/lite
try {
    curl.exe -fLsS 'https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.6.0/MindSpore/lite/release/linux/x86_64/mindspore-lite-2.6.0-linux-x64.tar.gz' --output lite260.tar.gz
    if ((Get-FileHash -Algorithm SHA256 lite260.tar.gz).Hash -ne 'dc70d965c440ecab9692fd2dd7362e967d79e92ccb0ff632ac021d25d2af9c9e') { throw 'SHA-256 不匹配' }
    wsl.exe -d Ubuntu --exec tar -xzf lite260.tar.gz
} finally {
    Pop-Location
}
```
