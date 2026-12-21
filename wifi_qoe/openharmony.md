# OpenHarmony WiFi 取数与接入核对

本次按本机 `communication_wifi` 的 `CNN` 分支、提交 `a635cd881` 核对。下文以该仓库的 `wifi/services/wifi_standard/wifi_framework/wifi_manage/` 为相对路径起点，行号对应当时磁盘源码。训练和回放只使用本地采集记录，未修改系统服务。

## 只看 wlan0 的依据与边界

`wlan0` 是主 WiFi 接口。仓库根目录下的 `wifi/frameworks/native/interfaces/define.h:134–135` 定义实例号 0 和 1。连接配置编号 `networkId` 可随保存的网络变化，不能用固定编号、流量大小或频段认定主接口。下列线索按事件发生时间使用。

- `wifi_sta/sta_monitor.cpp:104–138` 的 `OnConnectChangedCallBack` 同时带实例号和 BSSID（接入点地址）。`wifi_native/common/wifi_native_define.h:63–64` 中状态 1 表示连上，2 表示断开。`wifi_sta/sta_state_machine.cpp:3968–3983` 的 `AfterApLinkedprocess` 也给出对应关系。脱敏后地址可能碰撞。
- 11 月 19 日淘宝记录中，副接口两次连接分别为 20:01:26.118 至 20:02:36.958、20:02:58.824 至 20:10:17.877。回调与轮询关联后，886 条信号轮询中 170 条属于副接口，剩 716 条。同一接入点地址在 20:00:23.193 也用于主接口，永久排除这个地址会误删。双连接期间未观察到 `AIWifiInfo`，多次出现 `IsDeviceSupportAIWifi IsWifi2Active`。
- `SignalPoll` 行本身通常不带接口名。日志从连接中途开始时，程序也用同秒 `AIWifiInfo` 中收发字节、收发包四个计数与信号轮询完全一致来关联，并可延续已确认的同一连接。此证据属于推断。这批文件只在淘宝发现副接口连接回调，但无法从这份 WiFi 源码证明所有机型的 `AIWifiInfo` 都只来自 wlan0。严格商用隔离应在采集点按实例号和实际接口名过滤，保留接口名随样本传递。
- 扫描、连接状态变化和断开分别读取明确带 `wlan0` 的 `Event SCAN_STARTED`、`State:`、`CTRL-EVENT-DISCONNECTED`。副接口也会触发无接口名的 `DealWpaStateChange`，故不以该行定性。系统回调可参考 `wifi_native/client/hdi_client/wifi_hdi_wpa_callback.cpp:166–189` 的 `ifName`。

## 特征来源

| 来源 | 对应代码与观察 | 解释和限制 |
|---|---|---|
| 信号轮询 `SignalPoll` | `wifi_sta/sta_state_machine.cpp:5369–5424,6965–6982` 取驱动数据并打印。字段见仓库根目录 `wifi/interfaces/inner_api/wifi_msg.h:1248–1273`。 | 按字段名读信号强度、信噪比、信道负载、上行时延与收发速率。源码新增的可用带宽字段在样本中可能缺失。多链路分支 `MloSignalPollResult` 不再叠加。 |
| 周期与量纲 | `wifi_sta/sta_state_machine.h:79–80`、同名 `.cpp:87–105,141,5397–5404,5506–5532`。 | 普通轮询间隔 3 秒，满足前台任务条件时为 1 秒，实际按日志时间差计算。`chload` 满量程 1000。日志 `txLinkSpeed/rxLinkSpeed` 的原值除以 10 才是 Mbps，例如 60 对应 6 Mbps。模型保留日志口径。`ulDelay` 的单位在这层未明确，按原值处理。 |
| 字节、包和发送失败 | `wifi_native/wifi_hal_interface/wifi_sta_hal_interface.cpp:643–679` 读取驱动计数，字节数转换为无符号整数。 | 同一连接上相邻采样求差再除以间隔。计数回退、换连接或时间异常时不计算本次速率。发送失败和发送重试分开。下载变少也可能是业务处于空闲。 |
| 物理层发送重试 `ppduPer` | `wifi_sta_ext/wifi_data_report/select_network_data_report.cpp:246–299` 从扩展区读发送和重试计数，扩展长度不足就返回。本检出版本没有 `WifiAiCsmaArbitration` 的实现。 | 只用与主接口计数相符且 `txPpduRetryCnt>0` 的实测比例，保留缺失标志。重试高或下行协商速率低都不足以单独证明卡顿。 |
| 往返时间 `rtt` | `NetMgrEnhanced` 的 `AdaBoostPredict# Ada`、`Ada_app` 为本批设备实测，未在该仓库找到生产端。 | 只保留 WiFi 中与近期主接口信号强度、信道负载、上行时延吻合的正值。已有模型输出 `NisPsSlow`、`NProba` 及慢网原因不作输入。设备日志不能保证覆盖全部应用，也无法区分远端等待和本地阻塞。 |
| 内核日志 kmsg | 对照组使用 `[MPXX]` 的 `wal_cfg80211_get_station` 与扫描、漫游事件。 | 同秒按信号强度、信道负载、信噪比唯一匹配主接口，再关联该虚拟接入点编号。编号不固定。扫描总耗时只在完成行到达时使用，包含可能在工作信道上的时间，无法直接换算成离开工作信道的时间。 |
| 备选 `WifiNetStats` | `wifi_sta/sta_state_machine.cpp:6820–6837` 与 `wifi_common/wifi_network_stats/wifi_net_stats_manager.cpp:30–58,78–127,149–165,179–202`。 | 非轻量系统的 wlan0 连接后启动，首轮建基线，此后约每 5 秒输出接收字节、发送字节、收包、发包增量。无流量可能不打印。当前模型优先使用更高频的轮询，不把该增量摊回过去。 |

## 实际覆盖

按 `cases.csv` 的会话名合并同一台设备的多个标注窗口。统计范围是整组原始轮转文件，包括标注窗口外的时段。首尾仅表示观测边界，期间可有缺口。轮询列为过滤前主格式行数，其他数值列均为按当前默认解析器得到的秒数。可用秒允许短暂沿用上次信号，重试、往返时间和内核匹配按该秒新证据统计。这些数值用于检查取数，不能作为训练样本量或准确率。

| 采集组 | 首末轮询（月日、时分秒） | 轮询行 | 可用秒 | 有重试指标 | 有往返时间 | 内核匹配 |
|---|---|---:|---:|---:|---:|---:|
| dns | 12-11 22:06:02 至 12-12 09:56:24 | 757 | 841 | 603 | 520 | 677 |
| xt2 | 12-14 19:19:36 至 22:52:23 | 12448 | 12770 | 9569 | 11052 | 4751 |
| shu_game | 10-21 17:46:00 至 17:57:41 | 685 | 699 | 635 | 637 | 348 |
| taobao | 11-19 19:58:56 至 20:11:25 | 886 | 746 | 85 | 335 | 654 |
| sjtu | 11-17 17:50:54 至 17:59:22 | 484 | 510 | 482 | 448 | 480 |
| ecnu_roam | 12-01 15:49:15 至 16:05:43 | 990 | 989 | 928 | 766 | 879 |
| ecnu_roam_pm | 12-01 15:50:08 至 16:05:25 | 893 | 919 | 867 | 798 | 791 |
| ecnu_weak | 11-17 14:09:57 至 14:30:05 | 1068 | 1093 | 1027 | 911 | 930 |
| ecnu_live | 11-17 15:00:55 至 15:13:24 | 720 | 751 | 697 | 638 | 685 |
| fudan_patch | 11-18 17:35:13 至 18:00:25 | 976 | 1071 | 880 | 838 | 880 |
| fudan | 11-18 17:43:21 至 17:59:32 | 967 | 972 | 819 | 785 | 914 |
| 合计 | 333 份 hilog，284 份 hilog_kmsg | 20874 | 21361 | 16592 | 17728 | 11989 |

淘宝重试指标只有 85 秒可用。华东师范 `ecnu_roam_pm` 的 798 秒往返时间中仅 12 秒包含应用级数据。新设备缺少厂商扩展时要按实际可用字段重新训练并独立评估。

## 系统内接入建议

1. 优先在 `wifi_sta/sta_state_machine.cpp:5489–5511` 的 `JudgeEnableSignalPoll` 采集主实例快照，利用 `OnWifiHalSignalInfoChange` 异步交付。已有示例见 `wifi_pro/wifi_pro_interface.cpp:55–74`、`wifi_pro/wifi_pro_service.cpp:193–207`。回调只带信号结构，需在注册或分发处限定实例。在设备内用单调时钟对齐时序，墙钟只用于和日志核验。
2. 首先只记录旁路预测，验证输入一致性、缺失率、推理耗时、功耗和误报。现有 `wifi_sta_sa/wifi_device_service_impl.cpp:2854–2876` 的 `UpdateNetworkLagInfo` 要求原生进程并受编译选项限制。`wifi_pro/wifi_pro_service.cpp:171–191` 及 `wifi_pro/wifi_pro_state_machine.cpp:1631–1648` 显示慢网上报可能触发扫描。因此，扫描可能发生在卡顿之后，若将预测直接回写，策略自身可能改变后续输入。
3. 只有独立设备和正常业务长时样本验证通过后，再评估是否将输出接到选网策略。网络好差是体验估计，无法单凭这些特征归因。确认应用端、网络路径或手机侧问题仍需核对对端发包、分协议族抓包与驱动离信道时间。
