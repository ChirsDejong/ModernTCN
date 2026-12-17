# ModernTCN (ICLR 2024 Spotlight)

## OpenHarmony WiFi 体验预测

**[技术穿刺汇报](wifi_qoe/results/briefing.html) · [换机演示与日志清单](wifi_qoe/DEMO.md)**

克隆仓库后，汇报和离线回放用浏览器就能展示，无需 Python 或手机。运行模型需先按 [一键启动说明](wifi_qoe/LAUNCH.md) 准备环境。

| 入口 | 用途 |
|---|---|
| [WiFi-QoE-Report.cmd](WiFi-QoE-Report.cmd) | 全屏演示 8 页技术汇报，内含可交互的真实案例 |
| [WiFi-QoE-Replay.cmd](WiFi-QoE-Replay.cmd) | 离线回放 22 个日志窗口，浏览器直接打开，免装 Python |
| [WiFi-QoE.cmd](WiFi-QoE.cmd) | 用历史 hilog 模拟手机，无 Python 环境时转到离线回放 |
| [WiFi-QoE-Label.cmd](WiFi-QoE-Label.cmd) | 看预标候选，填开始和结束时间添加卡顿，导出 CSV |
| [WiFi-QoE-USB.cmd](WiFi-QoE-USB.cmd) | 读取已授权的真机日志，显示预测与观测。没有实时卡顿真值 |

[卡顿标注](wifi_qoe/ANNOTATE.md) · [运行与训练](wifi_qoe/README.md) · [手机部署](wifi_qoe/MOBILE.md) · [回测报告](wifi_qoe/REPORT.md) · [每轮调整](wifi_qoe/STRATEGY.md)

仓库归档代码、模型、测试向量、去除设备标识的案例指标与回测结果。演示用的 hilog 与 kmsg 已截取并脱敏。完整日志、虚拟环境、设备工具和人工标注草稿仅保留在本机。公开的结果含场景、采集时间和按秒统计值。

## Original ModernTCN

This is an official implementation of paper: [ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis](https://openreview.net/forum?id=vpJMJerXHU#).

## Our Paper
Donghao Luo and Xue Wang. ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis. In International Conference on Learning Representations, 2024.
[[Our paper in OpenReview]](https://openreview.net/forum?id=vpJMJerXHU#).

We study the open question of how to better use convolution in time series analysis and we take a seldom-explored way in time series community to successfully bring convolution back to time series analysis.

As a pure convolution structure, our ModernTCN achieves the consistent state-of-the-art performance on five mainstream time series analysis tasks (long-term and short-term forecasting, imputation, classification and anomaly detection) while maintaining the efficiency advantage of convolution-based models, therefore providing a better balance of efficiency and performance.

## ModernTCN Block

**ModernTCN block design:** 
ModernTCN block can achieve larger ERF and better capture the cross-variable dependency, therefore being more suitable for time series analysis.

|![image](fig/fig_block.png) | ![image](fig/fig_erf.png)
|:--:|:--:|
| *Figure 1. ModernTCN block design.* | *Figure 2. Visualization of ERF.* |

## Main Results

**Main Results:** 
Our ModernTCN achieves the consistent state-of-the-art performance on five mainstream time series analysis tasks with better efficiency.
![Block Design](fig/fig_mainresult.png)
## Get Started

1. Install Python 3.7 and necessary dependencies.
```
pip install -r requirements.txt
```
2. Download data. You can obtain all datasets from [[Times-series-library](https://github.com/thuml/Time-Series-Library)].

3. Long-term forecasting tasks.
 
We provide the long-term forecasting experiment coding in `./ModernTCN-Long-term-forecasting` and experiment scripts can be found under the folder `./scripts`. To run the code on ETTh2, just run the following command:

```
cd ./ModernTCN-Long-term-forecasting

sh ./scripts/ETTh2.sh
```

4. Short-term forecasting tasks.

We provide the short-term forecasting experiment coding in `./ModernTCN-short-term` and experiment scripts can be found under the folder `./scripts`. Please run the following command:

```
cd ./ModernTCN-short-term

sh ./scripts/M4.sh
```

5. Imputation tasks.

We provide the imputation experiment coding in `./ModernTCN-imputation` and experiment scripts can be found under the folder `./scripts`. To run the code on ETTh2, just run the following command:

```
cd ./ModernTCN-imputation

sh ./scripts/ETTh2.sh
```

6. Classification tasks.

We provide the classification experiment coding in `./ModernTCN-classification` and experiment scripts can be found under the folder `./scripts`. Please run the following command:

```
cd ./ModernTCN-classification

sh ./scripts/classification.sh
```

7. Anomaly detection tasks.

We provide the anomaly detection experiment coding in `./ModernTCN-detection` and experiment scripts can be found under the folder `./scripts`. To run the code on SWaT, just run the following command:

```
cd ./ModernTCN-detection

sh ./scripts/SWaT.sh
```

## Contact
If you have any question or want to use the code, please contact [ldh21@mails.tsinghua.edu.cn](mailto:ldh21@mails.tsinghua.edu.cn).

## Citation

If you find this repo useful, please cite our paper. 
```
@inproceedings{
donghao2024moderntcn,
title={Modern{TCN}: A Modern Pure Convolution Structure for General Time Series Analysis},
author={Luo donghao and wang xue},
booktitle={The Twelfth International Conference on Learning Representations},
year={2024},
url={https://openreview.net/forum?id=vpJMJerXHU}
}
```

## Acknowledgement

We appreciate the following github repos a lot for their valuable code base or datasets:

https://github.com/ts-kim/RevIN

https://github.com/PatchTST/PatchTST

https://github.com/thuml/Time-Series-Library

https://github.com/facebookresearch/ConvNeXt

https://github.com/MegEngine/RepLKNet

