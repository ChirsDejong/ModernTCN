# 三款 Wi-Fi 卡顿模型

[回测汇总](results/FIELD_TRIAL.md) · [逐场对照](results/field_trial.csv) · [端侧模型和判定脚本](results/WiFi-field-v2.zip) · [15 项指标与 ONNX 用法](results/current/README.md)

三款模型共用截至当前秒的 15 秒 × 15 项主 Wi-Fi 指标。看板运行时只依赖 NumPy 与 PyTorch，树模型直接读取数值权重。端侧包每个模型只有当前秒输出，还需执行包内预处理和判定规则。预警分数、人工标注、未来日志均不参与当前判断。

| 实现 | 看板权重 | 当前门限 | 计算方式 |
|---|---|---:|---|
| [ModernTCN](modern_tcn/) | [hilog.pt](../wifi_qoe/results/hilog.pt) | 0.600 | 时序卷积直接处理连续输入 |
| [HistGBDT](hist_gbdt/) | [hist_gbdt.npz](results/hist_gbdt.npz) | 约 0.461 | 提取 210 个统计量，用直方图梯度提升树分类 |
| [CatBoost](catboost/) | [catboost.npz](results/catboost.npz) | 约 0.557 | 使用相同统计量，用对称提升树分类 |

ModernTCN 冷启动前两秒只显示分数，之后按模型的固定门限逐秒判断，低收包不会延续报警。只有两棵树默认启用[断流辅助](../wifi_qoe/outage.py)。两棵树在当秒主 Wi-Fi 应用等级为 5、差分有效、有发包、下行低于 8 KiB/s 时可以补报。精确门限由权重中的基础门限与[判定代码](../wifi_qoe/field_trial.py)共同决定。[历史动态判定](../wifi_qoe/results/replay.html#case=ecnu_roam_pm_video&sec=26&group=1&source=strategy)仅供回放对照。

## 复测与训练

- 重建部署包时，在训练环境额外安装 `onnxruntime==1.22.1` 后执行 `python -m wifi_models.export_current`，检查随仓 ONNX 与看板留出样本是否一致。验证明细保存在 `wifi_qoe/work/onnx-verification.json`。
- 需要训练时在独立环境安装 `python -m pip install -r wifi_models/requirements.txt`。在仓库根目录执行下方命令。`--bundled` 使用脱敏切片，仅供探索，输出在 `wifi_models/runs/`，不替换看板权重。使用完整数据时，把 `--bundled` 换成 `--root 日志根目录`，按[训练清单](../wifi_qoe/LABELING.md)准备标注。

```bash
python -m wifi_models --bundled --current-only --methods modern_tcn hist_gbdt catboost
```

论文原始实现和独立依赖见 [ModernTCN](modern_tcn/README.md) 和 [requirements.txt](modern_tcn/requirements.txt)。
