# 三种生成路径的受控实验

用同一个冻结源模型构造参考路径。它检验已知平移下的路径恢复与终点等价，和 `Condition&LabelDomainShift.py` 的六组条件与标签偏移分开统计。无需训练目标模型，也不通过 MMD 拟合平移量。

## 怎么跑

在 MyCode 下执行。每个源模型目录应包含 `experiment.json`、`data_info.json`、`gene_folds.json` 及 `checkpoints/fold_01.pt` 至 `fold_05.pt`。可直接使用 Experiment B 的源模型目录。以 dataset8 的运行目录为例，按实际存放位置替换 `VIEWS`。

```bash
VIEWS=../.runs/validation_20261228/dataset8/views/experiment_b
for MODEL in stdiff source_flow; do
  python trajectory_scenarios.py \
    --source-run-dir "$VIEWS/$MODEL/source" \
    --output-dir "results/trajectory_scenarios/dataset8/$MODEL" \
    --delta 0.2 --device cuda:0
done
```

- 默认三个场景、五折、全部留出点。沿用 Experiment B 的划分种子和 60/20/20 划分，评价最后 20%。数据移动后可用 `--sc-path` 和 `--spatial-path` 指定原文件。
- 每个条件用 16 条拟合轨迹、16 条独立评价轨迹、8 个时间区间或中点。stDiff 从权重读取反向步数，missing-only Flow 默认使用 150 步 RK4。默认检查源模型验证门槛及采样预算。旧权重缺少验证记录时，`--allow-failed-performance` 仅供诊断。
- 单独运行可指定 `--cases A` 或 `--cases B C`。小规模检查可选 `--folds 1 --max-spots 8`。改变场景、强度、采样参数或代码时使用新输出目录。
- 同一目录用原命令续跑，按 spot 恢复未完成的折，校验并跳过已完成折。可先 `--folds 1 2` 再 `--folds 3 4 5`。同一目录同时只运行一个进程。

## 控制了什么

设 $X_t$ 是未平移条件 $c$ 下的缺失坐标路径。用同一个模型、同一测试点和相同噪声构造参考 $Y_t=X_t+s(t)$。时间从噪声端 0 指向生成终点 1。平移量以模型坐标为单位，默认 $\delta=0.2$。

| 场景 | $s(t)$ | 目标条件 | 要检查的量 |
|---|---|---|---|
| A 静态搬运 | $\delta$ | $c+\delta$ | 静态插件能否恢复整条路径，包括起点 |
| B 持续累积 | $t\delta$ | $c+\delta$ | 与 A 终点相同、起点不同，路径风险是否有区别 |
| C 往返抵消 | $\delta\sin(2\pi t)$ | $c$ | 首尾不变，中间移动能否被检测到 |

A、B 的基线直接输入目标条件。校准时实际调用 Translation 插件，先逆移条件，再把整条生成路径平移回来。两组共用这两次采样，只改变参考路径。C 的已测条件和终点均无偏移，静态插件取恒等映射，基线与校准共用原始采样。三组一起运行每个点只需三次批量生成。Flow 参考速度同时加 $s'(t)$，stDiff 从平移后的快照重建规范速度。

## 怎么读

先看 `five_fold.csv`，再查 `by_fold.csv`、`five_fold_time.csv` 和 `by_fold_time.csv`。每折目录保留逐点时间记录、逐基因分数、采样设置与校验值。

- `L_path_base`、`L_path_calibrated` 沿用式（P.7）的估计方法。`G_dyn` 为前者减后者，正值表示改善。`G_dyn_contribution` 已乘时间权重，按时间求和得到全程收益。
- `reference_mse_*` 比较模型坐标下的预测终点与同噪声参考终点。`preclip_mse_*` 比较预测与平移后的实际留出表达。前者接近零仍可能有补全误差。
- SPCC、SSIM、标准化 RMSE、JS 和 MSE 沿用原评分尺度。每折取校准前后共同有效基因的平均变化，再等权平均五折。任一折无有效基因则该指标留空。五折表中的 paired_genes 是每折平均数。
- `imposed_velocity_energy_per_gene` 是人工位移本身的 $\frac12\int_0^1 |s'(t)|^2dt$，三组依次为 $0,\delta^2/2,\pi^2\delta^2$。它和在共同位置比较的规范速度场损失是不同的量。

A 要联合看校准后路径损失、状态分布距离与参考终点误差是否接近零，允许浮点往返误差。B 与 A 的下游指标按设计相同，比较两者校准后的路径损失。C 的 $G_{\mathrm{dyn}}=0$ 是恒等校准的直接结果，应观察其绝对路径损失和时间分布。三个场景检验测量方法的行为，不能单独证明真实平台的动力学或无监督平移估计有效。
