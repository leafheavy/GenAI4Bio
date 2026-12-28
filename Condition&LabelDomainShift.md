# Condition&LabelDomainShift 使用说明

从同一份 SC 数据构造两个不重叠的细胞子集。固定基因折，在模型坐标下将人工目标域的观测列平移 a，缺失列平移 b。真实 ST 不参与本实验。标签只用于监督参考模型和离线评价。

| 组别 | a | b | 检验内容 |
|---|---:|---:|---|
| A | 0 | 0 | 无偏移时的额外误差 |
| B | 0.2 | 0.2 | 共享平移 |
| C | 0.2 | 0.1 | 部分共享平移 |
| D | 0.2 | 0 | 仅条件偏移 |
| E | 0.2 | −0.2 | 反向偏移 |
| F | 0 | 0.2 | 仅标签偏移 |

## 1. 划分一次

在服务器的 MyCode 目录用 Bash 执行。文件名中的 `&` 需要引号。默认随机各取一半细胞，`--target-fraction` 可调整比例。划分单位是细胞，不能据此声称跨供体泛化。

```bash
ROOT=results/condition_label/dataset2
SCRIPT='Condition&LabelDomainShift.py'
python "$SCRIPT" split --sc-path /Dataset/yezhong/ai4bio/stDiff_dataset/sc/dataset2_seq_33.h5ad \
  --output-dir "$ROOT/split" --seed 0
DATA=(--sc-path "$ROOT/split/source.h5ad" --spatial-path "$ROOT/split/target.h5ad")
```

## 2. 复用原训练入口

训练时先不加平移。两个家族共享划分，源模型只在源子集训练。独立目标参考沿用 Experiment B 的 60/20/20 划分。各自的源和目标权重可供全部组别及强度复用。旧的全 SC 源权重可能已经见过伪目标测试细胞，本脚本要求训练数据哈希与划分一致。

```bash
python training.py --method stdiff --dataset dataset2 --steps 600 --epochs 300 "${DATA[@]}" --output-dir "$ROOT/stdiff_source"
python training.py --method stdiff --training-domain target --source-run-dir "$ROOT/stdiff_source" \
  "${DATA[@]}" --model-seed 1212 --output-dir "$ROOT/stdiff_target1212"

FLOW=(--dataset dataset2 --epochs 300 --validation-max-samples 100000 --validation-num-noise-samples 16 --validation-ode-steps 150 --flow-mode missing-only --hidden-size 256 --depth 6 --heads 16)
python source_flow_training.py "${FLOW[@]}" "${DATA[@]}" --output-dir "$ROOT/source_flow_source"
python source_flow_training.py "${FLOW[@]}" "${DATA[@]}" --training-domain target \
  --model-seed 1212 --output-dir "$ROOT/source_flow_target1212"
```

## 3. 评价

```bash
for MODEL in stdiff source_flow; do
  python "$SCRIPT" evaluate --split-dir "$ROOT/split" \
    --source-run-dir "$ROOT/${MODEL}_source" --target-run-dir "$ROOT/${MODEL}_target1212" \
    --sweep --output-dir "$ROOT/${MODEL}_sweep"
done
```

- 示例使用单个目标种子。多种子时分别训练，再重复传入 `--target-run-dir`。正式 Flow 保留验证门槛。
- 默认六组五折、α=1、全量留出点、16 条拟合和 16 条独立评价轨迹、8 个区间或时点。Flow 默认 150 步 RK4。可用 `--cases B C --fold 1 --alpha 0 0.5 1` 做子集检查。`--sweep` 使用 0、0.25、0.5、0.75、1、1.25。
- 同一折内 A/F、B/C/D/E 分组缓存生成样本。各强度共用基线和未加 b 的参考样本。每个 b 单独搬运参考并重新计算所有指标。缓存临时保存在输出目录，折结束后清理。另选目录加 `--no-reuse` 可验证结果。
- 中断后用相同命令重跑。完整折经校验后跳过，未完成折从已提交的 spot 接续。更换训练权重、划分或采样配置时用新目录。旧版结果不会加入新汇总。
- 每折仅按 a 拟合平移，A/F 共用一次，B/C/D/E 共用一次。拟合、验证和带宽估计均不使用 b。α 仅乘在选定的平移上。测试集分数用于诊断，不能用来选部署强度。
- 预设静态参考路径为未偏移目标模型在条件 c−a 下的路径整体加 b，初始分布也平移 b，速度向量保持不变。它回答在已知静态变换下能否恢复动力学。独立重新训练偏移域生成器可能得到另一条路径。
- `by_fold.csv` 记录观测 MMD²、路径风险、G_dyn、终点变化及裁剪前模型坐标 MSE。正式终点评分沿用原有缩放与裁剪。逐组目录中的 `translation_diagnostics.json` 记录越界率和四臂消融。
- `five_fold.csv` 仅在五折齐全时生成。终点指标先在每折前后共同有效基因上平均，再等权平均五折，缺失任意一折则留空。G_dyn 为基线减校准，终点 Δ 为校准减基线。

已有真实数据的 `experiment_b.py evaluate`、`inference.py --completion-metrics` 和 `flow_path_comparison.py --completion-metrics` 可直接追加 `--translation-alpha 0.5`。保留原校准文件，使用独立输出目录以区分各强度。
