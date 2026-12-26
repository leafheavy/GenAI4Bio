# Experiment B · 固定概率路径的配对动力学风险

实验对应 [实用性修正 §4](../261117-理论框架-实用性修正.md) 式（P.5）—（P.7）。沿用已经训练的 gene-attention stDiff 和 row-separable CFM 源权重。每个目标训练 seed 单独训练一套 ST 监督参考，完整表达用于 60% 训练 spots，20% 验证 spots 用于验证，最后 20% 测试 spots 用于路径、补全评分。每个 gene fold 的缺失基因集合与源权重完全一致。已有相同协议的 target 权重和观测校准文件也可直接复用。

当前正式的 `all_spots` 目标训练与观测校准文件需要重新准备为 `random_60_20_20` 协议。以下命令将目标权重、校准和评估写入独立的 Experiment B 目录，可继续按照原主线使用已有源权重及正式结果。

## 1. 初始化

在服务器或本地 Bash 终端中激活原项目 Python 环境，进入 `MyCode`。选择模型家族和真实的已训练源运行目录。以下以 Flow 为例，stDiff 的目录从 [最小主线使用手册](最小主线使用手册.md) 第 7.1 节选择。

```bash
METHOD=source_flow
SOURCE_RUN=./results/source_flow/dataset2_seed0_missing-only
# METHOD=stdiff
# SOURCE_RUN=./results/stdiff/dataset16_gene_b128_seed0
DEVICE=cuda:0
MODEL_SEEDS=(1212 1213 1214)
FOLDS=(1 2 3 4 5)
ONE_FOLD=()

# 直接读取冻结源模型的数据集、gene fold seed 和原始 H5AD 路径。
mapfile -t INFO < <(python - "$SOURCE_RUN" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
d = json.loads((r / 'data_info.json').read_text(encoding='utf-8'))
e = json.loads((r / 'experiment.json').read_text(encoding='utf-8'))
print(d['dataset'], e['settings']['split_seed'], d['sc_h5ad'], d['spatial_h5ad'], sep='\n')
PY
)
DATASET=${INFO[0]}
SPLIT_SEED=${INFO[1]}
DATA_ARGS=(--sc-path "${INFO[2]}" --spatial-path "${INFO[3]}")
# 数据迁移后，可修改 DATA_ARGS 指向内容相同的新位置，入口会验证文件 SHA-256。

ROOT="./results/experiment_b/${DATASET}_${METHOD}_seed${SPLIT_SEED}"
TARGET_RUNS=()
TARGET_ARGS=()
for model_seed in "${MODEL_SEEDS[@]}"; do
  run="$ROOT/target_model${model_seed}"
  TARGET_RUNS+=("$run")
  TARGET_ARGS+=(--target-run-dir "$run")
done

EVAL_ARGS=(--num-times 8 --fit-samples 128 --evaluation-samples 128
  --rff-features 32 --ridge 1e-4 --ode-steps 20 --batch-size 16 --max-spots 0 --seed 1202)
TRAIN_EXTRA=()
DIAGNOSTIC=()
```

单折短测在初始化时改用 `FOLDS=(1)`、`ONE_FOLD=(--fold 1)`，并给 `ROOT` 一个新的路径，再生成 `TARGET_RUNS` 和 `TARGET_ARGS`。可取 `EVAL_ARGS=(--num-times 2 --fit-samples 4 --evaluation-samples 4 --rff-features 2 --ode-steps 4 --batch-size 4 --max-spots 4 --seed 1202)`。短测可追加 `TRAIN_EXTRA=(--epochs 1)`；Flow 如需在低质量诊断权重上测试，令 `TRAIN_EXTRA=(--epochs 1 --allow-failed-performance)` 和 `DIAGNOSTIC=(--allow-failed-performance)`。正式实验保持预先固定的完整评估设置。

## 2. 准备缺失的监督目标权重

### stDiff

`training.py` 复用原有 stDiff 目标函数和 denoiser，读取源运行的 gene folds、模型配置、扩散步数与训练设置，沿用最后一轮权重保存规则。默认源训练参数和模型配置来自 `SOURCE_RUN`。训练 seed 使用下方循环给出的各个 `model_seed`，ST 划分使用固定的 `SPLIT_SEED`。

```bash
for i in "${!MODEL_SEEDS[@]}"; do
  python training.py --method stdiff --training-domain target \
    --source-run-dir "$SOURCE_RUN" "${DATA_ARGS[@]}" --device "$DEVICE" \
    --model-seed "${MODEL_SEEDS[i]}" --output-dir "${TARGET_RUNS[i]}" \
    "${ONE_FOLD[@]}" "${TRAIN_EXTRA[@]}" --no-plots || break
done
```

### Conditional Flow Matching

沿用 `source_flow_training.py` 的监督 target 入口和验证 CFM 损失选模规则。以下从 source 元数据读取主要模型及训练参数。若显存或训练预算要求调整，所有目标 seed 必须使用相同的设置。`--validation-max-samples` 取 ST 总 spot 数，确保验证池不会被截短。

```bash
mapfile -t FLOW_ARGS < <(python - "$SOURCE_RUN" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
m = json.loads((r / 'experiment.json').read_text(encoding='utf-8'))
d = json.loads((r / 'data_info.json').read_text(encoding='utf-8'))
c, s = m['model'], m['settings']
args = {
    'flow-mode': c.get('flow_mode', 'full-gene'), 'hidden-size': c['hidden_size'],
    'depth': c['depth'], 'heads': c['num_heads'], 'mlp-ratio': c['mlp_ratio'],
    'time-embedding-scale': c['time_embedding_scale'], 'batch-size': s['batch_size'],
    'epochs': s['epochs'], 'learning-rate': s['learning_rate'],
    'n-splits': s['n_splits'], 'split-seed': s['split_seed'],
    'validation-batch-size': s['validation_batch_size'],
    'validation-num-noise-samples': s['validation_num_noise_samples'],
    'validation-ode-steps': s['validation_ode_steps'],
    'early-stopping-patience': s.get('early_stopping_patience', 0),
    'early-stopping-min-delta': s.get('early_stopping_min_delta', 0.0),
    'max-validation-relative-mse': s['max_validation_relative_mse'],
    'min-validation-spcc': s['min_validation_spcc'], 'amp': s.get('amp_mode', 'auto'),
    'validation-max-samples': d['spatial_shape_raw'][0],
}
for k, v in args.items():
    print('--' + k, v, sep='\n')
if s.get('compile_model'):
    print('--torch-compile')
if s.get('deterministic'):
    print('--deterministic')
PY
)
for i in "${!MODEL_SEEDS[@]}"; do
  python source_flow_training.py --training-domain target --dataset "$DATASET" \
    "${DATA_ARGS[@]}" "${FLOW_ARGS[@]}" --device "$DEVICE" --checkpoint-every 100 \
    --model-seed "${MODEL_SEEDS[i]}" --output-dir "${TARGET_RUNS[i]}" \
    "${ONE_FOLD[@]}" "${TRAIN_EXTRA[@]}" || break
done
```

已有兼容权重时，仅需把 `TARGET_RUNS` 和 `TARGET_ARGS` 指向对应的旧目录。Flow 预检默认验证 source/target 的验证性能门槛。stDiff 老版源权重仍由其 `experiment.json` 提供预处理及末轮训练记录。

## 3. 逐折预检、准备观测校准并评估

沿用 `prepare_observed_calibration.py`，通过首套目标模型指定共享的 ST 训练、验证和测试划分。拟合及选参只读取相应训练和验证 spots 的已测基因。以下运行选择平移，也支持现有逐点映射 `CALIBRATION_METHODS`（可用 `--help` 查询）。

```bash
CAL_METHOD=translation
(
  set -e
  for fold in "${FOLDS[@]}"; do
    python experiment_b.py evaluate --source-run-dir "$SOURCE_RUN" \
      "${TARGET_ARGS[@]}" "${DATA_ARGS[@]}" --fold "$fold" \
      "${EVAL_ARGS[@]}" "${DIAGNOSTIC[@]}" --check-only

    cal_dir="$ROOT/calibration/fold${fold}"
    python prepare_observed_calibration.py --source-run-dir "$SOURCE_RUN" \
      --target-run-dir "${TARGET_RUNS[0]}" "${DATA_ARGS[@]}" --fold "$fold" \
      --calibration-method "$CAL_METHOD" --seed 1212 --device "$DEVICE" --output-dir "$cal_dir"

    python experiment_b.py evaluate --source-run-dir "$SOURCE_RUN" \
      "${TARGET_ARGS[@]}" "${DATA_ARGS[@]}" --fold "$fold" --device "$DEVICE" \
      --calibration-dir "$cal_dir" --calibration-method "$CAL_METHOD" \
      "${EVAL_ARGS[@]}" "${DIAGNOSTIC[@]}" --output-dir "$ROOT/evaluation/fold${fold}"
  done
)
```

`--check-only` 在 CPU 上检查输入、模型配置、fold、所有目标 seed 的训练协议和不相交的 60/20/20 划分。正式评估还核对校准文件中完整的相同 ST 划分、观测基因与数据哈希。已准备兼容校准文件时可跳过拟合步骤。单次评估保存一个 fold，输出目录应为空。

## 4. 五折汇总

```bash
FOLD_DIR_ARGS=()
for fold in "${FOLDS[@]}"; do
  FOLD_DIR_ARGS+=(--fold-dir "$ROOT/evaluation/fold${fold}")
done
python experiment_b.py summarize "${FOLD_DIR_ARGS[@]}" --output-dir "$ROOT/summary"
```

五折汇总核对 1—5 折、全部目标 seed、数据哈希、测试条件、模型配置、抽样设置和校准方法。单折 smoke 直接查看其 `summary.json`。扩展训练 seed 的数量或调整时间网格、拟合样本数、岭参数时，使用一套新的评估目录。

## 5. 估计方法和输出

给定原始源路径状态更新 $x_{k+1}=F_k(x_k;c^S,\epsilon_k)$，逐步搬运的更新为 $A_{k+1}\circ F_k\circ A_k^{-1}$。固定条件及噪声后，中间的 $A_k^{-1}A_k$ 逐项消去，只需调用一次原始采样器并搬运所需快照。参照 [静态校准与时变动力学搬运的端点等价性 §4](../261214-静态校准与时变动力学搬运的端点等价性.md)，当前实现采用式（P.5）的静态搬运，平移 $Y_k^{S,\delta}=X_k^S(c-\delta)+\delta$ 同时改变比较坐标中的初始分布。

- **Flow** 复用 `flow_path_comparison.py` 的 ODE 轨迹、真实缺失坐标导数和 Galerkin 估计。每个条件在预定时间中点使用等权积分。报告记录原权重的 `flow_mode`，对 `full-gene` 也按式（P.5）只提取缺失边缘。
- **stDiff** 复用 `inference.sample_stdiff` 的全部随机反向步及内部去噪裁剪。`--num-times` 指快照区间数；时钟为已完成反向步数除以总步数。`snapshot_path.py` 使用区间两端的势函数期望差、平均 Gram 矩阵和固定中点近似概率路径速度，时间权重为区间长度。有限快照和有限函数基的近似精度需要结合时间网格及样本数考察。
- 每个测试 spot 的拟合 draws 与评价 draws 互相独立。未校准、校准源路径复用同一批随机数，并在各目标种子中复用。每个目标 seed 的基函数和经验 Wasserstein 中点均由未校准源和该目标构造，两臂在同一点比较。两种模型的生成时钟及弱式诊断尺度有差异，比较家族间绝对风险需要预定共同的时间尺度与估计器。
- 终点取同批评价 draws 的平均，转回 `[0,1]` 并裁剪。MSE 和其余指标沿用原 `metric.py`，RMSE 使用 z 标准化。源两臂逐指标在相同有限基因上计算均值和 Δ，再五折等权平均。Δ 定义为校准后减基线；SPCC、SSIM 上升为改善，MSE、RMSE、JS 下降为改善。

每折 `evaluation/foldN/` 包含以下文件。

| 文件 | 内容 |
|---|---|
| `path_by_spot_time.csv` | 各目标 seed、spot、时刻/区间的 $L_\mathrm{path}(e)$、$L_\mathrm{path}(\widehat\gamma)$、`G_dyn`、匹配状态距离和独立样本弱式残差。 |
| `path_by_seed.csv` | 时间和 spots 积分后每个目标 seed 的风险及配对差。`G_dyn` 为基线减校准，正值代表动力学平方速度损失下降。 |
| `gene_metrics.csv` | 每个留出基因的校准前后数值及各指标 Δ，空 Δ 表示该指标配对无定义。 |
| `target_gene_metrics.csv` | 各监督目标 seed 在同样测试 spots 和同批评价 draws 上的终点指标。 |
| `summary.json` | 配置、权重与数据哈希、测试索引、每个目标 seed 风险、种子均值和样本标准差、源两臂配对补全均值与有效基因数。 |

原式（P.7）的 `L_path_base` 和 `L_path_calibrated` 保留 $1/2$。`*_per_gene` 以本折缺失维数归一化。`summary/summary.json` 中的路径风险先对每个目标 seed 五折等权平均，再求种子均值及样本标准差（只有一个 seed 时标准差为 `null`）。缺少某一折有效配对基因的补全指标，其五折汇总值为 `null`，并记录定义折数。

## 6. 平移校准的配对端点诊断

当 `CAL_METHOD=translation` 时，可在第 3 节实际评估的命令中追加 `--translation-diagnostics`。每折多生成一个 `evaluation/foldN/translation_diagnostics.json`。四组端点复用已采样的两条源臂，在相同测试 spots、相同缺失基因和同批噪声上比较。令 $X(c)$ 为无校准的源模型终点，$\delta$ 为该折已选定的平移量。

| 诊断组 | 模型坐标中的终点 |
|---|---|
| `baseline` | $X(c)$ |
| `input_only` | $X(c-\delta)$，由完整平移臂减去 $\delta$ |
| `output_only` | $X(c)+\delta$ |
| `full_translation` | $X(c-\delta)+\delta$ |

`by_k` 中 `k=1` 取每个 spot 的第一条评价 draw，其零基索引为 `fit_samples`。另一项的 `k` 为 `evaluation_samples`，使用全部评价 draws 的均值。两项都在取终点后转回 `[0,1]` 并裁剪，保持当前实验的 ODE 步数、stDiff 反向链和测试划分。历史表格在单轨迹协议下使用 375 步 Flow，正式 Experiment B 使用 20 步。

每个诊断组的 `paired_completion` 沿用正文指标和有限基因配对规则。`calibrated_mean` 为该组均值，`delta` 为该组减同一 `k` 的基线，`paired_genes` 记录有效基因数。`preclip_outside_fraction` 是转回 `[0,1]` 前，相应终点在模型坐标中越出 `[-1,1]` 的 spot × 缺失基因元素比例。该比例使用 `1e-6` 的边界容差处理反平移时的浮点舍入，指标评分沿用原裁剪。`observed_test_input_outside_model_range_fraction` 以相同容差记录模型实际接收的已测条件在基线和输入反平移后的越界比例。

`observed_test_mmd_squared` 用 `source_observed_test.npy` 中留出的 SC 测试细胞，以及实际参与评估的 ST 测试 spots 的已测基因。在校准训练数据确定的固定 RBF 带宽下计算源观测平移前后相对 ST 观测的 MMD²，`delta` 为平移后减平移前。该分数用于测试报告。诊断文件只保存汇总值，常规路径和补全报告沿用原评估流程。

## 7. 长折评估的断点恢复

可在实际评估命令中追加 `--resume-spots "$ROOT/resume/fold${fold}"`。缓存目录与 `--output-dir` 分开，每折使用独立目录。进程中断后，用相同的参数和两个目录重新运行。程序核对输入、权重及校准文件的哈希、代码和软件版本、抽样设置、目标种子、测试 spot 顺序及诊断选项。

每完成一个 spot，程序原子保存对应的路径分数和终点评分所需的预测统计。恢复时按原顺序推进各 spot 的随机数，只为未完成的 spots 调用模型。完整报告发布后移除临时终点缓存，缓存目录保留 `manifest.json` 供核对。
