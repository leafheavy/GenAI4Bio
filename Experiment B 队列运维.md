# Experiment B 队列运维

两台服务器使用同一路径。请在要查看或控制的服务器上运行下列命令。

```bash
cd /home/yezhong/GenAI4Bio/MyCode
RUN="$PWD/results/experiment_b/paired_missing_only_20261226"
EXPERIMENT_PY=/home/yezhong/GenAI4Bio/GenAI4Bio/bin/python
SCHEDULE="$RUN/code/experiment_b_schedule.py"

cat "$RUN/schedule/plan.json"
tail -n 20 "$RUN/logs/schedule_gpu0.log" "$RUN/logs/schedule_gpu1.log"
```

逐阶段折状态在 `schedule/{probe,training,formal,gate_diagnostics}/`。每个目标模型的训练状态文件在 `runs/*/target_folds/fold*/model*.json`，其中的 `log` 指向该 seed 的训练日志。正式评估的 `state/formal/*/fold*/evaluate/latest.json` 记录计算进程和日志位置。全量评估开始后，可在对应 `resume/foldN/` 查看已提交的 spot 缓存。

24G 运行 D2、D3、D6、D7、D8 的两种模型和 D11、D15 的 stDiff。48G 运行 D11、D15 的 Flow。每台机器的队列补齐本机目标训练后自动进入正式评估。正式评估使用三套目标种子和全部留出测试 spots，批大小由单 spot 显存探针确定并在同一数据集和模型的五折固定。D15 Flow 专用诊断输出在 `diagnostics/gate_diagnostics/`。正式状态和汇总保留原质量门槛。

暂停当前任务完成后的队列续接，或恢复指定 GPU 的队列。

```bash
"$EXPERIMENT_PY" -Bu "$SCHEDULE" pause --gpu 0
"$EXPERIMENT_PY" -Bu "$SCHEDULE" resume --gpu 0
```

需要立即暂停时，在 `pause` 后加 `--interrupt`。该命令向本次队列在指定 GPU 的进程组发送停止信号。正式评估恢复到上一个已提交的 spot，Flow 训练从最近的训练 checkpoint 续跑，尚未完成的 stDiff seed 从头开始。另一张卡使用 `--gpu 1`。
