# FKL / Standard-OPSD 梯度相似度实验

六组正式配置面向每卡 80 GB 的 8 卡服务器：Qwen3-1.7B、4B、8B，各分别训练 FKL 和 Standard-OPSD。统一为 No thinking，冻结基础模型，LoRA rank 64 / alpha 128，学习率 5e-6，训练 100 个优化步，回复上限 4096 tokens，不执行训练前、训练中或训练后评估。SwanLab 项目为 `TCDO`。

每个全局 batch 为 **16 个问题 × 每题 4 个回复 = 64 条 rollout**。Actor 与 Learner 均部署在 GPU 0–7，按阶段共用这 8 张卡：

1. Actor 使用同一个 LoRA 版本，一次合并生成 **4 个 batch，共 256 条 rollout**。
2. 本轮 rollout 全部完成后，Actor 进入 sleep，交出 GPU 执行权。
3. Learner 依次消费这 4 个 batch，**每个 batch 独立反向、梯度诊断及一次优化器更新**。
4. 下一轮 Actor 加载最新 LoRA（版本 4、8、12……），再生成下一轮 4 个 batch。

`controller.max_inflight_batches: 4` 和 `overlap_actor_learner: false` 使用原生 `shared_batched` 调度。100 个优化步对应 25 轮 rollout；每轮后几个 batch 使用本轮开始时生成的回复，在当前 Learner 参数上优化。4 个 batch 不合并为一个优化步。

每个优化步只记录 `cos(∇FKL, ∇Standard-OPSD)`。两个梯度来自**同一批回复、同一时刻的 Student 参数、全部可训练 LoRA 参数**，在全局 batch 累积和跨卡归约后、优化器梯度范数裁剪前计算。另一个目标仅做梯度探测，不更新参数、优化器、调度器或 LoRA 版本。两种目标保留各自原生 Teacher 提示：FKL 使用 conversation self-shot、Top-k 512、不加 KL token clip；Standard-OPSD 使用单轮参考解提示、Top-k 512、clip 1e-6。

## 六份配置

| 模型 | FKL | Standard-OPSD |
|---|---|---|
| Qwen3-1.7B | [qwen3_1p7b_fkl_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_1p7b_fkl_100steps_8GPU.yaml) | [qwen3_1p7b_standard_opsd_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_1p7b_standard_opsd_100steps_8GPU.yaml) |
| Qwen3-4B | [qwen3_4b_fkl_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_4b_fkl_100steps_8GPU.yaml) | [qwen3_4b_standard_opsd_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_4b_standard_opsd_100steps_8GPU.yaml) |
| Qwen3-8B | [qwen3_8b_fkl_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_8b_fkl_100steps_8GPU.yaml) | [qwen3_8b_standard_opsd_100steps_8GPU.yaml](../configs/training/gradient_similarity/qwen3_8b_standard_opsd_100steps_8GPU.yaml) |

共同设置在 [fkl_standard_opsd_gradient_8GPU.yaml](../configs/common/fkl_standard_opsd_gradient_8GPU.yaml)，通过 `extends` 继承基础训练协议。六份入口各有独立 run name、Redis key prefix 和 NCCL master port。

## 启动

在仓库根目录执行。使用已部署的 `post_train` 环境、可用的 Redis，以及仓库外配置的 SwanLab 凭据。默认本地模型目录分别为 `/models/Qwen3-1.7B`、`/models/Qwen3-4B`、`/models/Qwen3-8B`；训练数据为 `data/openthoughts_math30k.json`。若服务器模型位置不同，修改相应 YAML 的 `run.policy.model_name_or_path`，或通过 `FRUGALOPL_MODEL_PATH` 指向已存在的本地模型目录。

每次只启动一组，等待该组完成后再启动下一组；六组都占用同一组 8 张卡。

```bash
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_1p7b_fkl_100steps_8GPU.yaml
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_1p7b_standard_opsd_100steps_8GPU.yaml
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_4b_fkl_100steps_8GPU.yaml
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_4b_standard_opsd_100steps_8GPU.yaml
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_8b_fkl_100steps_8GPU.yaml
bash scripts/start_train.sh configs/training/gradient_similarity/qwen3_8b_standard_opsd_100steps_8GPU.yaml
```

启动脚本默认通过 tmux 托管。以上命令是六组独立实验的清单，不要一次粘贴全部命令并行启动。

SwanLab 曲线为 `FKL/gradient_cos_fkl__standard_opsd` 或 `standard_OPSD/gradient_cos_fkl__standard_opsd`。逐步诊断同时写入 `outputs/<run.name>/gradient_comparison.jsonl`，保存每步余弦、两组梯度范数、目标设置及回复/参数布局摘要；检查点只保存 LoRA adapter 与训练恢复状态。

## 交付验证

2026-12-05：32 项本机 Ubuntu CPU 检查通过，覆盖六份正式配置、完整梯度的跨进程归约，以及诊断开关前后真实微型 Qwen3 LoRA 两步更新的一致性和基础参数冻结。

同一套训练源码与启动脚本已在双卡 RTX 4090 上使用 Qwen3-1.7B 验证。FKL 和 Standard-OPSD 各运行两轮、8 个优化步；验证时每 batch 缩小为 2×4、回复上限 128。两张 Actor 均一次合并生成 4 个 batch，Learner 每 batch 更新一次；两组均确认前四步的 rollout 来自 LoRA 版本 0、后四步来自版本 4。CUDA Graph、共卡交接、392 个 LoRA adapter 张量的发布和加载均通过，无评估；SwanLab API 已核对两组全部 16 个余弦点。

双卡验证记录：[Standard-OPSD](https://swanlab.cn/@qhe/TCDO/runs/zuyu7oht)、[FKL](https://swanlab.cn/@qhe/TCDO/runs/o6g2iv2u)。六组正式 100 步训练尚未启动，8 卡峰值显存与吞吐需在目标服务器确认。验证代码、配置和原始产物保留在双卡项目 `tests/`，未提交 GitHub。
