# OPTS 八卡评测与训练清单

**编号 01、02、05 的评测均已完成。**

在仓库根目录逐组运行，01–10 使用 8 张 H800 做评测，11 使用 8 张卡训练。所有命令均在前台执行。将 `../models` 换成实际模型目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
unset FRUGALOPL_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
```

**01–10 共同采样设置**　每题采样 16 次，每个副本每批最多 64 条回复，统计 Avg@16 和 Pass@16。这 10 组评测使用 `temperature=0.6`、`top_p=0.95`、`top_k=-1`（关闭）和 `seed=42`。

**01–10 共同推理设置**　BF16，`gpu_memory_utilization=0.92`，`max_num_batched_tokens=4096`，`enforce_eager=false`，CUDA Graph 使用 `FULL_DECODE_ONLY`。

**01–06**　在 AMC23 和 LogicBench 上扫描 λ，从 −2 到 2，步长 0.2，共 21 个取值。每个 λ 评测 290 题、4,640 条回复。8 个 TP=1 副本，`max_response_length=16384`（16K），`max_model_len=18432`。03 和 04 任选一种解码方式。

**07–10**　在 OPTS-Test 全部 10 个数据集上对比四个思考档位，每档评测 1,578 题、25,248 条回复。4 个 TP=2 副本，每个副本最多并发 32 条，`max_response_length=81920`（80K），`max_model_len=90112`。

01. **已完成**　**[Qwen3-4B 2507 · 策略空间](../configs/eval/lambda_policy_space/qwen3_4b_2507.yaml)**　融合 `Qwen3-4B-Thinking-2507` 和 `Qwen3-4B-Instruct-2507` 的 logits，每卡并发 24 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/qwen3_4b_2507.yaml
    ```

02. **已完成**　**[Qwen3-4B 双模式 · 策略空间](../configs/eval/lambda_policy_space/qwen3_4b_modes.yaml)**　同一份 `Qwen3-4B` 权重分别开启和关闭思考，融合两种模式的 logits，每卡并发 24 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/qwen3_4b_modes.yaml
    ```

03. **[OLMo-3-7B · 策略空间](../configs/eval/lambda_policy_space/olmo3_7b.yaml)**　融合 `Olmo-3-7B-Think` 和 `Olmo-3-7B-Instruct` 的 logits，使用常规解码和异步调度，每卡并发 6 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b.yaml
    ```

04. **[OLMo-3-7B · 策略空间（可选）](../configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml)**　沿用 03 的模型，改用 n-gram 推测解码和同步调度。匹配长度为 2–5 个 token，每步最多提议 7 个 token，每卡并发 6 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml
    ```

05. **已完成**　**[Qwen3-4B 2507 · 参数空间](../configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml)**　融合 `Qwen3-4B-Thinking-2507` 和 `Qwen3-4B-Instruct-2507` 的权重，固定 Thinking 模板，每卡并发 24 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml
    ```

06. **[OLMo-3-7B · 参数空间](../configs/eval/lambda_parameter_space/olmo3_7b.yaml)**　融合 `Olmo-3-7B-Think` 和 `Olmo-3-7B-Instruct` 的权重，固定 Think 模板，每卡并发 14 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/olmo3_7b.yaml
    ```

07. **[Qwen3.8-27B · 关闭思考](../configs/eval/qwen38_27b_opts/off.yaml)**　`enable_thinking=false`，不传 `reasoning_effort`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_off.sh
    ```

08. **[Qwen3.8-27B · 低档思考](../configs/eval/qwen38_27b_opts/low.yaml)**　`enable_thinking=true`，`reasoning_effort=low`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_low.sh
    ```

09. **[Qwen3.8-27B · 中档思考](../configs/eval/qwen38_27b_opts/medium.yaml)**　`enable_thinking=true`，`reasoning_effort=medium`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_medium.sh
    ```

10. **[Qwen3.8-27B · 最高档思考](../configs/eval/qwen38_27b_opts/xhigh.yaml)**　`enable_thinking=true`，`reasoning_effort=xhigh`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_xhigh.sh
    ```

11. **[Qwen3.8-27B · OPTS 最高档思考训练，双批次流水线](../configs/training/26_qwen3_8_27b_xhigh_privileged_teacher_g5_aime24_tp2_async_8GPU.yaml)**

    学生和教师均使用 `xhigh`。学生只见题目，训练文本层的 LoRA（rank 64、alpha 128）。教师复用 Learner 上冻结的同一基座，额外读取 `solution`。OPTS 的 `G=5`，`τ=50`，实验组为 `Open_Weight`。

    | 角色 | 物理卡分组 | 每个全局批次的分工 |
    | --- | --- | --- |
    | Actor | (0, 1)、(2, 3)，每组 TP=2 | 两个 vLLM 副本各生成 16 题 × 8 条回复 |
    | Learner | (4, 5)、(6, 7)，TP=2、DP=2 | 每个副本处理 128 条回复，同步梯度后执行一次更新 |

    每轮 rollout 生成 **1 个全局批次**（32 题 × 8 条，共 256 条）。`max_inflight_batches=2` 允许 Learner 更新第一个批次时，Actor 继续生成第二个批次。第二批可使用更新前的策略。两组卡独立，调度器自动选择 `async`，仅供共卡调度使用的 `overlap_actor_learner` 保持 `false`。

    从第 0 步开始，使用 `data/OPTS_train.json` 训练 100 步，回复上限为 8,192 tokens。训练前及每 10 步从 `data/OPTS_test.json` 中仅取 `AIME24`，每题采样 16 次，回复上限为 32,768 tokens。保存 rollout，记录 Avg@16、Pass@16、平均回复长度和截断率。每 10 步保存一份评测 LoRA。

    准备好本地模型、两个数据文件和 SwanLab 环境文件。验证环境使用 PyTorch 2.10、Transformers 5.9.0、vLLM 0.19.1。若本机尚未在 16326 端口启动 Redis，在单独的终端运行以下命令。

    ```bash
    redis-server --bind 127.0.0.1 --port 16326 --save "" --appendonly no
    ```

    在八卡机器上启动正式训练。

    ```bash
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)"
    export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
    export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=7200
    unset FRUGALOPL_TEACHER_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
    bash scripts/start_train.sh --no-tmux configs/training/26_qwen3_8_27b_xhigh_privileged_teacher_g5_aime24_tp2_async_8GPU.yaml
    ```

    **短验证范围**　已在 8 张 RTX PRO 5000 72GB 上从第 0 步完成 3 次更新。每步 256 条回复，观察到生成和反向传播并行，第 3 批使用第 1 步的 LoRA。短验证把回复上限缩到 1,024 tokens，末尾只跑 1 道 AIME24 的 16 条回复，全部达到长度上限。该验证覆盖调度、LoRA 加载和评测保存流程，未测量 32K 下的准确率。
