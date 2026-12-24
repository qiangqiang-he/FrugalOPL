# OPTS 八卡评测与训练清单

**编号 01、02、04 的评测均已完成。**

在仓库根目录逐组运行，01–09 使用 8 张 H800 做评测，10、11 使用 8 张卡训练。所有命令均在前台执行。将 `../models` 换成实际模型目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
unset FRUGALOPL_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
```

**01–09 共同采样设置**　每题采样 16 次，每个副本每批最多 64 条回复，统计 Avg@16 和 Pass@16。统一使用 `temperature=0.6`、`top_p=0.95`、`top_k=-1`（关闭）和 `seed=42`。

**01–09 共同推理设置**　BF16，`gpu_memory_utilization=0.92`，`max_num_batched_tokens=4096`，`enforce_eager=false`，CUDA Graph 使用 `FULL_DECODE_ONLY`。

**01–05**　在 AMC23 和 LogicBench 上扫描 λ，从 −2 到 2，步长 0.2，共 21 个取值。每个 λ 评测 290 题、4,640 条回复。8 个 TP=1 副本，`max_response_length=16384`（16K），`max_model_len=18432`。

**06–09**　在 OPTS-Test 全部 10 个数据集上对比四个思考档位，每档评测 1,578 题、25,248 条回复。4 个 TP=2 副本，每个副本最多并发 32 条，`max_response_length=81920`（80K），`max_model_len=90112`。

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

03. **[OLMo-3-7B · 策略空间](../configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml)**　融合 `Olmo-3-7B-Think` 和 `Olmo-3-7B-Instruct` 的 logits，使用固定宽度 n-gram 推测解码和同步调度，每卡并发 6 条。匹配 2–5 个 token，每步最多提议 7 个 token。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml
    ```

04. **已完成**　**[Qwen3-4B 2507 · 参数空间](../configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml)**　融合 `Qwen3-4B-Thinking-2507` 和 `Qwen3-4B-Instruct-2507` 的权重，固定 Thinking 模板，每卡并发 24 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml
    ```

05. **[OLMo-3-7B · 参数空间](../configs/eval/lambda_parameter_space/olmo3_7b.yaml)**　融合 `Olmo-3-7B-Think` 和 `Olmo-3-7B-Instruct` 的权重，固定 Think 模板，每卡并发 14 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/olmo3_7b.yaml
    ```

06. **[Qwen3.8-27B · 关闭思考](../configs/eval/qwen38_27b_opts/off.yaml)**　`enable_thinking=false`，不传 `reasoning_effort`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_off.sh
    ```

07. **[Qwen3.8-27B · 低档思考](../configs/eval/qwen38_27b_opts/low.yaml)**　`enable_thinking=true`，`reasoning_effort=low`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_low.sh
    ```

08. **[Qwen3.8-27B · 中档思考](../configs/eval/qwen38_27b_opts/medium.yaml)**　`enable_thinking=true`，`reasoning_effort=medium`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_medium.sh
    ```

09. **[Qwen3.8-27B · 最高档思考](../configs/eval/qwen38_27b_opts/xhigh.yaml)**　`enable_thinking=true`，`reasoning_effort=xhigh`。

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_xhigh.sh
    ```

10. **[Qwen3.8-27B · OPTS 最高档思考训练，双批次流水线](../configs/training/26_qwen3_8_27b_xhigh_privileged_teacher_g5_aime24_tp2_async_8GPU.yaml)**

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

11. **[Qwen3.8-27B · OPTS 最高档思考训练，按每条回复构造教师提示（match_answer）](../configs/training/27_qwen3_8_27b_xhigh_match_answer_g5_aime24_tp2_async_8GPU.yaml)**

    学生只见原题。教师复用 Learner 上冻结的同一基座。两者均使用 `xhigh`。与第 10 项相比，只改变教师的特权信息，设置 `opts_teacher_context: match_answer`。每条回复独立构造提示，同题的 8 条回复可以给教师 8 个不同的答案。教师提示不含数据集的 `solution` 或标准答案。

    - **有最终答案**　取思考结束后最后一个完整、非空的 `\boxed{...}`，直接告诉教师该预测正确，并要求逐步推导。即使预测与标准答案不同也照用。选择题保留原题及选项，能明确匹配时把字母展开为选项内容。
    - **没有最终答案**　保留该条回复，肯定当前推理方向并催促作答。思考尚未结束时，推理中的方框不算最终答案。若加入答案后教师提示超长，也使用这条提示。

    两种提示的开头如下，后面均附原题与 `\boxed{}` 输出要求。

    ```text
    The correct answer to the following problem is {matched_answer}.

    Use this information to guide your reasoning and derive the given answer step by step.
    ```

    ```text
    Your reasoning is on the right track. Please finish your reasoning and give the final answer as soon as possible.
    ```

    每步的 `opts_match_answered` 和 `opts_match_encouraged` 分别记录两种提示的条数，两者之和应等于 `opts_match_total`（256）。`opts_match_overlong` 单独统计其中因提示超长改用鼓励语的条数。

    **正式配置**　使用 8 张 H800，从第 0 步开始。Actor 用 (0, 1)、(2, 3) 两组，Learner 用 (4, 5)、(6, 7) 两组，均为 TP=2。设置 `controller.max_inflight_batches=2`，最多 2 批同时在途。分卡时调度器自动得到 `actor_batches_per_wave=1`，**Actor 单次 rollout 只生成 1 个全局 batch**（32 题 × 8 条回复）。Learner 更新第一批时，Actor 可继续生成第二批。沿用第 10 项的 LoRA、`G=5` 和 `τ=50`。SwanLab 写入私有空间 `Post_Training/OPTS`，实验组为 `Open_Weight`。

    训练使用 `data/OPTS_train.json`，共 100 步，回复上限 8,192 tokens。训练前及每 10 步只评测 `data/OPTS_test.json` 中的 `AIME24`，每题 16 条回复，上限 32,768 tokens。保存评测 rollout，记录 Avg@16、Pass@16、平均回复长度和截断率。每 10 步保存评测 LoRA。

    若 16327 端口尚未运行 Redis，在单独的终端启动。

    ```bash
    redis-server --bind 127.0.0.1 --port 16327 --save "" --appendonly no
    ```

    在仓库根目录运行以下命令。使用短临时目录，避免 vLLM 的进程通信路径过长。

    ```bash
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)"
    export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
    export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=7200
    export TMPDIR="$(mktemp -d /tmp/opts27.XXXXXXXX)"
    unset FRUGALOPL_TEACHER_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
    bash scripts/start_train.sh --no-tmux configs/training/27_qwen3_8_27b_xhigh_match_answer_g5_aime24_tp2_async_8GPU.yaml
    ```

    **短验证范围**　在 8 张 RTX PRO 5000 72GB 上从第 0 步完成 3 次更新。每轮各生成 1 批，第二批在第一步更新完成前生成，第三批加载了第 1 步的 LoRA。768 条回复全部参与更新，其中 286 条采用预测答案，482 条采用鼓励提示。已核对第 3 步的 LoRA 和训练状态。

    短测将训练和评测回复上限均设为 1,024 tokens，末尾评测 1 道 AIME24，保存 16 条回复，其中 15 条截断。另用历史回复和构造样例离线验证了答案提取、选择题标签和缺失答案处理。H800 上的正式训练与 32K 评测尚未运行。
