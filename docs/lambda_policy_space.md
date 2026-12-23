# OPTS 八卡评测清单

在仓库根目录逐组运行，每组使用 8 张 H800，前台执行。将 `../models` 换成实际模型目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
unset FRUGALOPL_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
```

**共同采样设置**　每题采样 16 次，每个副本每批最多 64 条回复，统计 Avg@16 和 Pass@16。所有实验使用 `temperature=0.6`、`top_p=0.95`、`top_k=-1`（关闭）和 `seed=42`。

**共同推理设置**　BF16，`gpu_memory_utilization=0.92`，`max_num_batched_tokens=4096`，`enforce_eager=false`，CUDA Graph 使用 `FULL_DECODE_ONLY`。

**01–06**　在 AMC23 和 LogicBench 上扫描 λ，从 −2 到 2，步长 0.2，共 21 个取值。每个 λ 评测 290 题、4,640 条回复。8 个 TP=1 副本，`max_response_length=16384`（16K），`max_model_len=18432`。03 和 04 任选一种解码方式。

**07–10**　在 OPTS-Test 全部 10 个数据集上对比四个思考档位，每档评测 1,578 题、25,248 条回复。4 个 TP=2 副本，每个副本最多并发 32 条，`max_response_length=81920`（80K），`max_model_len=90112`。

01. **[Qwen3-4B 2507 · 策略空间](../configs/eval/lambda_policy_space/qwen3_4b_2507.yaml)**　融合 `Qwen3-4B-Thinking-2507` 和 `Qwen3-4B-Instruct-2507` 的 logits，每卡并发 24 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/qwen3_4b_2507.yaml
    ```

02. **[Qwen3-4B 双模式 · 策略空间](../configs/eval/lambda_policy_space/qwen3_4b_modes.yaml)**　同一份 `Qwen3-4B` 权重分别开启和关闭思考，融合两种模式的 logits，每卡并发 24 条。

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

05. **[Qwen3-4B 2507 · 参数空间](../configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml)**　融合 `Qwen3-4B-Thinking-2507` 和 `Qwen3-4B-Instruct-2507` 的权重，固定 Thinking 模板，每卡并发 24 条。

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
