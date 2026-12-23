# OPTS 八卡评测清单

在仓库根目录逐组运行，每组使用 8 张 H800，前台执行，每题采样 16 次。将 `../models` 换成实际模型目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
unset FRUGALOPL_MODEL_PATH FRUGALOPL_LORA_PATH SWANLAB_RUN_ID
```

01–06 在 AMC23 和 LogicBench 上评测，TP=1，最大生成长度 16K，λ 从 −2 到 2，步长 0.2。03 和 04 任选一种解码方式。

07–10 分别评测 Qwen3.8-27B 的四个思考档位，覆盖 OPTS-Test 全部 10 个数据集，TP=2，4 个副本，最大生成长度 80K。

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

03. **[OLMo-3-7B · 策略空间](../configs/eval/lambda_policy_space/olmo3_7b.yaml)**　融合 `Olmo-3-7B-Think` 和 `Olmo-3-7B-Instruct` 的 logits，使用常规解码，每卡并发 6 条。

    ```bash
    export FUSION_MODEL_ROOT="$(realpath ../models)"
    bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b.yaml
    ```

04. **[OLMo-3-7B · 策略空间（可选）](../configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml)**　与 03 使用相同模型和 λ 网格，改用 n-gram 推测解码，每步最多提议 7 个 token，每卡并发 6 条。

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

07. **[Qwen3.8-27B · 关闭思考](../configs/eval/qwen38_27b_opts/off.yaml)**　`enable_thinking=false`

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_off.sh
    ```

08. **[Qwen3.8-27B · 低档思考](../configs/eval/qwen38_27b_opts/low.yaml)**　`reasoning_effort=low`

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_low.sh
    ```

09. **[Qwen3.8-27B · 中档思考](../configs/eval/qwen38_27b_opts/medium.yaml)**　`reasoning_effort=medium`

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_medium.sh
    ```

10. **[Qwen3.8-27B · 最高档思考](../configs/eval/qwen38_27b_opts/xhigh.yaml)**　`reasoning_effort=xhigh`

    ```bash
    FRUGALOPL_MODEL_PATH="$(realpath ../models/Qwen3.8-27B)" \
      bash scripts/eval_qwen38_xhigh.sh
    ```
