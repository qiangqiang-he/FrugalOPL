# Lambda Policy Space 与 Lambda Parameter Space · H800 八卡评估

每份配置对应一个独立的 SwanLab run。每张卡运行一个 TP=1 副本，同一 λ 下八张卡各分担 580 条回复。AMC23 和 LogicBench 都完成、打分并写入汇总后，才会开始下一个 λ。

| 实验 | SwanLab Group | 计算方式 | 提示模板 |
| --- | --- | --- | --- |
| 策略空间，三组 | `Lambda_Policy_Space` | 每卡两个策略，每步融合 logits | A、B 各自的原生模板 |
| 参数空间，两组 | `Lambda_Parameter_Space` | 每卡一个模型，每个 λ 切换一次权重 | 始终使用学生 A 的 Thinking 模板 |

## 模型和数据

模型路径由 `FUSION_MODEL_ROOT` 和表中的目录名拼接。未设置时，根目录默认为项目同级的 `../models`。也可以在 YAML 中填写绝对路径。学生路径为 `run.policy.model_name_or_path`，教师路径按实验分别为 `logits_fusion.model_b` 和 `parameter_fusion.model_b`。

| 策略空间配置 | 参数空间配置 | 学生 A | 教师 B |
| --- | --- | --- | --- |
| [Qwen3 2507](../configs/eval/lambda_policy_space/qwen3_4b_2507.yaml) | [Qwen3 2507](../configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml) | `Qwen3-4B-Thinking-2507` | `Qwen3-4B-Instruct-2507` |
| [Qwen3 两种模式](../configs/eval/lambda_policy_space/qwen3_4b_modes.yaml) | 两种模式共享参数 | `Qwen3-4B`，`enable_thinking=true` | `Qwen3-4B`，`enable_thinking=false` |
| [OLMo 3](../configs/eval/lambda_policy_space/olmo3_7b.yaml) | [OLMo 3](../configs/eval/lambda_parameter_space/olmo3_7b.yaml) | `Olmo-3-7B-Think` | `Olmo-3-7B-Instruct` |

每个目录须包含模型配置、generation_config.json、全部 safetensors 权重及索引、tokenizer 和原生聊天模板。OLMo 目录名中的 Think 对应思考模型。双模式组必须用支持开关的 Qwen3-4B。

数据使用已有的 `data/OPTS_test.json`。如数据位于其他位置，修改[公共配置](../configs/eval/lambda_policy_space/_common.yaml)的 `actor.evaluation.dataset_path`。文件顶层应包含 AMC23 和 LogicBench 两个数组，各有 40 和 250 条记录。每条需包含 `question`、`answer`。模型权重、数据和凭据由运行环境提供。

## 启动前

从 FrugalOPL 根目录运行。验证环境使用 Python 3.12、PyTorch 2.10.0+cu128、vLLM 0.19.1、Transformers 5.9.0 和 SwanLab 0.10.1。后端依赖 vLLM V1 的内部接口，版本校验精确到补丁号。H800 方案按 8 × 80 GB 规划。选卡前核实八张卡均可用，并按所在集群要求登记任务。以下示例假定已分配卡 0 至 7。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FUSION_MODEL_ROOT="$(realpath ../models)"
export FRUGALOPL_PYTHON="$(command -v python)"
unset FRUGALOPL_MODEL_PATH FRUGALOPL_LORA_PATH
# 在已有凭据文件中设置 SWANLAB_API_KEY，或使用已登录的 SwanLab 环境
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"
```

如果已用其他方式登录且没有该文件，执行 `unset FRUGALOPL_SWANLAB_ENV_FILE`。例如模型放在 `/data/models` 时，执行 `export FUSION_MODEL_ROOT=/data/models`，第一组会从 `/data/models/Qwen3-4B-Thinking-2507` 与 `/data/models/Qwen3-4B-Instruct-2507` 加载。

## H800 八卡正式命令

各命令均为前台运行，无 tmux。同一批八张卡一次只执行一组。每次运行分别使用独立的日志路径。若调度器已经提供 `GPU_LOG`，请保留调度器的设置。

### 策略空间

**第一组 · Qwen3-4B 2507**

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/qwen3_4b_2507.yaml
```

**第二组 · Qwen3-4B 双模式**

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/qwen3_4b_modes.yaml
```

**第三组 · OLMo-3-7B**

两种解码方式使用相同的模型、λ 网格、数据、温度、top-p 和 16K 回复预算。每次选一条命令，结果分别写到 `olmo3_7b_hybrid` 和 `olmo3_7b_ngram`。原目录 `olmo3_7b` 保留给旧配置，避免覆盖已有汇总或误续跑。

常规解码，适合需要与原生采样器对照的实验。

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b.yaml
```

重复片段较多的长回复可以用 [n-gram 推测解码](../configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml)。每次提出最多 7 个候选，双模型先得到融合 logits，vLLM 按目标分布验证候选并执行拒绝采样。单模型端点由对应模型验证。该模式不需要额外的草稿模型。它改变随机数消耗顺序，同一 seed 的回复可能不同。请在同一条曲线上固定解码方式，分别报告两种运行的结果。

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_policy_space/olmo3_7b_ngram.yaml
```

### 参数空间

**第一组 · Qwen3-4B 2507**

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/qwen3_4b_2507.yaml
```

**第二组 · OLMo-3-7B**

单模型使用原生滑窗页回收与异步调度，最多并发 14 条。新目录为 `outputs/lambda_parameter_space/olmo3_7b_hybrid`。

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/lambda_parameter_space/olmo3_7b.yaml
```

## 共同评估设置

- λ 从 −2.0 到 2.0，间隔 0.2，包含两个端点及 0、1。所有副本同时处理同一 λ。每组 21 个 λ，每题 16 条独立采样，单个 λ 共 640 + 4,000 = 4,640 条，每组 97,440 条。
- 输入只含题干和统一任务指令，不提供参考答案、solution 或示范。每条轨迹的随机种子为 `42 + 16 × 全局题号 + 样本号`，从零开始，各 λ 的种子安排相同。
- 温度 0.6、top-p 0.95，关闭 top-k。最多生成 16,384 token，另留 2,048 token 作为提示预算。保持 `enforce_eager: false` 和 `FULL_DECODE_ONLY`。
- 从最后一个有效的 `\boxed{...}` 提取答案，选择题填写选项字母。触及回复长度上限按错误计。Avg@16 是每题正确比例的平均值，Pass@16 是至少答对一次的题目占比，平均回复长度包含被截断的回复，截断率的分母为该数据集本轮全部回复数。

### 参数空间的权重与模板

[参数空间公共配置](../configs/eval/lambda_parameter_space/_common.yaml) 继承评测与采样设置，关闭 logits 融合。两组共 194,880 条回复。每个 λ 都从两份原始 BF16 safetensors 权重独立计算

$$
\theta_\lambda = \theta_A + \lambda (\theta_B - \theta_A).
$$

每台机器只读取一次两份原始权重，所有副本共享 CPU 上的原始张量。启动前用 `df -h /dev/shm` 检查共享内存，Qwen3 需要约 15 GiB，OLMo 需要约 27.2 GiB。容器运行时建议分配至少 32 GiB 的共享内存，并为两个同时读取的权重分片预留主机内存。

每张卡分块以 FP32 计算并写回 vLLM 的 BF16 参数。首次切换逐项核对 vLLM 原生学生权重，覆盖 QKV、门控投影、归一化、嵌入及输出头。每次切换前等待旧请求结束，关闭前缀缓存，复用同一模型、参数地址和 CUDA Graph。无需保存中间模型。

λ=0 和 λ=1 直接复制并核对学生、教师权重。所有 λ 的输入模板、tokenizer、解码和停止条件固定为学生的 Thinking 设置。**λ=1 测量教师权重在学生模板下的表现**，与策略空间的原生 Instruct 端点须分开解读。OLMo 的 10 个特殊 ID 两侧含义不同，参数空间按原始张量行号融合，沿用学生的 ID 解释，不重排或屏蔽这些行。

### 策略空间的双模型解码

- 两侧分别用自己的模板计算位置并维护独立 KV。双模式组仅共享只读权重。每步用 FP32 计算 `zA + λ × (zB − zA)` 后采样一次，相同 token 进入两个模型。λ=0、1 分别只运行 A、B 的原生提示、前向及输出头。另一份权重继续驻留，模式切换时重新捕获 CUDA Graph。
- **OLMo 的特殊 ID 例外**。这两份 tokenizer 在 ID 100266 至 100275 的工具标签和保留符上不一致。各自的提示保留原生编码。双模型采样时，只在两侧词表差异精确匹配这 10 个 ID 时才允许排除它们，其他不匹配立即报错。λ=0 和 1 保留对应单模型的原始分布。
- **OLMo 的混合 KV 缓存**。每个模型有 24 层滑动窗口和 8 层全注意力。调度器按较长提示的位置分配页。另一侧模板短 39 个 token，故滑窗页需保留 4,096 + 39 = 4,135 个位置。代码从实际提示计算最大偏移，按每个 KV 组自己的页表重映射另一侧的写入位置。注意力计算仍使用原生 4,096 窗口，完整注意力层保留全部历史。
- 两组 Qwen3 每卡最多并发 24 条。OLMo 双模型用 6 路，常规解码异步调度，n-gram 使用同步调度。推测解码时，一条序列占 8 个验证位置，捕获尺寸为 8 到 48 的 8 的倍数。短匹配用周期片段补足，未匹配时用末 token 提议，所有位置仍需模型验证。保持 `enforce_eager: false` 和 `FULL_DECODE_ONLY`。

### 长回复吞吐检查

日志里每张卡每 512 个引擎步和每轮结束时输出一次统计。`tokens` 包括仍在生成的回复，`tok/s` 是从本轮开始计时的实际输出吞吐，`preemptions` 是累计抢占次数，`kv` 是当前页池占用。`ETA_at_length_cap` 按近期速度 `recent_tok/s` 和剩余回复都到上限的假设估算单卡本轮剩余时间。比较吞吐要读完整一轮的末行，包含最后几条长回复。SwanLab 仍只在 λ 完成后写正式指标。

检查启动日志中的 `OLMo KV groups=4`、策略空间 `retained_windows` 里的 4135、参数空间的 4096，以及非零 `graph_count`。双卡诊断可设置 `actor.engine.disable_log_stats: false` 和 `actor.engine.cudagraph_metrics: true` 查看实际 `FULL` 重放计数。

## SwanLab 与本地结果

默认使用工作区 `qhe`、项目 `OPTS`，分别写入 `Lambda_Policy_Space` 和 `Lambda_Parameter_Space`。正式运行前确认有写入权限，按需修改公共配置的工作区和项目。每个 λ 写入一个 step，step 1 至 21 对应 λ = −2.0 至 2.0。用 `lambda` 作为横轴，或按 `λ = (step − 11) / 5` 换算。

| 数据集 | 正确率 | 至少答对一次 | 平均回复长度 | 截断率 |
| --- | --- | --- | --- | --- |
| AMC23 | `AMC23/Avg@16` | `AMC23/Pass@16` | `AMC23/average_response_length` | `AMC23/truncation_rate` |
| LogicBench | `LogicBench/Avg@16` | `LogicBench/Pass@16` | `LogicBench/average_response_length` | `LogicBench/truncation_rate` |

比例上传为 0–1，长度单位为 token。结果分别写到 `outputs/lambda_policy_space/` 和 `outputs/lambda_parameter_space/` 下以配置名命名的子目录。逐组更新 `summary.json`、`summary.md` 和 `progress.json`。仅保留聚合指标、运行配置和日志，不落盘回复、token 或逐题答案。按原配置重启会创建新的 SwanLab run，按原顺序写入已完成 λ 的指标，重新生成未完成的一组。全部完成后再次启动会直接返回。修改配置后请使用新的输出目录。

## 双卡验证

双卡验证用 tmux 托管，缩短回复只检查执行路径和记分流程。验证用 YAML 放在本地 `tests/configs/` 下，不提交测试文件。双卡需先按实际空闲设备重新选卡和登记，在测试日志目录使用本次独有的绝对路径。

### 参数空间双卡验证

以下为 RTX PRO 5000 Blackwell 的 FlashAttention 2 测试设置。将 `pair` 改为 `olmo3_7b` 即可验证第二组。H800 正式配置保留 FlashAttention 3。

```bash
export CUDA_VISIBLE_DEVICES=0,1
pair=qwen3_4b_2507
mkdir -p tests/configs tests/outputs/.logs
export GPU_LOG="$PWD/tests/outputs/.logs/param_${pair}-$(date +%Y%m%d%H%M%S).log"
cat > "tests/configs/param_${pair}.yaml" <<YAML
extends: ../../configs/eval/lambda_parameter_space/${pair}.yaml
run:
  output_dir: tests/outputs/param_${pair}
  swanlab: {mode: offline}
actor:
  gpu_ids: [0, 1]
  engine:
    gpu_memory_utilization: 0.64
    attention_config: {flash_attn_version: 2}
  evaluation:
    max_examples: 2
    generation: {max_response_length: 32}
YAML
bash scripts/start_eval.sh --tmux "tests/configs/param_${pair}.yaml"
```

检查每卡首轮的 `checked_native` 和 λ=0、1 的 `checked_endpoint` 是否为真。各轮日志都应出现 `mode=parameters`、`FULL_DECODE_ONLY` 和非零的 `graph_count`。

如果只想验证自然停止和判分，可在上述测试 YAML 中把 `max_response_length` 设为 `2048`，新增顶层 `parameter_fusion: {lambdas: [0.0, 0.4, 1.0]}`，并指定新的测试输出目录和日志。

### 策略空间双卡验证

以下为 H20 的测试设置。修改 `pair` 为 `olmo3_7b` 或 `olmo3_7b_ngram` 可验证两种 OLMo 策略解码。RTX PRO 5000 上将 FlashAttention 版本改为 2。检查长回复时，把测试上限改为 16384，保留 `rollouts_per_batch: 64`，在顶层加 `logits_fusion: {lambdas: [-2.0]}`，并使用新的输出目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1
pair=qwen3_4b_2507
mkdir -p tests/configs tests/outputs/.logs
export GPU_LOG="$PWD/tests/outputs/.logs/${pair}-$(date +%Y%m%d%H%M%S).log"
cat > "tests/configs/dual_${pair}.yaml" <<YAML
extends: ../../configs/eval/lambda_policy_space/${pair}.yaml
run:
  output_dir: tests/outputs/dual_${pair}
  swanlab: {mode: offline}
actor:
  gpu_ids: [0, 1]
  engine: {gpu_memory_utilization: 0.76}
  evaluation:
    max_examples: 2
    generation: {max_response_length: 32}
YAML
bash scripts/start_eval.sh --tmux "tests/configs/dual_${pair}.yaml"
```

启动日志中检查 `Fusion backend`、`separate_kv=True`、非零的 `graph_count`，以及 λ=0、1 的 `mode=A`、`mode=B`。每个 λ 的两个数据集各 32 条回复，全组共 1,344 条。短回复通常会被截断，不能将验证指标作为模型正式得分。

## 已验证的范围

### OLMo 长回复与模式切换

在 RTX PRO 5000 72 GB 上用 vLLM 0.19.1、FlashAttention 2、BF16 和 CUDA Graph 做压力测试。先用四卡跑策略空间原版、另四卡同时跑参数空间原版，随后分双卡验证改动。每次取 AMC23 和 LogicBench 各第一题，λ = −2，最大生成长度 16,384。按实际输出 token 总数除以卡数和最慢副本的解码时间计算每卡吞吐，含尾部等待，不含模型加载与编译。不同批量和解码方式会改变样本和完成顺序，不能据此推算整个网格的提速。

| 方案 | 每卡回复数 | 每卡 token/s | 每卡抢占次数 |
| --- | ---: | ---: | ---: |
| 策略空间原版 | 8 | 78.9 | 10–13 |
| 策略空间固定宽度 n-gram | 8 | 208.2 | 0 |
| 参数空间原版 | 8 | 230.2 | 2 |
| 参数空间混合 KV 与异步调度 | 14 | 301.9 | 0 |

固定宽度 n-gram 的两张卡分别用了 345.5 和 629.6 秒，尾部差异显著。另一次可变宽度、并发 8 的试验达到每卡 352.8 token/s，但两卡共抢占 5 次，且只核实了图捕获。固定宽度版保留了实际 FULL 重放统计。若生成很少重复，推测解码的验证开销可能超过收益，建议使用常规解码对照。

复测上述两条优化配置时，在本地 `tests/configs/` 新建以下两个测试 YAML，分别继承对应的正式配置。将 `actor.gpu_ids` 和 `CUDA_VISIBLE_DEVICES` 设为同一对空卡，在 `actor.evaluation` 下设置 `max_examples: 1`、`rollouts_per_batch: 64`、`generation.max_response_length: 16384`。策略空间 `olmo_full_p.yaml` 继承 `olmo3_7b_ngram.yaml`，设置 `logits_fusion.lambdas: [-2.0]`，每题采样 8 条。参数空间 `olmo_fast_w.yaml` 继承参数空间的 `olmo3_7b.yaml`，设置 `parameter_fusion.lambdas: [-2.0]`，每题采样 14 条。RTX 测试保留正式配置的 0.92 显存预算，覆盖 FlashAttention 版本为 2。各自设置 `run.swanlab.enabled: false` 和 `tests/outputs/` 下独立的 `run.output_dir`，分别登记任务和日志。

```bash
# 仅在对应卡空闲且已完成登记后，分别执行
bash scripts/start_eval.sh --tmux tests/configs/olmo_full_p.yaml
bash scripts/start_eval.sh --tmux tests/configs/olmo_fast_w.yaml
```

常规策略解码与 n-gram 解码分别用 4,608 和 1,024 的生成上限验证了 λ = −2、0、0.4、1，覆盖双模型、学生、再融合、教师四个阶段。两种解码均记录到四组 KV、4,135 的滑窗页保留长度及非零的 FULL 图重放。参数空间的滑窗保持 4,096。下文 32-token 结果记录的是早期配置的功能检查。

### 参数空间

在两张 RTX PRO 5000 Blackwell 上使用 vLLM 0.19.1、FlashAttention 2 和 CUDA Graph 验证两组配置。每组在 AMC23 和 LogicBench 各取前 2 题，每题 16 条回复，上限 32 token，按顺序跑完 21 个 λ。两组共 2,688 条，均达到长度上限。逐步回读 SwanLab 离线文件，合计 378 个标量均与本地汇总一致。

| 模型组 | 原始权重张量数 | 每卡模型加载占用 | 每卡捕获的解码图数 |
| --- | ---: | ---: | ---: |
| Qwen3 2507 | 398 | 7.61 GiB | 8 |
| OLMo 3 | 355 | 13.63 GiB | 5 |

两组均逐项核对原生学生权重和 λ=0、1 端点。对全部 290 道题检查了学生模板、思考起始标记和答案隔离。另用小型 BF16 张量验证了八个 CPU 进程共享原始权重，同一张 CUDA Graph 在连续切换参数后重放 26 次，输出逐次与独立计算一致。

### 策略空间

在两张 H20 上用 vLLM 0.19.1、FlashAttention 3 和 CUDA Graph 跑完了三组短回复测试。每组依次完成 21 个 λ，每个数据集取前 2 题，每题 16 条回复，上限 32 token。三组合计 4,032 条。逐步回读 SwanLab 离线文件，每组 189 个标量（λ 和两套数据的八项指标）均与本地汇总一致。已检查两侧 KV 分离、双模式权重共享及 λ=0、1 的单模型切换。

对全部 290 道题分别渲染两侧模板，检查题干输入不含答案或解答字段。下表的长度差为学生提示长度减去教师提示长度。显存来自 H20 单卡的模型加载日志，不包括后续 KV 和图捕获开销。

| 模型组 | 提示长度差（token） | 最长提示（token） | 每卡模型加载占用 |
| --- | ---: | ---: | ---: |
| Qwen3 2507 | +2 | 289 | 15.15 GiB |
| Qwen3 双模式 | −4 | 291 | 7.56 GiB |
| OLMo 3 | +39 | 354 | 27.22 GiB |

CPU 模拟已验证八个副本的任务分配与逐 λ 汇总顺序。H800 八卡的实际吞吐、16K 长回复的显存峰值及 SwanLab 云端写入仍需在正式环境验证。
