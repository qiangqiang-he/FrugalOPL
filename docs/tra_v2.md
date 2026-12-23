# TRA_v2 八卡实验启动清单

按下表优先级运行，共 **15 组8卡H800配置**。全部采用 **Actor/Learner逐卡共卡、同步训练、单batch在途**；每组 **200 steps、学习率2e-5、LoRA rank64/alpha128、全局32题×8回复**。

训练数据为过滤后的 **27,738题**，文件已添加数量后缀：`data/openthoughts_math_27K.json`。TRA_v2与standard-OPSD、FKL统一只加载这个主文件，并使用其中原始`solution`；`data/openthoughts_math_error_solutions_27K.json`单独保留，按五位字符串`idx`对应，供后续错误解答实验使用。两份文件内容与改名前完全一致；`27K`为数量简称，精确数量为27,738。详见[当前训练数据规范](error_solution_collection.md#8-27k文件命名与统一训练入口)。上述数据及训练入口已同步到GitHub的TCPO_v1分支。

初始及每 **10 steps** 评估 **AMC23、AIME24 Avg@16**，每次请求最多64条回复。除Qwen2.5-Math外，均为 **8K训练回复 / 32K评估回复**，Actor总窗口40960、Learner序列上限16384，为prompt留位。Math保持 **4096总上下文（prompt＋回复）**。截断一律计错。

共同超参为 `tra_v2_clip: 4`、`tra_v2_tau: 100`。三组Qwen3 Thinking、2507、两组DeepSeek、Phi Reasoning及OLMo Think的 **gain=1**；**三组Qwen3 No thinking（清单5、6、7）和OLMo Instruct的gain=20**；Phi Instruct与两组Math的 **gain=5**。SwanLab Project为 **TRA_v2**，按模型分组。修改gain或位置编码的配置使用新run名称，从头启动。

OLMo两组使用官方原生 **YaRN：8192×8=65536、theta500000、sliding window4096**，**仅第4、8、…、32层Full Attention使用YaRN及其attention scaling，其余24个Sliding层使用普通RoPE**。共享配置开启 `olmo3_full_attention_yarn: true`，HF Learner与vLLM Actor/评测按层对齐。Phi两组使用官方 **LongRoPE长分支**，保留128K位置归一化；不是YaRN。Qwen3、DeepSeek和Math保持各自普通RoPE。位置编码说明及检查范围见[验证记录](tra_v2_method.md#2026-12-05配置olmo原生yarnphi-longrope及15组八卡清单)。

| 优先级 | 模型 / 模式 | gain | 训练预算 | 评估预算 | 位置编码 |
|---:|---|---:|---|---|---|
| [1](#1-qwen3-17b--thinking) | Qwen3-1.7B · Thinking | 1 | 回复8K | 回复32K | 普通RoPE |
| [2](#2-qwen3-4b--thinking) | Qwen3-4B · Thinking | 1 | 回复8K | 回复32K | 普通RoPE |
| [3](#3-qwen3-8b--thinking) | Qwen3-8B · Thinking | 1 | 回复8K | 回复32K | 普通RoPE |
| [4](#4-qwen3-4b-instruct-2507--no-thinking) | Qwen3-4B-Instruct-2507 · No thinking | 1 | 回复8K | 回复32K | 普通RoPE |
| [5](#5-qwen3-17b--no-thinking) | Qwen3-1.7B · No thinking | 20 | 回复8K | 回复32K | 普通RoPE |
| [6](#6-qwen3-4b--no-thinking) | Qwen3-4B · No thinking | 20 | 回复8K | 回复32K | 普通RoPE |
| [7](#7-qwen3-8b--no-thinking) | Qwen3-8B · No thinking | 20 | 回复8K | 回复32K | 普通RoPE |
| [8](#8-phi-4-mini-instruct) | Phi-4-mini-instruct | 5 | 回复8K | 回复32K | LongRoPE |
| [9](#9-phi-4-mini-reasoning) | Phi-4-mini-reasoning | 1 | 回复8K | 回复32K | LongRoPE |
| [10](#10-olmo-3-7b-think) | Olmo-3-7B-Think | 1 | 回复8K | 回复32K | YaRN仅Full层 |
| [11](#11-olmo-3-7b-instruct) | Olmo-3-7B-Instruct | 20 | 回复8K | 回复32K | YaRN仅Full层 |
| [12](#12-deepseek-r1-distill-qwen-7b) | DeepSeek-R1-Distill-Qwen-7B | 1 | 回复8K | 回复32K | 普通RoPE |
| [13](#13-deepseek-r1-distill-qwen-15b) | DeepSeek-R1-Distill-Qwen-1.5B | 1 | 回复8K | 回复32K | 普通RoPE |
| [14](#14-qwen25-math-7b-instruct) | Qwen2.5-Math-7B-Instruct | 5 | 总上下文4K | 总上下文4K | 原生普通RoPE |
| [15](#15-qwen25-math-15b-instruct) | Qwen2.5-Math-1.5B-Instruct | 5 | 总上下文4K | 总上下文4K | 原生普通RoPE |

表格及章节编号是**优先级**，配置文件保留历史编号。命令在仓库根目录执行；将 `/your/existing/models/` 替换为服务器已有模型目录。先设置一次仓库外凭据文件路径：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

## 1. Qwen3-1.7B · Thinking

[配置文件](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml)。gain=1，8K/32K。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
```

## 2. Qwen3-4B · Thinking

[配置文件](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml)。gain=1，8K/32K。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
```

## 3. Qwen3-8B · Thinking

[配置文件](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml)。gain=1，8K/32K。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

## 4. Qwen3-4B-Instruct-2507 · No thinking

[配置文件](../configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml)。gain=1，8K/32K。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B-Instruct-2507
bash scripts/start_train.sh configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml
```

## 5. Qwen3-1.7B · No thinking

[配置文件](../configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml)。gain=20，8K/32K；运行名称和Redis前缀为新的 `native_gain20`。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml
```

## 6. Qwen3-4B · No thinking

[配置文件](../configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml)。gain=20，8K/32K；运行名称和Redis前缀为新的 `native_gain20`。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml
```

## 7. Qwen3-8B · No thinking

[配置文件](../configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml)。gain=20，8K/32K；运行名称和Redis前缀为新的 `native_gain20`。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml
```

## 8. Phi-4-mini-instruct

[配置文件](../configs/training/tra_v2/15_phi4_mini_instruct_200steps_8GPU.yaml)。gain=5，8K/32K；LongRoPE统一长分支，LoRA使用融合投影层，保留模型自己的Instruct模板。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Phi-4-mini-instruct
bash scripts/start_train.sh configs/training/tra_v2/15_phi4_mini_instruct_200steps_8GPU.yaml
```

## 9. Phi-4-mini-reasoning

[配置文件](../configs/training/tra_v2/16_phi4_mini_reasoning_200steps_8GPU.yaml)。gain=1，8K/32K；LongRoPE统一长分支，LoRA使用融合投影层，保留模型自己的数学推理system与模板。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Phi-4-mini-reasoning
bash scripts/start_train.sh configs/training/tra_v2/16_phi4_mini_reasoning_200steps_8GPU.yaml
```

## 10. Olmo-3-7B-Think

[配置文件](../configs/training/tra_v2/14_olmo3_7b_think_200steps_8GPU.yaml)。gain=1，8K/32K；仅Full层使用YaRN，使用Think自己的system与模板。更新源码后从头启动新的 `full_only_yarn_gain1` run。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Think
bash scripts/start_train.sh configs/training/tra_v2/14_olmo3_7b_think_200steps_8GPU.yaml
```

## 11. Olmo-3-7B-Instruct

[配置文件](../configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml)。gain=20，8K/32K；仅Full层使用YaRN，使用Instruct自己的system与模板。更新源码后从头启动新的 `full_only_yarn_gain20` run。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml
```

## 12. DeepSeek-R1-Distill-Qwen-7B

[配置文件](../configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml)。gain=1，8K/32K，原生R1推理模板。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-7B
bash scripts/start_train.sh configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml
```

## 13. DeepSeek-R1-Distill-Qwen-1.5B

[配置文件](../configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml)。gain=1，8K/32K，原生R1推理模板。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-1.5B
bash scripts/start_train.sh configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml
```

## 14. Qwen2.5-Math-7B-Instruct

[配置文件](../configs/training/tra_v2/09_qwen25_math_7b_native4k_gain5_200steps_8GPU.yaml)。gain=5，原生4096总上下文；按实际prompt扣除回复预算，训练同时给教师prompt留位。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/09_qwen25_math_7b_native4k_gain5_200steps_8GPU.yaml
```

## 15. Qwen2.5-Math-1.5B-Instruct

[配置文件](../configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain5_200steps_8GPU.yaml)。gain=5，原生4096总上下文，预算规则同上。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-1.5B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain5_200steps_8GPU.yaml
```

本次配置更新仅做CPU检查，按用户要求未再启动GPU测试；H800八卡待运行。

## GSM8K参考池生成

使用Qwen3-1.7B No thinking，每题每轮2条、最大回复2048 tokens，最多3轮；每轮覆盖全部原始7473题。每卡单次最多256条rollout。仅保留未截断且答案判对的首次解答，三轮后仍无合格solution的记录从GSM8K_train.json删除。

解答生成已于2026-12-07完成：共3轮、44,838条回复，筛出7,098题，删除未取得合格解答的375题。三轮分别新增6,799、220、79题。全部筛出解答经过最终逐条判分复核，均未截断。

随后按Qwen3 tokenizer对solution正文计数（add_special_tokens=false），先删除超过512 tokens的187题，得到6,911题；再删除超过256 tokens的3,670题。当前正式池保留**3,241题**，solution平均**204.07 tokens**、最长**256 tokens**；保留记录的question、answer、solution及相对顺序均未改动。

正式参考池：[GSM8K_train.json](../data/GSM8K_train.json)，字段为question、answer、solution；solution均为非空字符串。S07的两个正式配置均已检查可从该最终数据池加载并随机选择配对的question/solution。

启动配置：[gsm8k_correct_qwen3_1p7b_2GPU.yaml](../configs/collection/gsm8k_correct_qwen3_1p7b_2GPU.yaml)。

## 评估脚本使用与修改

默认使用8张80GB GPU，每题生成16条回复，单卡单次最多64条rollout。八个数据集为AMC23、AIME24、AIME25、AIME26、HMMT-Feb-2025、MATH500、SciBench、LogiQA2.0，共1,060题、16,960条回复。回复上限32,768 tokens，temperature=0.6、top_p=0.95、top_k=-1；长度预算还需容纳题目和聊天模板。仅SciBench采用与r2opl一致的5%相对容差判分。

已通过SwanLab API选择的25个最佳检查点、来源run_name／run_id、step及逐项启动命令见[八卡检查点评估清单](checkpoint_evaluation.md)。该清单排除step 0和Phi，正式评估统一记录到TRA_v2项目的Checkpoint_Evaluation分组。

评估只启动Actor，不启动训练、Teacher或Learner。默认通过tmux持久运行，使用CUDA Graph，enforce_eager=false。

### 配置与启动

| 模型 | 模式 | 配置 |
| --- | --- | --- |
| Qwen3-8B No thinking | 基础模型 | [math_8GPU.yaml](../configs/eval/math_8GPU.yaml) |
| Qwen3-8B No thinking | 基础模型＋LoRA | [math_lora_8GPU.yaml](../configs/eval/math_lora_8GPU.yaml) |
| Olmo-3-7B-Instruct | 基础模型 | [olmo3_7b_instruct_8GPU.yaml](../configs/eval/olmo3_7b_instruct_8GPU.yaml) |
| Olmo-3-7B-Instruct | 基础模型＋LoRA | [olmo3_7b_instruct_lora_8GPU.yaml](../configs/eval/olmo3_7b_instruct_lora_8GPU.yaml) |

先设置执行服务器上的模型目录和私有凭据文件路径：

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

#### Qwen3-8B基础模型

默认不带参数即使用八卡配置：

```bash
bash scripts/start_eval.sh
```

也可以显式指定：

```bash
bash scripts/start_eval.sh configs/eval/math_8GPU.yaml
```

#### Qwen3-8B＋LoRA

先修改LoRA评估YAML中的actor.lora.path，指向同时包含adapter_config.json和adapter_model.safetensors的adapter目录。每个检查点分别设置run.name和run.output_dir，便于保存并比较结果。

```bash
bash scripts/start_eval.sh configs/eval/math_lora_8GPU.yaml
```

actor.lora.path=null表示基础模型；非空路径表示必须加载该LoRA。路径缺失、文件无效、rank超过Actor容量或实际加载失败都会报错。默认adapter容量为rank64，与项目训练配置一致。

#### Olmo-3-7B-Instruct基础模型

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_eval.sh configs/eval/olmo3_7b_instruct_8GPU.yaml
```

#### Olmo-3-7B-Instruct＋LoRA

先在对应YAML中填写实际adapter目录和本次评估的名称、输出目录：

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_eval.sh configs/eval/olmo3_7b_instruct_lora_8GPU.yaml
```

### 使用和修改配置

日常评估参数写在YAML中。启动脚本接受一个配置文件路径，默认读取configs/eval/math_8GPU.yaml；从项目根目录执行下面的命令。

#### 完整示例：评估训练第100步的LoRA

新建`configs/eval/my_qwen3_step100.yaml`，填写以下内容，并将基座模型和adapter路径替换为执行服务器上的实际目录：

```yaml
extends: math_lora_8GPU.yaml
run:
  name: Eval_Qwen3-8B_TRA_v2_S07_step100_avg16
  group: Abalation_Solutions
  output_dir: outputs/evaluation/qwen3_8b_tra_v2_s07_step100
  policy:
    model_name_or_path: /your/existing/models/Qwen3-8B
actor:
  lora:
    path: /your/project/outputs/experiment/checkpoints/step_100/adapter_lora
```

这份配置继承八卡、八个数据集、32K回复上限和每题16条等默认设置。每换一个检查点，填写对应的actor.lora.path（或export FRUGALOPL_LORA_PATH），并给run.name、run.output_dir设置新的名称。

```bash
# 本例在YAML里指定基座路径，清除此前设置的环境变量覆盖。
unset FRUGALOPL_MODEL_PATH
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
export FRUGALOPL_TMUX_SESSION=eval-qwen3-8b-s07-step100
bash scripts/start_eval.sh configs/eval/my_qwen3_step100.yaml
```

如果使用环境变量指定基座，设置`FRUGALOPL_MODEL_PATH=/实际模型目录`即可；它的优先级高于YAML中的run.policy.model_name_or_path。更换LoRA时，基座路径应指向训练该adapter时使用的模型。

#### 切换基础模型、OLMo和Thinking模式

基础模型评估将actor.lora.path设为null，并使用新的输出目录：

```yaml
actor:
  lora:
    path: null
```

评估OLMo LoRA时，上面的完整示例改为继承`olmo3_7b_instruct_lora_8GPU.yaml`，填写OLMo基座路径、对应adapter路径及新的run名称和输出目录。它会继续继承共享的OLMo模板和分层YaRN配置。

Qwen3示例默认No thinking。需要评估支持Thinking的模型时，在对应模型配置中设置：

```yaml
algorithm:
  enable_thinking: true
```

同时使用对应模型的基座和adapter，并将模式写入run.name以便区分。OLMo Instruct继续使用其专用Instruct配置。

#### 常改参数对照

通常在自己的评估YAML中覆盖这些字段；修改公共文件会影响全部继承它的配置。

| 要修改的内容 | YAML字段 | 默认值或修改方式 |
| --- | --- | --- |
| 实验名称 | run.name | 每个模型、检查点分别命名 |
| SwanLab分组 | run.group | 例如Abalation_Solutions |
| 结果目录 | run.output_dir | 每次修改配置使用新的目录 |
| 基座模型 | run.policy.model_name_or_path | 执行服务器上已有的模型目录；也可用FRUGALOPL_MODEL_PATH覆盖 |
| LoRA目录 | actor.lora.path | null为基础模型；非空时指向adapter目录 |
| LoRA容量 | actor.lora.max_rank | 64；应不小于adapter_config.json中的r及rank_pattern。缩放使用adapter保存的参数 |
| 使用哪些GPU | actor.gpu_ids | [0, 1, 2, 3, 4, 5, 6, 7]；填写实际GPU编号 |
| 每GPU的并行规模 | actor.engine.tensor_parallel_size | 1；当前默认每GPU一个独立Actor |
| 最大回复长度 | actor.evaluation.generation.max_response_length | 32768；单位为生成token数 |
| 模型总上下文预算 | actor.engine.max_model_len | 40960；需容纳题目、模板和回复 |
| 温度 | actor.evaluation.generation.temperature | 0.6 |
| top-p | actor.evaluation.generation.top_p | 0.95 |
| 每题回复数 | actor.evaluation.rollouts_per_prompt | 16；可设正整数N≤64，指标名随之变为Avg@N、Pass@N |
| 单卡单次rollout数 | actor.evaluation.rollouts_per_batch | 保持64，框架上限为64 |
| 最大并发序列数 | actor.engine.max_num_seqs | 64；调试时可降低，结合单卡显存实测调整 |
| vLLM显存比例 | actor.engine.gpu_memory_utilization | 0.85；结合模型和KV cache需求调整 |
| CUDA Graph | actor.engine.enforce_eager | 保持false |
| 评估题数 | actor.evaluation.max_examples | null为全量；调试时可设正整数 |
| 某数据集的题数 | actor.evaluation.datasets.数据集名.max_examples | 优先于上面的全局max_examples |
| 保存回复正文 | actor.evaluation.save_rollouts | true |
| SwanLab项目 | run.swanlab.project | TRA_v2 |
| SwanLab分组 | run.group | Checkpoint_Evaluation |
| SwanLab空间 | run.swanlab.workspace | qhe或对应的已有空间 |

例如，将执行卡位改为双卡，只需在自己的YAML中覆盖卡位；并发和KV cache另按模型的单卡显存需求设置：

```yaml
actor:
  gpu_ids: [0, 1]
```

#### 修改评测数据集

数据集在`actor.evaluation.datasets`中配置，每个文件包含question和answer字段。例如以下是仅评AIME24的datasets块：

```yaml
actor:
  evaluation:
    datasets:
      aime24:
        path: data/AIME-2024.json
```

继承采用递归合并：只在子配置中写aime24，会保留父配置中的其他数据集。要真正只评这一项，可按以下步骤制作专用配置：

1. 复制configs/common/evaluation_8GPU.yaml为configs/common/my_evaluation_8GPU.yaml。
2. 在副本的actor.evaluation.datasets中删除其余数据集条目，仅保留aime24。
3. 新建configs/eval/my_aime24.yaml，继承副本和模型配置：

```yaml
extends:
  - ../common/my_evaluation_8GPU.yaml
  - ../models/qwen3_8b.yaml
run:
  name: Eval_Qwen3-8B_base_aime24_avg16
  output_dir: outputs/evaluation/qwen3_8b_base_aime24
```

```bash
bash scripts/start_eval.sh configs/eval/my_aime24.yaml
```

OLMo专用配置同样继承自己的评估公共副本、../models/olmo3_7b_instruct.yaml和../common/olmo3_native_yarn.yaml，以保持现有模板和位置扩展逻辑。

#### 查看运行进度与结果

启动时会打印tmux会话、日志和退出状态文件路径。使用上面指定的会话名时：

```bash
tmux attach -t eval-qwen3-8b-s07-step100
```

也可以在另一个终端查看日志：

```bash
tail -f outputs/.logs/eval-qwen3-8b-s07-step100.log
```

任务结束后检查退出状态：

```bash
cat outputs/.logs/eval-qwen3-8b-s07-step100.status
```

在tmux中按Ctrl+B、再按D可退出查看并让任务继续。status文件在任务结束后生成，0表示成功，其他值表示失败。summary.json和details.json位于本次run.output_dir；SwanLab记录每个数据集的四项指标。

需要前台运行时，可以显式使用下列入口；默认仍为tmux：

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/my_qwen3_step100.yaml
```

前台模式保留控制台和日志输出，不生成tmux会话及.status文件。

#### 需要修改代码时的入口

| 内容 | 文件 |
| --- | --- |
| 启动参数、tmux和环境变量 | [scripts/start_eval.sh](../scripts/start_eval.sh) |
| 默认评估参数与数据集 | [configs/common/evaluation_8GPU.yaml](../configs/common/evaluation_8GPU.yaml) |
| 生成调度、答案判分与指标汇总 | [utils/eval.py](../utils/eval.py) |
| SwanLab上报与run绑定 | [utils/evaluation_logging.py](../utils/evaluation_logging.py) |
| OLMo训练和评估共用的位置配置 | [configs/common/olmo3_native_yarn.yaml](../configs/common/olmo3_native_yarn.yaml) |

### OLMo模板和YaRN

OLMo评估复用训练中的[olmo3_native_yarn.yaml](../configs/common/olmo3_native_yarn.yaml)，使用原生Instruct聊天模板及KL_OPSD_STUDENT_PROMPT，与已有训练后评估一致。

原始位置预算8,192，YaRN factor=8.0，模型位置上限65,536，RoPE theta=500,000，sliding_window=4,096。32层中第4、8、12、16、20、24、28、32层为Full Attention，应用YaRN；其余Sliding Attention层沿用原生RoPE。Actor继续使用vLLM原生的分层选择，Learner已有的分层修复保持相同语义。

回复上限仍为32,768，Actor上下文预算40,960，包含题目和模板。LoRA与基础模型使用完全相同的模板、位置编码与采样参数。

### 指标和SwanLab

每个数据集均记录：

| 指标 | 口径 | SwanLab键 |
| --- | --- | --- |
| Avg@16 | 每题16条回复的正确率，再对题目取平均 | evaluation/数据集/avg_at_16 |
| Pass@16 | 16条中至少一条正确的题目比例 | evaluation/数据集/pass_at_16 |
| 平均长度 | 全部回复的平均生成token数，包含错误及截断回复 | evaluation/数据集/average_response_length |
| 截断率 | 截断回复数除以总回复数 | evaluation/数据集/truncation_rate |

截断回复一律判错。正确率和截断率取值为0到1。数据集键为amc23、aime24、aime25、aime26、hmmt_feb2025、math500、scibench、logiqa2。

默认上传到 SwanLab 私有项目 `Post_Training/TRA_v2`，分组为 `Checkpoint_Evaluation`。项目和分组可在 `run` 配置中指定。逐题结果文件保存在执行机器上，完整配置、指标和终端日志会上传，包括其中的题目、答案或生成文本。启用在线记录时，启动前必须加载仓库外的私有凭据文件。

输出目录包含summary.json、details.json、逐批rollouts，以及swanlab_run.json和swanlab_metrics.json。summary同时标明base或lora模式；LoRA结果包含adapter指纹。SwanLab上报失败会使任务报错，已生成的本地结果仍然保存。

输出目录绑定本次配置、adapter和评测数据指纹；更换检查点或数据后设置新的run.output_dir。

### 验证

CPU检查：81项通过，包含五个数据集的四项指标、基础/LoRA选择、无效adapter、严格截断判错、SwanLab标量边界、数据指纹绑定及默认启动命令。

双卡GPU验证于2026-12-07完成，**7/7通过**，共生成1,072条测试回复：

| 验证 | 模型 | 模式 | 结果 |
| --- | --- | --- | --- |
| 五数据集、64条批次及尾批 | Qwen3-1.7B | 基础/LoRA分别运行 | 两组通过 |
| 五数据集、64条批次及尾批 | Olmo-3-7B-Instruct | 基础/LoRA分别运行 | 两组通过 |
| 实际32K回复预算 | Qwen3-1.7B、Olmo-3-7B-Instruct | 基础模型 | 两组通过 |
| 超过原始8K的输入 | Olmo-3-7B-Instruct | 9,072-token输入 | 通过 |

批次验证使用缩短的回复上限；32K预算和长输入探针使用专门测试题。LoRA均来自已有训练，分别确认196/224个非零LoRA B模块及两卡实际加载。上述小规模测试用于验证执行链路，正式八卡完整评测由用户在目标服务器运行。

使用SwanLab API回读全部7个run的**140项必需指标**（每run五个数据集×四项），数值均与本地summary一致。独立OLMo分层审计还确认了8个Full Attention层、24个Sliding层，以及HF与vLLM在float32/bfloat16下逐层位置编码一致。

## 消融实验-solution

本节独立于前面的1–15正式实验，列出18组八卡消融配置：standard-OPSD、TRA_v2、FKL各6组。S01 correct沿用已有基线，不新增训练。

全部使用Qwen3-8B、No thinking，训练100步，训练回复上限4096 tokens。standard-OPSD、TRA_v2的评估回复上限为32768，新增6组FKL为16384。全局32题×8回复，LoRA rank64/alpha128，八卡Actor/Learner逐卡共卡且同步运行；初始及每10步评估AMC23、AIME24 Avg@16。所有18组消融统一使用SwanLab Project=`TRA_v2`、Group=`Abalation_Solutions`。2026-12-09已将此前误设为TCDO的6份standard-OPSD消融配置更正为TRA_v2。

6组TRA_v2的gain均显式设置为20，沿用学习率2e-5、clip=4、tau=100。standard-OPSD的6组沿用学习率5e-6、clip=1e-7；FKL的6组沿用学习率5e-6、kl_token_clip=null，使用原有无裁剪Forward KL。standard-OPSD与FKL均无gain参数。

当前训练题与标准答案保持不变，只更换教师参考。standard-OPSD只拼接参考solution；TRA_v2与FKL均使用配对的“参考question → solution → 当前question”one-shot。学生prompt仅包含当前题目。随机选择按训练batch确定，同一题各rollout及所有Worker共享此次选择，断点恢复可复现。

固定正常示例和无意义示例见[solution_cases.yaml](../configs/ablations/solution_cases.yaml)。训练主文件为[openthoughts_math_27K.json](../data/openthoughts_math_27K.json)，错误解答通过idx关联[错误解答文件](../data/openthoughts_math_error_solutions_27K.json)。

运行前设置实际模型和私有凭据文件路径，每次运行一个实验：

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

最终双卡复验：**12/12全部通过，2026-12-07**；另有59项CPU检查通过。每组采用Qwen3-1.7B、2步缩小验证，已检查真实LoRA参数更新、CUDA Graph、共卡交接、adapter发布/加载及两步评估；当次simple两组使用6,911题数据池。随后筛选为当前3,241题，两个simple正式配置已通过更新后数据池的加载检查。12组运行日志均确认Group=`Abalation_Solutions`；八卡8B正式实验由用户运行。

### S02-OPSD · Wrong solution · standard-OPSD

通过五位字符串idx关联错误解答文件，参考question仍是当前题。

[配置文件](../configs/training/solution_ablation/s02_wrong_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s02_wrong_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S02-TRA · Wrong solution · TRA_v2

通过五位字符串idx关联错误解答文件，参考question仍是当前题。

[配置文件](../configs/training/solution_ablation/s02_wrong_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s02_wrong_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### S03-OPSD · Unrelated solution · standard-OPSD

每次从完整27K训练集随机选择另一题，排除当前idx、相同question和相同solution文本。

[配置文件](../configs/training/solution_ablation/s03_unrelated_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s03_unrelated_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S03-TRA · Unrelated solution · TRA_v2

每次从完整27K训练集随机选择另一题，排除当前idx、相同question和相同solution文本。

[配置文件](../configs/training/solution_ablation/s03_unrelated_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s03_unrelated_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### S04-OPSD · Fixed solution · standard-OPSD

所有样本固定使用候选5：正面概率2/3，等待HTH首次出现的期望次数，答案33/4；使用完整多步英文解答。

[配置文件](../configs/training/solution_ablation/s04_fixed_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s04_fixed_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S04-TRA · Fixed solution · TRA_v2

所有样本固定使用候选5：正面概率2/3，等待HTH首次出现的期望次数，答案33/4；使用完整多步英文解答。

[配置文件](../configs/training/solution_ablation/s04_fixed_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s04_fixed_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### S05-OPSD · Meaningless solution · standard-OPSD

所有样本固定使用用户提供的Thursday/triangle/refrigerator问题与penguins解答，完整原文保存在共享case文件中。

[配置文件](../configs/training/solution_ablation/s05_meaningless_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s05_meaningless_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S05-TRA · Meaningless solution · TRA_v2

所有样本固定使用用户提供的Thursday/triangle/refrigerator问题与penguins解答，完整原文保存在共享case文件中。

[配置文件](../configs/training/solution_ablation/s05_meaningless_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s05_meaningless_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### S06-OPSD · Shuffle solution · standard-OPSD

将当前正确solution按换行和标点切成短语后随机打乱；保护公式、括号和小数，保留全部片段及最终答案。单片段样本如实记录无法重排。

[配置文件](../configs/training/solution_ablation/s06_shuffle_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s06_shuffle_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S06-TRA · Shuffle solution · TRA_v2

将当前正确solution按换行和标点切成短语后随机打乱；保护公式、括号和小数，保留全部片段及最终答案。单片段样本如实记录无法重排。

[配置文件](../configs/training/solution_ablation/s06_shuffle_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s06_shuffle_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### S07-OPSD · Simple solution · standard-OPSD

每次从data/GSM8K_train.json的3,241题正确解答池中随机选取一题；所有solution均不超过256 tokens。

[配置文件](../configs/training/solution_ablation/s07_simple_standard_opsd_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s07_simple_standard_opsd_qwen3_8b_100steps_8GPU.yaml
```

### S07-TRA · Simple solution · TRA_v2

每次从data/GSM8K_train.json的3,241题正确解答池中随机选取一题；所有solution均不超过256 tokens。

[配置文件](../configs/training/solution_ablation/s07_simple_tra_v2_qwen3_8b_100steps_8GPU.yaml)。Group=`Abalation_Solutions`，训练100步。gain=20。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s07_simple_tra_v2_qwen3_8b_100steps_8GPU.yaml
```

### FKL消融（新增6组）

以下6组均为八卡正式配置，训练100步、训练回复上限4096、评估回复上限16384。Actor总上下文预算24576，为题目与模板保留8192 tokens。SwanLab Project=`TRA_v2`，Group=`Abalation_Solutions`。

2026-12-09验证：**65项CPU检查、6/6单卡Qwen3-8B链路测试通过**。GPU测试使用GSM8K小型测试数据，每组2步、2题×4回复，训练回复缩至1024，评估回复上限仍为16384。已确认CUDA Graph、Actor/Learner共卡交接、252个目标线性层的LoRA更新、adapter发布/加载及每步评估；SwanLab API回读六个run的36项指标，均与远端结果一致。

单卡测试保留3GB显存安全线，原始日志与最终adapter留在远端tests/outputs，完整恢复状态和中间adapter已清理。本轮双卡服务器正在运行既有评估，未进行双卡复验；八卡规模的显存和通信仍需在H800上确认。

#### S02-FKL · Wrong solution

按idx选择当前题的error_solution，示例question为当前题。

[配置文件](../configs/training/solution_ablation/s02_wrong_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s02_wrong_fkl_qwen3_8b_100steps_8GPU.yaml
```

#### S03-FKL · Unrelated solution

每个训练batch随机选择另一题的正确solution，并使用其对应question组成one-shot。

[配置文件](../configs/training/solution_ablation/s03_unrelated_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s03_unrelated_fkl_qwen3_8b_100steps_8GPU.yaml
```

#### S04-FKL · Fixed solution

统一使用已选候选5的完整数学题与解答，等待HTH的期望次数为33/4。

[配置文件](../configs/training/solution_ablation/s04_fixed_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s04_fixed_fkl_qwen3_8b_100steps_8GPU.yaml
```

#### S05-FKL · Meaningless solution

统一使用用户提供的Thursday/triangle/refrigerator问题及penguins解答。

[配置文件](../configs/training/solution_ablation/s05_meaningless_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s05_meaningless_fkl_qwen3_8b_100steps_8GPU.yaml
```

#### S06-FKL · Shuffle solution

随机打乱当前正确solution的短语和步骤，保留全部内容、公式及答案，配对当前question。

[配置文件](../configs/training/solution_ablation/s06_shuffle_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s06_shuffle_fkl_qwen3_8b_100steps_8GPU.yaml
```

#### S07-FKL · Simple solution

从GSM8K的3,241题正确解答池中随机选择question/solution；池中solution均不超过256 tokens。

[配置文件](../configs/training/solution_ablation/s07_simple_fkl_qwen3_8b_100steps_8GPU.yaml)。Project=`TRA_v2`，Group=`Abalation_Solutions`。

```bash
bash scripts/start_train.sh configs/training/solution_ablation/s07_simple_fkl_qwen3_8b_100steps_8GPU.yaml
```
