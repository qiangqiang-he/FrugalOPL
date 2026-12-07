# TRA_v2 八卡实验启动清单

按下表优先级运行，共 **15 组8卡H800配置**。全部采用 **Actor/Learner逐卡共卡、同步训练、单batch在途**；每组 **200 steps、学习率2e-5、LoRA rank64/alpha128、全局32题×8回复**。

训练数据为过滤后的 **27,738题**，文件已添加数量后缀：`data/openthoughts_math_27K.json`。TRA_v2与standard-OPSD、FKL统一只加载这个主文件，并使用其中原始`solution`；`data/openthoughts_math_error_solutions_27K.json`单独保留，按五位字符串`idx`对应，供后续错误解答实验使用。两份文件内容与改名前完全一致；`27K`为数量简称，精确数量为27,738。详见[当前训练数据规范](error_solution_collection.md#8-27k文件命名与统一训练入口)。本次数据及配置修改仅保存在本地，尚未推送GitHub。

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

## 消融实验-solution

本节独立于前面的1–15正式实验，列出12组八卡消融配置。S01 correct沿用已有基线，本次不新增训练。

全部使用Qwen3-8B、No thinking，训练100步，训练回复上限4096 tokens、评估回复上限32768 tokens。全局32题×8回复，LoRA rank64/alpha128，八卡Actor/Learner逐卡共卡且同步运行；初始及每10步评估AMC23、AIME24 Avg@16。所有实验的Group统一为`Abalation_Solutions`。

6组TRA_v2的gain均显式设置为20，沿用学习率2e-5、clip=4、tau=100。standard-OPSD本身没有gain参数，6组均沿用学习率5e-6、clip=1e-7及原损失。

当前训练题与标准答案保持不变，只更换教师参考。standard-OPSD只拼接参考solution；TRA_v2使用配对的“参考question → solution → 当前question”one-shot。学生prompt仅包含当前题目。随机选择按训练batch确定，同一题各rollout及所有Worker共享此次选择，断点恢复可复现。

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
