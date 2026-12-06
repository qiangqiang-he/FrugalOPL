# TRA_v2 八卡实验启动清单

按下表优先级运行，共 **15 组8卡H800配置**。全部采用 **Actor/Learner逐卡共卡、同步训练、单batch在途**；每组 **200 steps、学习率2e-5、LoRA rank64/alpha128、全局32题×8回复**。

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
