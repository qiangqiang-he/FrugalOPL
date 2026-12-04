# TRA_v2 八卡实验启动清单

以下按**运行优先级**排序，全部使用 **8 卡 H800、Actor/Learner 逐卡共卡、同步训练**。每组 **200 steps、学习率 2e-5、LoRA rank64/alpha128**，全局 batch 为 **32 题 × 8 回复**。

初始及每 **10 steps** 评估 **AMC23、AIME24 Avg@16**，单次评估请求最多64条回复。Qwen3、DeepSeek与OLMo使用 **8K训练回复 / 32K评估回复**；Qwen2.5-Math恢复 **4096总上下文（prompt + 回复）**，训练和评估均按实际prompt扣除回复预算。

共同超参：`tra_v2_clip: 4`、`tra_v2_tau: 100`；**gain默认5，DeepSeek-R1-Distill两组为3**。SwanLab Project 为 **TRA_v2**，按模型分组。

**全部配置停用YaRN。** Qwen3、Qwen2.5-Math、DeepSeek直接加载模型的普通RoPE；OLMo通过共享的 `run.policy.hf_overrides.rope_parameters` 显式设置 `rope_type: default`、`rope_theta: 500000`，同时关闭Actor与Learner中的模型自带YaRN。Qwen3/DeepSeek/OLMo推理总窗口40K、Learner序列上限16K；Math均为4K。

表格和章节编号表示启动优先级；配置文件名保留配置编号。当前各组使用新的gain/位置编码运行名称，从头启动。

| 优先级 | 模型 | 模式 | GPU | gain | 训练预算 | 评估预算 | 状态 |
|---:|---|---|---:|---:|---|---|---|
| [1](#1-qwen3-17b--thinking) | Qwen3-1.7B | Thinking | 8 | 5 | 回复 8K | 回复 32K | 普通RoPE链路及32K长位置通过；八卡待运行 |
| [2](#2-qwen3-4b--thinking) | Qwen3-4B | Thinking | 8 | 5 | 回复 8K | 回复 32K | 普通RoPE链路及32K长位置通过；八卡待运行 |
| [3](#3-qwen3-8b--thinking) | Qwen3-8B | Thinking | 8 | 5 | 回复 8K | 回复 32K | 普通RoPE链路及32K长位置通过；八卡待运行 |
| [4](#4-olmo-3-7b-instruct) | Olmo-3-7B-Instruct | 原生 Instruct | 8 | 5 | 回复 8K | 回复 32K | 普通RoPE链路及32K长位置通过；八卡待运行 |
| [5](#5-deepseek-r1-distill-qwen-7b--原生推理) | DeepSeek-R1-Distill-Qwen-7B | 原生 R1 推理 | 8 | 3 | 回复 8K | 回复 32K | 原链路已验证；八卡待运行 |
| [6](#6-qwen3-4b-instruct-2507--no-thinking) | Qwen3-4B-Instruct-2507 | No thinking | 8 | 5 | 回复 8K | 回复 32K | 已配置；八卡待运行 |
| [7](#7-deepseek-r1-distill-qwen-15b--原生推理) | DeepSeek-R1-Distill-Qwen-1.5B | 原生 R1 推理 | 8 | 3 | 回复 8K | 回复 32K | 原链路已验证；八卡待运行 |
| [8](#8-qwen3-17b--no-thinking) | Qwen3-1.7B | No thinking | 8 | 5 | 回复 8K | 回复 32K | 原链路已验证；八卡待运行 |
| [9](#9-qwen3-4b--no-thinking) | Qwen3-4B | No thinking | 8 | 5 | 回复 8K | 回复 32K | 已配置；八卡待运行 |
| [10](#10-qwen3-8b--no-thinking) | Qwen3-8B | No thinking | 8 | 5 | 回复 8K | 回复 32K | 已配置；八卡待运行 |
| [11](#11-qwen25-math-7b-instruct) | Qwen2.5-Math-7B-Instruct | No thinking | 8 | 5 | 总上下文 4K | 总上下文 4K | 原生4K链路及边界通过；八卡待运行 |
| [12](#12-qwen25-math-15b-instruct) | Qwen2.5-Math-1.5B-Instruct | No thinking | 8 | 5 | 总上下文 4K | 总上下文 4K | 原生4K链路及边界通过；八卡待运行 |

命令均在仓库根目录执行。先设置一次仓库外的凭据文件路径：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

每组命令中的 `/your/existing/models/` 替换为服务器上已有模型的目录。

## 1. Qwen3-1.7B · Thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；推理总窗口40960，为prompt预留8K。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
```

## 2. Qwen3-4B · Thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
```

## 3. Qwen3-8B · Thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；Actor显存比例0.70用于80GB H800共卡。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

## 4. Olmo-3-7B-Instruct

训练回复 **8K**，评估回复 **32K**；关闭模型自带YaRN，Actor/Learner共享普通RoPE与原始theta=500000。保留滑动窗口分块KV申请设置 `scheduler_reserve_full_isl: false`。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml
```

## 5. DeepSeek-R1-Distill-Qwen-7B · 原生推理

训练回复 **8K**，评估回复 **32K**，推理总窗口40960，普通RoPE；使用原生R1聊天模板。`tra_v2_gain: 3`。[配置文件](../configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-7B
bash scripts/start_train.sh configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml
```

## 6. Qwen3-4B-Instruct-2507 · No thinking

训练回复 **8K**，评估回复 **32K**，模型普通RoPE；Actor/Learner共用全部8张GPU同步交接。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B-Instruct-2507
bash scripts/start_train.sh configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml
```

## 7. DeepSeek-R1-Distill-Qwen-1.5B · 原生推理

训练回复 **8K**，评估回复 **32K**，推理总窗口40960，普通RoPE；使用原生R1聊天模板。`tra_v2_gain: 3`。[配置文件](../configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-1.5B
bash scripts/start_train.sh configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml
```

## 8. Qwen3-1.7B · No thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml
```

## 9. Qwen3-4B · No thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml
```

## 10. Qwen3-8B · No thinking

训练回复 **8K**，评估回复 **32K**，普通RoPE；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml
```

## 11. Qwen2.5-Math-7B-Instruct

训练和评估均使用**原生4096总上下文**，普通RoPE。回复上限为4096减去实际prompt长度，训练也为完整教师prompt预留空间；截断计错。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/09_qwen25_math_7b_native4k_gain5_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/09_qwen25_math_7b_native4k_gain5_200steps_8GPU.yaml
```

## 12. Qwen2.5-Math-1.5B-Instruct

训练和评估均使用**原生4096总上下文**，普通RoPE，预算规则与优先级11相同。`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain5_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-1.5B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain5_200steps_8GPU.yaml
```

[算法与验证记录](tra_v2_method.md)
