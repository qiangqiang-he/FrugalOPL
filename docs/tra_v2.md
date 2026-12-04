# TRA_v2 八卡实验启动清单

以下按**运行优先级**排序，全部使用 **8 卡 H800、Actor/Learner 逐卡共卡、同步训练**。每组 **200 steps、学习率 2e-5、LoRA rank64/alpha128**，全局 batch 为 **32 题 × 8 回复**。

初始及每 **10 steps** 评估一次 **AMC23、AIME24**，均为 **Avg@16**，单次评估请求最多64条回复。优先级1–3使用 **12K训练回复 / 64K评估回复**；其余使用 **8K训练回复 / 32K评估回复**。SwanLab Project 为 **TRA_v2**，按模型分组。

共同超参：`tra_v2_clip: 4`、`tra_v2_tau: 100`、`tra_v2_gain: 20`。

Qwen3 Thinking与Qwen2.5-Math的YaRN在 `run.policy.hf_overrides` 定义一次，Actor、Learner及冻结base/teacher共用。Thinking总窗口72K、Learner序列上限20K；Math总窗口40K、Learner序列上限16K，均为prompt预留8K。

表格和章节编号表示启动优先级；配置文件名保留已验证的编号，各项启动命令见对应章节。

| 优先级 | 模型 | 模式 | GPU | gain | 训练预算 | 评估预算 | 状态 |
|---:|---|---|---:|---:|---|---|---|
| [1](#1-qwen3-17b--thinking) | Qwen3-1.7B | Thinking | 8 | 20 | 回复 12K | 回复 64K（YaRN） | 链路及长位置通过；八卡待运行 |
| [2](#2-qwen3-4b--thinking) | Qwen3-4B | Thinking | 8 | 20 | 回复 12K | 回复 64K（YaRN） | 链路及长位置通过；八卡待运行 |
| [3](#3-qwen3-8b--thinking) | Qwen3-8B | Thinking | 8 | 20 | 回复 12K | 回复 64K（YaRN） | 缩短上下文链路通过；64K待H800验证 |
| [4](#4-olmo-3-7b-instruct) | Olmo-3-7B-Instruct | 原生 Instruct | 8 | 20 | 回复 8K | 回复 32K | 验证通过；八卡待运行 |
| [5](#5-deepseek-r1-distill-qwen-7b--原生推理) | DeepSeek-R1-Distill-Qwen-7B | 原生 R1 推理 | 8 | 20 | 回复 8K | 回复 32K | 验证通过；八卡待运行 |
| [6](#6-qwen3-4b-instruct-2507--no-thinking) | Qwen3-4B-Instruct-2507 | No thinking | 8 | 20 | 回复 8K | 回复 32K | 待运行 |
| [7](#7-qwen25-math-7b-instruct) | Qwen2.5-Math-7B-Instruct | No thinking | 8 | 20 | 回复 8K | 回复 32K（YaRN） | 链路及长位置通过；八卡待运行 |
| [8](#8-qwen25-math-15b-instruct) | Qwen2.5-Math-1.5B-Instruct | No thinking | 8 | 20 | 回复 8K | 回复 32K（YaRN） | 链路及长位置通过；八卡待运行 |
| [9](#9-deepseek-r1-distill-qwen-15b--原生推理) | DeepSeek-R1-Distill-Qwen-1.5B | 原生 R1 推理 | 8 | 20 | 回复 8K | 回复 32K | 验证通过；八卡待运行 |
| [10](#10-qwen3-17b--no-thinking) | Qwen3-1.7B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |
| [11](#11-qwen3-4b--no-thinking) | Qwen3-4B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |
| [12](#12-qwen3-8b--no-thinking) | Qwen3-8B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |

命令均在仓库根目录执行。先设置一次仓库外的凭据文件路径：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

每组命令中的 `/your/existing/models/` 替换为服务器上已有模型的目录。

## 1. Qwen3-1.7B · Thinking

训练回复 **12K**，评估回复 **64K**；共享 YaRN `factor=2.25`，原始窗口32768，总窗口73728（72K，另含8K prompt）。`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
```

## 2. Qwen3-4B · Thinking

训练回复 **12K**，评估回复 **64K**；共享 YaRN 与优先级1相同。`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
```

## 3. Qwen3-8B · Thinking

训练回复 **12K**，评估回复 **64K**；共享 YaRN 与优先级1相同，Actor 显存比例0.70用于80GB H800共卡。`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

## 4. Olmo-3-7B-Instruct

训练回复预算 **8K**，评估回复预算 **32K**；Actor 总窗口 **40960**，保留模型自带的原生 64K/YaRN 配置。设置 `scheduler_reserve_full_isl: false`，允许分块预填充时逐块申请滑动窗口 KV 缓存。`tra_v2_gain: 20`，使用原生 Instruct 聊天模板。[配置文件](../configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml
```

## 5. DeepSeek-R1-Distill-Qwen-7B · 原生推理

训练回复预算 **8K**，评估回复预算 **32K**；Actor 总窗口 **40960**，保持模型原生 RoPE。`tra_v2_gain: 20`，使用原生 R1 聊天模板。[配置文件](../configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-7B
bash scripts/start_train.sh configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml
```

## 6. Qwen3-4B-Instruct-2507 · No thinking

训练回复预算 **8K**，评估回复预算 **32K**；`tra_v2_gain: 20`。Actor/Learner 共用全部 8 张 GPU，同步交接。[配置文件](../configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B-Instruct-2507
bash scripts/start_train.sh configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml
```

## 7. Qwen2.5-Math-7B-Instruct

训练回复 **8K**，评估回复 **32K**；`tra_v2_gain: 20`，共享 YaRN 与优先级8相同。[配置文件](../configs/training/tra_v2/09_qwen25_math_7b_train8k_eval32k_yarn_gain20_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/09_qwen25_math_7b_train8k_eval32k_yarn_gain20_200steps_8GPU.yaml
```

## 8. Qwen2.5-Math-1.5B-Instruct

训练回复 **8K**，评估回复 **32K**；`tra_v2_gain: 20`。共享 YaRN 使用 `factor=10`、原始窗口4096、`rope_theta=10000`，总窗口40960（40K，另含8K prompt）；Learner 序列上限16384，容纳教师 prompt 与完整训练回复。[配置文件](../configs/training/tra_v2/08_qwen25_math_1p5b_train8k_eval32k_yarn_gain20_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-1.5B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/08_qwen25_math_1p5b_train8k_eval32k_yarn_gain20_200steps_8GPU.yaml
```

## 9. DeepSeek-R1-Distill-Qwen-1.5B · 原生推理

训练回复预算 **8K**，评估回复预算 **32K**；Actor 总窗口 **40960**，为 prompt 留出 8K。原生位置编码窗口足够，不额外覆盖 RoPE。`tra_v2_gain: 20`，使用原生 R1 聊天模板。[配置文件](../configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-1.5B
bash scripts/start_train.sh configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml
```

## 10. Qwen3-1.7B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml
```

## 11. Qwen3-4B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml
```

## 12. Qwen3-8B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml
```

[算法与验证记录](tra_v2_method.md)
