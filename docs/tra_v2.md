# TRA_v2 实验启动清单

全部实验均为 **200 steps、学习率 2e-5、LoRA rank64/alpha128**，全局 batch 为 **32 题 × 8 回复**。实验 1–6、8–13 使用八卡共卡，实验 7 使用双卡共卡。

初始及每 **10 steps** 评估一次 **AMC23、AIME24**，均为 **Avg@16**。实验 1–6、10–13 使用 32K 回复预算；实验 7–9 的训练和评估均按原生 **4K 总上下文（prompt + 回复）**运行。SwanLab Project 为 **TRA_v2**，按模型分组。

共同超参：`tra_v2_clip: 4`、`tra_v2_tau: 100`、**`tra_v2_gain: 20`（全部配置统一）**。

| 编号 | 模型 | 模式 | GPU | gain | 训练预算 | 评估预算 | 状态 |
|---:|---|---|---:|---:|---|---|---|
| [1](#1-qwen3-17b--no-thinking) | Qwen3-1.7B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |
| [2](#2-qwen3-4b--no-thinking) | Qwen3-4B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |
| [3](#3-qwen3-8b--no-thinking) | Qwen3-8B | No thinking | 8 | 20 | 回复 8K | 回复 32K | 已配置 |
| [4](#4-qwen3-17b--thinking) | Qwen3-1.7B | Thinking | 8 | 20 | 回复 16K | 回复 32K | 已配置 |
| [5](#5-qwen3-4b--thinking) | Qwen3-4B | Thinking | 8 | 20 | 回复 16K | 回复 32K | 已配置 |
| [6](#6-qwen3-8b--thinking) | Qwen3-8B | Thinking | 8 | 20 | 回复 16K | 回复 32K | 已配置 |
| [7](#7-qwen25-math-15b-instruct--双卡--原生-4k) | **Qwen2.5-Math-1.5B-Instruct** | No thinking | **2** | **20** | 总上下文 4K | 总上下文 4K | **[已暂停：66/200步](https://swanlab.cn/@qhe/TRA_v2/runs/oawxyvvt/chart)** |
| [8](#8-qwen25-math-15b-instruct--八卡--gain20) | Qwen2.5-Math-1.5B-Instruct | No thinking | 8 | 20 | 总上下文 4K | 总上下文 4K | 待运行 |
| [9](#9-qwen25-math-7b-instruct--八卡--gain20) | Qwen2.5-Math-7B-Instruct | No thinking | 8 | 20 | 总上下文 4K | 总上下文 4K | 待运行 |
| [10](#10-qwen3-4b-instruct-2507--no-thinking) | Qwen3-4B-Instruct-2507 | No thinking | 8 | 20 | 回复 8K | 回复 32K | 待运行 |
| [11](#11-deepseek-r1-distill-qwen-15b--原生推理) | DeepSeek-R1-Distill-Qwen-1.5B | 原生 R1 推理 | 8 | 20 | 回复 8K | 回复 32K | 单卡通过；八卡待运行 |
| [12](#12-deepseek-r1-distill-qwen-7b--原生推理) | DeepSeek-R1-Distill-Qwen-7B | 原生 R1 推理 | 8 | 20 | 回复 8K | 回复 32K | 单卡通过；八卡待运行 |
| [13](#13-olmo-3-7b-instruct) | Olmo-3-7B-Instruct | 原生 Instruct | 8 | 20 | 回复 8K | 回复 32K | 单卡通过；八卡待运行 |

命令均在仓库根目录执行。先设置一次仓库外的凭据文件路径：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

每组命令中的 `/your/existing/models/` 替换为服务器上已有模型的目录。

## 1. Qwen3-1.7B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml
```

## 2. Qwen3-4B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml
```

## 3. Qwen3-8B · No thinking

训练回复预算 **8K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml
```

## 4. Qwen3-1.7B · Thinking

训练回复预算 **16K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
```

## 5. Qwen3-4B · Thinking

训练回复预算 **16K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
```

## 6. Qwen3-8B · Thinking

训练回复预算 **16K**；`tra_v2_gain: 20`。[配置文件](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

## 7. Qwen2.5-Math-1.5B-Instruct · 双卡 · 原生 4K

`tra_v2_gain: 20`。训练和评估的 **prompt + 回复总长度不超过 4096**，按每题实际 prompt 计算回复上限；训练还会为教师示例预留空间，不做上下文扩展。[配置文件](../configs/training/tra_v2/07_qwen25_math_1p5b_native4k_gain20_200steps_2GPU.yaml)

**双卡实验已按用户要求暂停（2026-12-04）**：[SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/oawxyvvt/chart)。完成66/200步，最新完整评估为第60步；第66步LoRA、优化器和随机数恢复状态已核验保留，训练进程已退出、双卡显存已释放。第1–50步使用gain=5，第51–66步使用gain=20，优化器、步数和数据游标连续。下方正式命令用于从头运行全程gain=20。

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-1.5B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/07_qwen25_math_1p5b_native4k_gain20_200steps_2GPU.yaml
```

## 8. Qwen2.5-Math-1.5B-Instruct · 八卡 · gain=20

`tra_v2_gain: 20`；训练和评估均为 **4K 总上下文**，其他训练与评估参数沿用实验 7；Actor/Learner 共用全部 8 张 GPU，同步交接。[配置文件](../configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain20_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-1.5B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/08_qwen25_math_1p5b_native4k_gain20_200steps_8GPU.yaml
```

## 9. Qwen2.5-Math-7B-Instruct · 八卡 · gain=20

`tra_v2_gain: 20`；训练和评估均为 **4K 总上下文**，其他训练与评估参数沿用实验 7；Actor/Learner 共用全部 8 张 GPU，同步交接。[配置文件](../configs/training/tra_v2/09_qwen25_math_7b_native4k_gain20_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen2.5-Math-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/09_qwen25_math_7b_native4k_gain20_200steps_8GPU.yaml
```

## 10. Qwen3-4B-Instruct-2507 · No thinking

训练回复预算 **8K**，评估回复预算 **32K**；`tra_v2_gain: 20`。Actor/Learner 共用全部 8 张 GPU，同步交接。[配置文件](../configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B-Instruct-2507
bash scripts/start_train.sh configs/training/tra_v2/10_qwen3_4b_instruct_2507_no_thinking_200steps_8GPU.yaml
```

## 11. DeepSeek-R1-Distill-Qwen-1.5B · 原生推理

训练回复预算 **8K**，评估回复预算 **32K**；`tra_v2_gain: 20`，使用原生 R1 聊天模板。[配置文件](../configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-1.5B
bash scripts/start_train.sh configs/training/tra_v2/11_deepseek_r1_distill_qwen_1p5b_native_200steps_8GPU.yaml
```

## 12. DeepSeek-R1-Distill-Qwen-7B · 原生推理

训练回复预算 **8K**，评估回复预算 **32K**；`tra_v2_gain: 20`，使用原生 R1 聊天模板。[配置文件](../configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/DeepSeek-R1-Distill-Qwen-7B
bash scripts/start_train.sh configs/training/tra_v2/12_deepseek_r1_distill_qwen_7b_native_200steps_8GPU.yaml
```

## 13. Olmo-3-7B-Instruct

训练回复预算 **8K**，评估回复预算 **32K**；`tra_v2_gain: 20`，使用原生 Instruct 聊天模板。[配置文件](../configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_train.sh configs/training/tra_v2/13_olmo3_7b_instruct_200steps_8GPU.yaml
```

[算法与验证记录](tra_v2_method.md)
