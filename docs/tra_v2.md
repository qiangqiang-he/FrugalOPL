# TRA_v2 实验启动清单

以下 6 组实验均使用 **8 卡共卡、200 steps、学习率 2e-5、LoRA rank64/alpha128**，全局 batch 为 **32 题 × 8 回复**。

初始及每 **10 steps** 评估一次 **AMC23、AIME24**，均为 **Avg@16、32K 回复预算**。SwanLab Project 为 **TRA_v2**，按模型分组。

共同超参：`tra_v2_clip: 4`、`tra_v2_tau: 100`。推进强度 `tra_v2_gain` 在各实验下列出。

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

训练回复预算 **16K**；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
```

## 5. Qwen3-4B · Thinking

训练回复预算 **16K**；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-4B
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
```

## 6. Qwen3-8B · Thinking

训练回复预算 **16K**；`tra_v2_gain: 5`。[配置文件](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

[算法与验证记录](tra_v2_method.md)
