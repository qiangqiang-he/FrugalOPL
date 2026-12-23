# Qwen3.5 No thinking TRA：43–45

三组均为八卡、同题 solution one-shot TRA，学生、特权教师和评测全部 No thinking。`n=0.1`、`loss alpha=0.1`、`clip_grad_norm=0.05`，沿用 100 steps、global batch 32 题×8 回复、训练上限 8192／评测上限 32768，初始及每 10 步 AMC23 → AIME24 Avg@16，每 10 步保存 LoRA。学习率 5e-6、LoRA r=64／alpha=128、dropout=0，Student top-512、支持集阈值 0.01。vLLM 保持 CUDA Graph，`enforce_eager=false`。

9B 的 Actor 显存比例设为 0.65，适配 80GB 上 Learner／优化器共卡常驻；其余沿用 Qwen3.5 模型配置，包括 16 GiB KV cache 和最大并发 8。该设置不改变全局 batch、采样数或算法参数。

| 编号 | 模型 | 八卡配置 | 文本 LoRA 层数 | 状态 |
| --- | --- | --- | ---: | --- |
| 43 | Qwen3.5-2B | [配置](../configs/training/tra/qwen3_5_2b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 186 | 待运行 |
| 44 | Qwen3.5-4B | [配置](../configs/training/tra/qwen3_5_4b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 248 | 待运行 |
| 45 | Qwen3.5-9B | [配置](../configs/training/tra/qwen3_5_9b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 248 | 待运行 |

## LoRA 层名与核验

Qwen3.5 使用混合 attention／DeltaNet 架构，包含视觉模块，原生加载器为 `AutoModelForMultimodalLM`。结构参考 [官方模型说明](https://huggingface.co/Qwen/Qwen3.5-9B) 与 [Transformers 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)。本项目在 `model.language_model.layers.*` 下使用精确正则，覆盖以下文本线性层：

- 常规 attention：`q_proj`、`k_proj`、`v_proj`、`o_proj`。
- DeltaNet 线性注意力：`in_proj_qkv`、`in_proj_z`、`in_proj_b`、`in_proj_a`、`out_proj`。
- MLP：`gate_proj`、`up_proj`、`down_proj`。

2B 包含 18 个线性注意力层、6 个常规 attention 层，共 `18×8 + 6×7 = 186` 个 LoRA 模块。4B／9B 分别包含 24 个线性注意力层、8 个常规 attention 层，各 `24×8 + 8×7 = 248` 个 LoRA 模块。视觉层、卷积、归一化和 lm_head 保持冻结。

对三个已有原生模型逐项核对完整 meta 模型的所有文本 Linear 层、PEFT 的实际 LoRA 模块、A/B 矩阵维度以及 safetensors 权重头中的真实权重形状：覆盖集合完全一致，没有漏掉上述线性层，也没有视觉模块被误匹配。9B 新增模型配置继承既有 Qwen3.5-4B 的相同架构目标表达式，模型路径和 group 单独指定。

## 八卡正式启动：无 tmux

先激活环境并设置 `FRUGALOPL_PYTHON="$(command -v python)"`、模型根目录 `FRUGALOPL_MODELS_ROOT` 及仓库外的 `FRUGALOPL_SWANLAB_ENV_FILE`，再按独立实验启动：

```bash
unset FRUGALOPL_TEACHER_MODEL_PATH
export FRUGALOPL_MODEL_PATH="${FRUGALOPL_MODELS_ROOT}/Qwen3.5-2B"
# 编号 43
bash scripts/start_train.sh --no-tmux configs/training/tra/qwen3_5_2b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml
```

```bash
unset FRUGALOPL_TEACHER_MODEL_PATH
export FRUGALOPL_MODEL_PATH="${FRUGALOPL_MODELS_ROOT}/Qwen3.5-4B"
# 编号 44
bash scripts/start_train.sh --no-tmux configs/training/tra/qwen3_5_4b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml
```

```bash
unset FRUGALOPL_TEACHER_MODEL_PATH
export FRUGALOPL_MODEL_PATH="${FRUGALOPL_MODELS_ROOT}/Qwen3.5-9B"
# 编号 45
bash scripts/start_train.sh --no-tmux configs/training/tra/qwen3_5_9b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml
```

SwanLab 使用私有项目 `Post_Training/TCPO`，group 为各模型名称，run name 含 `no-thinking`。配置中的路径和提示内容会原样上传。

## 本地验证与正式运行边界

完整原生架构的 LoRA 检查覆盖 2B／4B／9B。GPU 轻量验证使用 2B 作为相同算法流程的小模型，双卡通过 tmux，2 题×4 回复、2 次更新、训练／评测生成上限 256／128，正式八卡和完整长序列由用户部署。

```bash
bash scripts/start_train.sh --tmux tests/configs/qwen35_no_thinking/qwen3_5_2b.yaml
```

测试配置、原生层名报告及输出仅保留在本地 `tests/outputs/qwen35_no_thinking_20261130/`，不提交 GitHub。

三组均显式设置 `algorithm.enable_thinking: false`，学生生成、特权教师评分和定期评测共享该值；SwanLab 记录的模式为 `no-thinking`。编号 43–45 保持不变，配置及启动路径中的模式名同步改为 `no_thinking`。

2026-11-30 No thinking 修正版验证：155 项 WSL CPU 检查通过，覆盖三个模型的完整 LoRA 结构、权重形状、原生提示模板及 CPU 更新。2B 另完成双 RTX 4090 上两次实际更新及两轮短评测，实际审计学生／教师／评测三类提示均为 No thinking，186 个 LoRA 层全部更新，CUDA Graph、检查点热加载和评测预取屏障通过。4B、9B 本轮仅执行结构与 CPU 验证；正式八卡三组均待运行。测试离线记录，临时检查点已清理，双卡已释放。
