# FKL、Clip-OPSD、TRA、standard_OPSD、standard_FKL：Qwen3／Qwen3.5 训练配置

三种算法正式命名为 **FKL**、**Clip-OPSD** 和 **Teacher reverse align（TRA）**。新配置、插件、训练状态和 SwanLab 指标使用这些名称；旧 TCA 入口继续兼容已有运行和检查点。

所有新实验记录到私有项目 [Post_Training/TCPO](https://swanlab.cn/@Post_Training/TCPO)。`run.group` 使用模型名；`run.name` 包含算法、模型、thinking 模式、训练步数和 GPU 数。

[基础实验及 TRA 特权对照启动命令、SwanLab 隐私边界及 TRA 指数参数](teacher_alignment_launch_commands.md)。当前优先级与连续实验编号见 [实验优先级与启动清单](实验优先级与启动清单.md)。

FKL、Clip-OPSD 和 TRA 的基础配置共用同一冻结基础 Teacher：关闭 Teacher 的 LoRA，并将该题解答作为已完成的 assistant 示例，再重复 Student 的问题。新增 standard_OPSD 使用同一冻结基础 Teacher，但采用单轮题目＋solution＋transition，题目只出现一次。

| 算法 | GPU 数 | 目标 |
| --- | ---: | --- |
| FKL | Qwen3-4B / 8B：8；其余：4 | 最小化普通 Forward KL：`KL(q || p)`，无 CLIP |
| Clip-OPSD | Qwen3-4B / 8B：8；其余：4 | 对每个词表项的 `q_i log(q_i / p_i)` 做上界截断，epsilon=`1e-7` |
| TRA | 8 | 拟合停止梯度的 `r ∝ p × (p/q)^n × 1[p ≥ 0.01 p_max]`；损失为 `alpha × KL(r || p)`，默认 `n=1`、`alpha=1` |
| standard_OPSD | Qwen3-1.7B：4；4B／8B：8 | 单轮 reference solution 上下文；1.7B／4B epsilon=`1e-6`，8B epsilon=`1e-7` |
| standard_FKL | 8 | 与 standard_OPSD 相同的单轮 reference solution 上下文；普通 Forward KL，无 CLIP |

上述算法默认在 Student 每个位置选择的 top-512 上，将 Student/Teacher 分布分别归一化后构造损失，按原有 token 方式归约。训练记录的 Student/Teacher 熵也在该支持集上计算。TRA 的 `tra_plausible_fraction` 默认 `0.01`，`tra_ratio_power` 对应指数 `n`、默认 `1.0`。

| 设置 | 默认值 |
| --- | --- |
| 总更新数 | 100 |
| 全局 batch | 32 个问题 × 每题 8 个回复，共 256 条 |
| 训练最大生成长度 | 8192 |
| 训练采样 | temperature=1.0，top-p=1.0 |
| 评测 | 初始及每 10 步，AMC23 完成后再 AIME24，Avg@16 |
| 评测最大生成长度 | 32768 |
| 评测采样 | temperature=0.6，top-p=0.95 |
| 评测请求批次 | 64 个回复，同题回复分散至各 Actor |
| LoRA | r=64，alpha=128 |
| 学习率 | 5e-6 |
| 检查点 | 初始及每 10 步保存，另外保留滚动恢复状态和评测 LoRA 快照 |
| 运行方式 | 每卡 Actor/Learner 交接；评测末尾预取下一训练 batch，全部评测完成后才开放 Learner |
| vLLM | CUDA Graph 开启，enforce_eager=false |

当前三个 Qwen3 模型均使用 No thinking，LoRA 作用于文本注意力及 MLP 的七类投影层。

## 九组主实验配置

| 模型 / SwanLab group | FKL · 4/8 GPU | Clip-OPSD · 4/8 GPU | TRA · 8 GPU |
| --- | --- | --- | --- |
| Qwen3-1.7B | [配置](../configs/training/fkl/qwen3_1p7b_100steps_4GPU.yaml) | [配置](../configs/training/clip_opsd/qwen3_1p7b_100steps_4GPU.yaml) | [配置](../configs/training/tra/qwen3_1p7b_100steps_8GPU.yaml) |
| Qwen3-4B | [8 卡配置](../configs/training/fkl/qwen3_4b_100steps_8GPU.yaml) | [8 卡配置](../configs/training/clip_opsd/qwen3_4b_100steps_8GPU.yaml) | [配置](../configs/training/tra/qwen3_4b_100steps_8GPU.yaml) |
| Qwen3-8B | [8 卡配置](../configs/training/fkl/qwen3_8b_100steps_8GPU.yaml) | [8 卡配置](../configs/training/clip_opsd/qwen3_8b_100steps_8GPU.yaml) | [配置](../configs/training/tra/qwen3_8b_100steps_8GPU.yaml) |

例如：`FKL_Qwen3-4B_no-thinking_100steps_8gpus`、`Clip-OPSD_Qwen3-8B_no-thinking_100steps_8gpus`。

Qwen3-1.7B 的基础 TRA 现明确命名为 `tra_self_shot`，现有配置路径保留。另有两份八卡特权对照：[tra_random_shot](../configs/training/tra_random_shot/qwen3_1p7b_100steps_8GPU.yaml)、[tra_true_answer](../configs/training/tra_true_answer/qwen3_1p7b_100steps_8GPU.yaml)。三者优化相同目标，只改变冻结 Teacher 的特权上下文。

Qwen3-4B、Qwen3-8B 的同题 solution TRA 和 Clip-OPSD 已于 2026-11-26 由用户确认完成。新增两份八卡 TRA 不匹配 solution one-shot 配置：[Qwen3-4B](../configs/training/tra_mismatch_solution/qwen3_4b_100steps_8GPU.yaml)、[Qwen3-8B](../configs/training/tra_mismatch_solution/qwen3_8b_100steps_8GPU.yaml)。示例从训练集中严格排除当前题后随机抽取，保留示例题与其 solution 的配对，其他训练及评测超参数与原 TRA 一致。

三份同题 solution TRA 指数对照均为 n=0.2；Qwen3-1.7B 使用四卡，Qwen3-4B、Qwen3-8B 使用八卡，其余参数沿用对应模型的 n=1 配置：

| 模型 | n=0.2 配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [4 卡配置](../configs/training/tra/qwen3_1p7b_n0p2_100steps_4GPU.yaml) | 17／待重启 |
| Qwen3-4B | [8 卡配置](../configs/training/tra/qwen3_4b_n0p2_100steps_8GPU.yaml) | 18 |
| Qwen3-8B | [8 卡配置](../configs/training/tra/qwen3_8b_n0p2_100steps_8GPU.yaml) | 19 |

Qwen3-1.7B 另增加 n=0.1、n=0.3 两份八卡同题 solution one-shot 配置；除卡数和指数外，训练参数与编号 17 的 n=0.2 配置一致：

| 指数 | 八卡配置 | 清单编号／状态 |
| --- | --- | --- |
| n=0.1 | [配置](../configs/training/tra/qwen3_1p7b_n0p1_100steps_8GPU.yaml) | 22／待运行 |
| n=0.3 | [配置](../configs/training/tra/qwen3_1p7b_n0p3_100steps_8GPU.yaml) | 23／待运行 |

Qwen3-4B、8B 各补齐 n=0.1 八卡配置；既有 n=0.2 配置继续使用：

| 模型 | n=0.1 八卡配置／编号 | n=0.2 八卡配置／编号 |
| --- | --- | --- |
| Qwen3-4B | [配置](../configs/training/tra/qwen3_4b_n0p1_100steps_8GPU.yaml)／30 | [已有配置](../configs/training/tra/qwen3_4b_n0p2_100steps_8GPU.yaml)／18 |
| Qwen3-8B | [配置](../configs/training/tra/qwen3_8b_n0p1_100steps_8GPU.yaml)／31 | [已有配置](../configs/training/tra/qwen3_8b_n0p2_100steps_8GPU.yaml)／19 |

三个模型均新增 n=0.05 的八卡同题 solution TRA 配置，其他参数沿用既有 TRA：

| 模型 | n=0.05 八卡配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [配置](../configs/training/tra/qwen3_1p7b_n0p05_100steps_8GPU.yaml) | 32／待运行 |
| Qwen3-4B | [配置](../configs/training/tra/qwen3_4b_n0p05_100steps_8GPU.yaml) | 33／待运行 |
| Qwen3-8B | [配置](../configs/training/tra/qwen3_8b_n0p05_100steps_8GPU.yaml) | 34／待运行 |

三个模型各新增一份八卡 TRA 损失缩放配置，alpha=0.5、n=0.1，其他参数沿用对应 n=0.1 的配置；详见 [参数与验证说明](tra_loss_alpha.md)。

| 模型 | alpha=0.5、n=0.1 八卡配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [配置](../configs/training/tra/qwen3_1p7b_n0p1_alpha0p5_100steps_8GPU.yaml) | 35／待运行 |
| Qwen3-4B | [配置](../configs/training/tra/qwen3_4b_n0p1_alpha0p5_100steps_8GPU.yaml) | 36／待运行 |
| Qwen3-8B | [配置](../configs/training/tra/qwen3_8b_n0p1_alpha0p5_100steps_8GPU.yaml) | 37／待运行 |

新增 Qwen3-1.7B 的两组四卡空答案对照，均为 No thinking、n=1、100 steps、batch 16×8、训练 8192／评测 32768、Avg@16：

| 实验 | 配置 | 清单编号／状态 |
| --- | --- | --- |
| TRA-match-answer：提取不到自身答案时用 `""` | [4 卡配置](../configs/training/tra_match_answer/qwen3_1p7b_empty_fallback_100steps_4GPU.yaml) | 20／待运行 |
| TRA-mismatch-answer：无可用不匹配答案时用 `""` | [4 卡配置](../configs/training/tra_mismatch_answer/qwen3_1p7b_empty_fallback_100steps_4GPU.yaml) | 21／待运行 |

新增 `standard_OPSD` 使用官方单轮 Teacher 上下文（题目一次＋solution＋transition），保留 CLIP、top-512；Qwen3-1.7B 为四卡、epsilon=1e-6，4B 为八卡、epsilon=1e-6，8B 为八卡、epsilon=1e-7。其他训练／评测设置沿用上述协议。详见 [实现与验证说明](standard_opsd.md)。

| 模型 | standard_OPSD 配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [4 卡配置](../configs/training/standard_opsd/qwen3_1p7b_100steps_4GPU.yaml) | 24／待运行 |
| Qwen3-4B | [8 卡配置](../configs/training/standard_opsd/qwen3_4b_100steps_8GPU.yaml) | 25／待运行 |
| Qwen3-8B | [8 卡配置](../configs/training/standard_opsd/qwen3_8b_100steps_8GPU.yaml) | 26／待运行 |

新增 `standard_FKL` 与 standard_OPSD 使用完全相同的单轮 solution 特权，关闭 CLIP；三组均为八卡，其他训练／评测设置相同。详见 [实现、编号与启动命令](standard_fkl.md)。

| 模型 | standard_FKL 配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [8 卡配置](../configs/training/standard_fkl/qwen3_1p7b_100steps_8GPU.yaml) | 27／待运行 |
| Qwen3-4B | [8 卡配置](../configs/training/standard_fkl/qwen3_4b_100steps_8GPU.yaml) | 28／待运行 |
| Qwen3-8B | [8 卡配置](../configs/training/standard_fkl/qwen3_8b_100steps_8GPU.yaml) | 29／待运行 |

新增外部冻结教师的两组八卡共卡训练，学生均为 Qwen3-1.7B，教师均为 Qwen3-4B-Instruct-2507，双方 No thinking、无 CLIP FKL。100 steps、batch 32×8、训练 8192／评测 32768、初始及每 10 步 AMC23／AIME24 Avg@16；其余沿用既有 FKL。每张 GPU 部署教师和学生，只训练学生 LoRA。详见 [独立教师实现与启动说明](external_teacher_fkl.md)。

| 教师上下文 | 八卡配置 | 清单编号／状态 |
| --- | --- | --- |
| 仅当前题目，无特权 | [FKL_external](../configs/training/external_fkl/qwen3_1p7b_teacher_qwen3_4b_2507_100steps_8GPU.yaml) | 38／待运行 |
| 同题 solution one-shot | [OPD_external_self_shot](../configs/training/external_opd/qwen3_1p7b_teacher_qwen3_4b_2507_100steps_8GPU.yaml) | 39／待运行 |

2026-11-27：新增两组通过 227 项 WSL CPU 检查及各 2 次真实双卡更新、短评测；共卡教师保持冻结，196 个学生 LoRA 层均更新，CUDA Graph 和评测预取屏障通过。临时检查点已清理，双卡已释放；正式八卡实验待用户部署。

新增三组八卡 Thinking TRA，沿用同题 solution one-shot、n=0.1，设置 loss alpha=0.1、整体梯度裁剪 0.05。学生、特权教师和评测均为 Thinking，其他设置保持 100 steps、batch 32×8、训练 8192／评测 32768、AMC23 和 AIME24 Avg@16，LoRA r=64／alpha=128。

| 模型 | Thinking、alpha=0.1、grad clip=0.05 八卡配置 | 清单编号／状态 |
| --- | --- | --- |
| Qwen3-1.7B | [配置](../configs/training/tra/qwen3_1p7b_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 40／待运行 |
| Qwen3-4B | [配置](../configs/training/tra/qwen3_4b_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 41／待运行 |
| Qwen3-8B | [配置](../configs/training/tra/qwen3_8b_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 42／待运行 |

验证：145 项 WSL CPU 检查通过；1.7B 完成原生 Thinking 的双卡 2 次实际更新及短评测，覆盖三种提示角色、196 个 LoRA 层、CUDA Graph 和预取屏障。4B、8B 完成配置与 CPU 链路检查。正式八卡三组均待运行；临时检查点已清理，双卡已释放。

新增 Qwen3.5 No thinking TRA，沿用 n=0.1、loss alpha=0.1、clip_grad_norm=0.05，学生／特权教师／评测均 No thinking。其他训练与评测设置保持不变，全部为八卡。LoRA 层名、原生模型形状与覆盖验证见 [详细说明](qwen35_no_thinking_tra.md)。

| 模型 | No thinking TRA 八卡配置 | 文本 LoRA 层数 | 清单编号／状态 |
| --- | --- | ---: | --- |
| Qwen3.5-2B | [配置](../configs/training/tra/qwen3_5_2b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 186 | 43／待运行 |
| Qwen3.5-4B | [配置](../configs/training/tra/qwen3_5_4b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 248 | 44／待运行 |
| Qwen3.5-9B | [配置](../configs/training/tra/qwen3_5_9b_no_thinking_n0p1_alpha0p1_100steps_8GPU.yaml) | 248 | 45／待运行 |

155 项 WSL CPU 检查通过，三模型的完整原生 LoRA 覆盖和实际权重形状均一致；2B 完成双卡两次实际更新及短评测，186 个 LoRA 层全部更新。4B、9B 完成原生结构与 CPU 优化检查，本次未启动新的 GPU 训练。测试检查点已清理，双卡已释放；正式八卡三组均待运行。

## 正式服务器启动：无 tmux

先激活训练环境。模型路径通过环境变量覆盖 YAML 的 Hugging Face 名称；SwanLab 凭据文件位于仓库外。

```bash
export FRUGALOPL_PYTHON="$(command -v python)"
export FRUGALOPL_MODEL_PATH="/path/to/Qwen3-1.7B"
export FRUGALOPL_SWANLAB_ENV_FILE="/path/outside/repo/swanlab.env"

# 4 卡 FKL
bash scripts/start_train.sh --no-tmux configs/training/fkl/qwen3_1p7b_100steps_4GPU.yaml

# 4 卡 Clip-OPSD（单独启动的任务）
bash scripts/start_train.sh --no-tmux configs/training/clip_opsd/qwen3_1p7b_100steps_4GPU.yaml

# 8 卡 TRA（单独启动的任务）
bash scripts/start_train.sh --no-tmux configs/training/tra/qwen3_1p7b_100steps_8GPU.yaml
```

三个命令按服务器资源分别启动。脚本前台直接执行 Python，由服务器调度系统管理。

## 双卡验证：使用 tmux

本工作区保留 24 份 `tests/configs/teacher_alignment/` 轻量配置，每份继承对应正式配置，仅缩小到双卡、2 题 × 4 回复、2 次更新、训练生成上限 256。每次更新后，以每数据集 1 题、Avg@2、生成上限 128 检查 AMC23 → AIME24 评测、LoRA 热加载、数据预取和指标上传。

```bash
bash scripts/start_train.sh --tmux tests/configs/teacher_alignment/fkl_qwen3_1p7b.yaml
bash scripts/start_train.sh --tmux tests/configs/teacher_alignment/clip_opsd_qwen3_1p7b.yaml
bash scripts/start_train.sh --tmux tests/configs/teacher_alignment/tra_qwen3_1p7b.yaml
```

双卡大模型验证使用冻结基座 CPU/GPU 交接，正式 80GB 配置保留基座常驻。测试配置、代码、日志和结果仅保留在本地 `tests/`，不提交 GitHub。每组验证完毕清理临时适配器和检查点，基础模型保留。

## 验证记录

当前三个模型的基础算法已有双卡轻量验证记录，每组执行两次实际更新并检查评测、LoRA 热加载及各数据集截断率。证据保存在本地 `tests/outputs/teacher_alignment_matrix_20261125/` 和 `tests/outputs/stage1_priority_20261125/`。

新增两组不匹配 solution TRA 已通过 113 项 CPU 检查，覆盖严格排除同题、示例题与 solution 配对、跨 Worker 一致性、恢复检查及实际 CPU Learner 更新。本轮远程双卡不可用，未进行新的 GPU 实测；证据保存在本地 `tests/outputs/tra_mismatched_solution_20261126/`。

正式八卡训练由用户在服务器启动。
