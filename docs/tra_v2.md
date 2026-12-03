# TRA_v2：固定初始学生的对数射线

算法名称为 `tra_v2`，插件为 `TRAV2Plugin`。训练与评估统一记录到 SwanLab `qhe/TRA_v2`；`run.group` 按模型区分，实验名称同时包含编号与 Thinking 模式。GitHub 分支为 `TCPO_v1`。

## 目标与三个超参

在当前学生生成的每个回复前缀上，关闭 LoRA，用普通上下文计算初始 base 分布 $p_0$，用同题标准解答的 conversation self-shot 上下文计算教师分布 $q$。两者参数始终冻结。当前学生的概率不参与目标构造。

$$
d_i=\operatorname{clip}(\log p_{0,i}-\log q_i,-C,C),\qquad
a_t=A\ln(1+t/\tau),\qquad
u_{t,i}=\frac{p_{0,i}\exp(a_t d_i)}{\sum_jp_{0,j}\exp(a_t d_j)}.
$$

$$
\mathcal L=\mathrm{KL}(\operatorname{stopgrad}(u_t)\Vert p_\theta).
$$

| YAML 参数 | 含义 | 默认值 |
|---|---|---:|
| `algorithm.tra_v2_clip` | 直接裁剪 log 概率差的绝对值 $C$，不是 $\log C$ | 4 |
| `algorithm.tra_v2_gain` | 对数推进强度 $A$ | 20 |
| `algorithm.tra_v2_tau` | 时间尺度 $\tau$ | 100 |

Thinking 配置仅将 $A$ 改为 5。$t$ 是已执行的逻辑优化步：第 1 步使用 $A\ln(1+1/\tau)$，第 200 步使用 $A\ln(1+200/\tau)$。恢复训练接续原步数，并核对超参和 Thinking 模式；评估不会推进时钟。

三个参数均为正有限数。可在任一编号配置的 `algorithm` 下分别覆盖 `tra_v2_clip`、`tra_v2_gain`、`tra_v2_tau`；共同默认值位于 `configs/common/tra_v2_8GPU.yaml`。

实现沿用研究原型的 base/teacher 各 top256 并集：$p_0,q$ 在这个固定来源的支持集内归一化。目标保留 base 在支持集上的总质量，集合外聚合为 OTHER 桶并保留 base 总质量，优化完整的“选中 token + OTHER”Forward KL。支持集、比较方向、OTHER 质量均不依赖当前学生。

本版**没有概率 epsilon、概率 floor 或双方低概率豁免**，直接从 logits 的 log-softmax 计算概率差，避免先取 exp 再 log 的下溢。所有回复使用相同目标，没有 EOS 专项处理，也不按答对、答错或截断分流。截断在评估时计错。

这与旧研究原型的 `log(16)` 裁剪和 `1e-5` floor 不完全相同；旧的 160 步曲线不能当作本版六组正式实验的结果。推进坐标增长也不保证回复长度单调或精确满足截断率。

## 六份正式配置

共同要求：8 × 80 GB、LoRA rank64/alpha128、学习率 **2e-5**、constant scheduler、梯度裁剪 0.1、训练 200 步。全局 batch 为 **32 题 × 8 回复 = 256 条**。训练 temperature=1、top_p=1；基础模型冻结，仅更新 LoRA。

Actor 与 Learner 在 GPU 0–7 **逐卡共卡、分时执行**；一个 batch 在途，禁用 Actor/Learner 重叠和评估期间训练预取。所有 Actor rollout 完成后，交给 8-rank Learner 优化并发布 adapter，然后再 rollout。CUDA Graph 开启，`enforce_eager:false`。

| 编号 | 模型 | 模式 | $A$ | 训练回复上限 | 配置 |
|---:|---|---|---:|---:|---|
| 1 | Qwen3-1.7B | No thinking | 20 | 8192 | [01](../configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml) |
| 2 | Qwen3-4B | No thinking | 20 | 8192 | [02](../configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml) |
| 3 | Qwen3-8B | No thinking | 20 | 8192 | [03](../configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml) |
| 4 | Qwen3-1.7B | Thinking | 5 | 16384 | [04](../configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml) |
| 5 | Qwen3-4B | Thinking | 5 | 16384 | [05](../configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml) |
| 6 | Qwen3-8B | Thinking | 5 | 16384 | [06](../configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml) |

训练集为 `data/openthoughts_math30k.json`。普通和特权上下文的 prompt 预算均为 8192；Learner 总序列预算分别为 16384、24576。Actor 总上下文预算为 40960，足够容纳 8192 prompt + 32768 评估回复。

初始及每 10 步，按顺序完整评估 AMC23（40题）、AIME24（30题），均为 **Avg@16**，回复上限 **32768**，temperature=0.6、top_p=0.95。每个评估请求至多 64 条 rollout，保留逐样本回复、平均长度与截断率。评估模式与本组训练模式相同。定期完整检查点仅保留最新一份，评估 adapter 按现有框架保留。

## 启动命令

使用服务器上已有的模型；启动脚本支持 `FRUGALOPL_MODEL_PATH` 覆盖路径。凭据仅从仓库外的文件加载：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-1.7B
# 可选：export FRUGALOPL_PYTHON=/your/env/bin/python
```

按编号选一组执行，启动脚本默认 tmux 托管。2、5 使用已有 Qwen3-4B 路径，3、6 使用已有 Qwen3-8B 路径。

```bash
# 1
bash scripts/start_train.sh configs/training/tra_v2/01_qwen3_1p7b_no_thinking_200steps_8GPU.yaml
# 2
bash scripts/start_train.sh configs/training/tra_v2/02_qwen3_4b_no_thinking_200steps_8GPU.yaml
# 3
bash scripts/start_train.sh configs/training/tra_v2/03_qwen3_8b_no_thinking_200steps_8GPU.yaml
# 4
bash scripts/start_train.sh configs/training/tra_v2/04_qwen3_1p7b_thinking_200steps_8GPU.yaml
# 5
bash scripts/start_train.sh configs/training/tra_v2/05_qwen3_4b_thinking_200steps_8GPU.yaml
# 6
bash scripts/start_train.sh configs/training/tra_v2/06_qwen3_8b_thinking_200steps_8GPU.yaml
```

## 验证记录

验证日期：2026-12-03（北京时间）。**CPU 与双卡共卡验证均已通过。**

- 本机 Ubuntu CPU：8 组检查通过，覆盖精确目标公式、直接 C 裁剪、无概率 floor、低概率与数值下溢、S+OTHER Forward KL、当前学生之外的参数无梯度、真实微型 Qwen3 LoRA 更新与 adapter 重载、六份正式配置、200 步进度及断点状态兼容性。基础参数保持不变。
- 已部署的 Qwen3-1.7B、4B、8B：读取本地模型元数据、权重形状与 tokenizer，确认两种聊天模式、40960 上下文及全部七类 LoRA 目标层。rank64 可训练参数分别为 69,730,304、132,120,576、174,587,904；此项未加载模型权重或下载模型。

| 双卡实测 | 模型 | 训练回复预算 | 评估回复预算 | 正常完成 | 结果 |
|---|---|---:|---:|---|---|
| No thinking | Qwen3-1.7B | 128 | **32768** | 2 步，随后完整恢复到 3 步 | [SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/rx92hg5j/chart) |
| Thinking | Qwen3-1.7B | 256 | 512 | 2 步 | [SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/kp1b6hyc/chart) |

双卡验证每步为 3 题 × 3 回复，共 9 条，覆盖两 rank 分配不均的尾批。Actor/Learner 同用 GPU 0、1，单 batch 同步交接；两模式均完成真实 rollout、Learner 优化、LoRA 发布和 Actor 加载，以及初始/每步 AMC23、AIME24 小样本评估。每个数据集取 2 题、每题 1 回复，评估请求上限仍为 64。正式配置的 Avg@16 与完整数据集设置已在 CPU 展开检查中核对。

审计确认两组各有 392 个有限 LoRA 张量，196 个 B 矩阵均非零；完整 optimizer/RNG/算法状态有效，学习率均为 2e-5；No thinking 恢复后的策略版本为 3，Thinking 为 2，$a_t$ 均与对应步数一致。实际 CUDA Graph 捕获成功，Actor 睡眠与重新唤醒正常，两组退出码均为 0。SwanLab 最终状态及训练/评估指标均通过 API 核对。

双卡实测使用与正式配置相同的算法源码和启动脚本，缩小了 batch 和生成长度；**尚未在八卡 H800 上实测，也未在双卡上验证完整 16K 训练峰值或完成六组 200 步正式实验。** 八卡完整预算下的峰值显存、通信与吞吐由目标环境确认。

远端验证目录：`/root/projects/FrugalOPL-tra-v2-20261203`。原始日志、回复、LoRA 和恢复状态保留远端；本机仅保留派生审计结论。`tests/` 下的验证脚本、配置和产物均不提交 GitHub。
