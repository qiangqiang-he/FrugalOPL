# OPTS：Thinking 模型训练

本分支提供 `opts` 算法，以及 Qwen3-1.7B、Qwen3-4B、Qwen3-8B 和 Olmo-3-7B-Think 的八卡配置。
当前实验保留对数调度：`opts_gain: 20.0`、`opts_tau: 50.0`，每个模型训练 100 个优化步。

## 目标分布与损失

记初始冻结模型在普通上下文下的分布为 $p_0^t$，同一冻结模型在参考解上下文下的教师分布为 $q^t$。
学生 $p_\theta^t$ 只更新 LoRA，基础模型和教师保持冻结。
训练步数为 $k$，回复 token 位置为 $t$。忽略 clip 的简化表达为：

$$
p_{\mathrm{target},k}^{t}
=\operatorname{Normalize}\left[p_0^t\left(\frac{q^t}{p_0^t}\right)^{a_k}\right],
\qquad a_k=G\log\left(1+\frac{k}{\tau}\right).
$$

这是从初始模型朝教师移动并继续外推的方向。当前 $G=20,\tau=50$，第 100 步 $a_{100}=20\log3\approx21.972$。
该幅度不是回复长度的直接控制器，1000 tokens 是实验目标，不是配置保证。

实际计算使用基础模型和教师各自 Top-256 的并集 $S$，先将二者在 $S$ 内归一化。
对数比在乘幅度之前裁剪：

$$
r_{k}^{t}(v)=\operatorname{Normalize}_{v\in S}
\left[p_0^{t,S}(v)\exp\left(a_k\operatorname{clip}
\left(\log\frac{q^{t,S}(v)}{p_0^{t,S}(v)},-C,C\right)\right)\right],\quad C=4.
$$

令 $m_0^t=\sum_{v\in S}p_0^t(v)$，完整目标在选中 token 上为 $m_0^t r_k^t(v)$，
其余 token 合并为 OTHER，目标质量保持 $1-m_0^t$。
学生在 $S+\mathrm{OTHER}$ 上最小化 $D_{\mathrm{KL}}(p_{\mathrm{target},k}^t\Vert p_\theta^t)$，
对所有有效回复 token 求平均。目标不使用正确率奖励，不对 EOS 或低概率 token 设置特殊规则。

插件为 `OPTSPlugin`，`algorithm.algo_name: opts`，公开指标使用 `opts/opts_*` 命名空间。
它复用已验证的 signed-ray 计算后端。OPTS 检查点记录算法名、对数调度、参数及步数；
不接受 TRA_v2 检查点直接续训，也不接受改变 G、tau、方向或调度的续训。

## 八卡正式配置

| 编号 | 模型 | SwanLab Group | YAML |
|---|---|---|---|
| 01 | Qwen3-1.7B | Qwen3 | [01_qwen3_1p7b_thinking_100steps_8GPU.yaml](configs/training/opts/01_qwen3_1p7b_thinking_100steps_8GPU.yaml) |
| 02 | Qwen3-4B | Qwen3 | [02_qwen3_4b_thinking_100steps_8GPU.yaml](configs/training/opts/02_qwen3_4b_thinking_100steps_8GPU.yaml) |
| 03 | Qwen3-8B | Qwen3 | [03_qwen3_8b_thinking_100steps_8GPU.yaml](configs/training/opts/03_qwen3_8b_thinking_100steps_8GPU.yaml) |
| 04 | Olmo-3-7B-Think | OLMo3 | [04_olmo3_7b_think_100steps_8GPU.yaml](configs/training/opts/04_olmo3_7b_think_100steps_8GPU.yaml) |

编号按实验配置的新增顺序递增，后续从 `05` 开始；已分配编号不因新增或排序而重排、复用。
配置文件、`run.name` 和 Redis key prefix 使用同一个编号，例如实验 01 的名称以 `opts_01_` 开头。
新增模型或超参数变体时，复制已有配置并分配新编号，在新配置中覆盖参数。
历史验证记录保留原名；新启动任务使用带编号的实验名和输出目录。

共享设置见 [opts_8GPU.yaml](configs/common/opts_8GPU.yaml)：

- 8 × H800，按每卡 80 GB 准备；每卡一个 Actor 和一个 Learner，分时共卡。
- 同步训练，仅一个全局 batch 在途：rollout 完成 → Learner 优化 → 发布并加载 LoRA → 下一批。
- 每个全局 batch 为 32 个问题 × 每题 8 个回复，共 256 条 rollout。
- LoRA rank 64、alpha 128，基础模型冻结；学习率 `2e-5`，梯度裁剪 `0.1`。
- 训练：Thinking、最大回复 8192 tokens、temperature 1.0、top_p 1.0。
- 训练集：`data/openthoughts_math_27K.json`。
- 评估：初始 step 0，以及 step 10、20、…、100；AMC23 和 AIME24 均评估完整数据集。
- 每题 16 个回复，记录 Avg@16、Pass@16、平均回复长度及截断率。
- 评估最大回复 32768 tokens、temperature 0.6、top_p 0.95，单次 Actor rollout 最多 64 条。
- vLLM 使用 CUDA Graph，`enforce_eager: false`。Actor TP=1；Learner 使用 8 卡数据并行。
- SwanLab：公开项目 **[OPTS](https://swanlab.cn/@qhe/OPTS)**；Qwen3 模型归入 **Qwen3** Group，Olmo 模型归入 **OLMo3** Group。

## OLMo3 的原生 YaRN

正式模型为 [allenai/Olmo-3-7B-Think](https://huggingface.co/allenai/Olmo-3-7B-Think)。
其[官方配置](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/config.json)已经包含 YaRN，参数如下：

| 参数 | 值 |
|---|---:|
| 原始位置范围 | 8192 |
| `max_position_embeddings` | 65536 |
| YaRN `factor` | 8.0 |
| `rope_theta` | 500000 |
| `attention_factor` | 1.2079441541679836 |
| `beta_fast` / `beta_slow` | 32 / 1 |
| `sliding_window` | 4096 |

本配置复用 [olmo3_native_yarn.yaml](configs/common/olmo3_native_yarn.yaml)，保留原生 64K 位置编码设置。
实际 Actor 上下文预算为 40960，覆盖 8192 prompt + 32768 回复；Learner 的训练序列预算为 16384。

OLMo3 混合使用 sliding attention 与 full attention。当前 vLLM 0.19.1 的
[OLMo 实现](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/models/olmo2.py)
只在 full-attention 层应用 YaRN，sliding-attention 层保留普通 RoPE。
因此正式配置启用 `run.policy.olmo3_full_attention_yarn: true`，让 Transformers Learner 使用仓库内的逐层 RoPE 兼容实现，
使冻结基础模型、特权上下文教师、LoRA 学生和 vLLM Actor 采用一致的位置编码语义。
训练与评估继承同一套 HF overrides；不得在后续独立评估时单独改变这些设置。

## 在八卡服务器启动

八卡服务器由用户操作；下列四项任务分别使用整组八张卡，请逐个运行。
模型默认读取 `/models/Qwen3-1.7B`、`/models/Qwen3-4B`、`/models/Qwen3-8B`、`/models/Olmo-3-7B-Think`，不自动下载模型。
也可以通过 `FRUGALOPL_MODEL_PATH` 显式指定该次任务的本地模型目录。
确认训练集及 `data/AMC-2023.json`、`data/AIME-2024.json` 已在执行机器上部署。

```bash
git clone --branch OPTS https://github.com/qiangqiang-he/FrugalOPL.git
cd FrugalOPL

# 使用已部署的 post_train；凭据文件放在仓库外，内容为 SWANLAB_API_KEY。
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"

# 执行机器需要运行 Redis；默认连接 127.0.0.1:6379。
redis-cli -p 6379 ping
```

以下启动命令每次选择一条；等该模型训练结束并释放 GPU 后，再运行另一条：

```bash
bash scripts/start_train.sh configs/training/opts/01_qwen3_1p7b_thinking_100steps_8GPU.yaml
```

```bash
bash scripts/start_train.sh configs/training/opts/02_qwen3_4b_thinking_100steps_8GPU.yaml
```

```bash
bash scripts/start_train.sh configs/training/opts/03_qwen3_8b_thinking_100steps_8GPU.yaml
```

```bash
bash scripts/start_train.sh configs/training/opts/04_olmo3_7b_think_100steps_8GPU.yaml
```

启动脚本默认创建 tmux 会话，并打印日志、退出状态文件及 attach 命令。
必要时显式设置 `FRUGALOPL_PYTHON` 为执行环境的 Python。
正式结果保存在 `outputs/<run.name>/`，评估对应的 adapter 保存在 `eval_adapters/step_*`；
恢复训练需保留对应的 LoRA、优化器、随机数和 Controller 进度状态。

## 验证记录

2026-12-14 已通过本机 WSL CPU 检查与双卡 RTX 4090 实际训练验证：

- CPU：OPTS 的 4 组检查与共享计算后端的 7 组回归全部通过。覆盖三份 Qwen3 正式配置、完整 100 步调度、
  高幅度损失与梯度、LoRA 更新、基础模型冻结、adapter 交接、token 加权以及检查点续训约束。
- GPU：使用 Qwen3-1.7B、两张卡逐卡共卡、Thinking、LoRA 64/128，完成两步同步优化，正常退出。
  实测 `opts_gain=20`、`opts_tau=50`、反向目标，step 2 幅度为 `0.784414`，损失及梯度有限。
- 两张卡均使用 CUDA Graph。完成 step 1、2 adapter 发布与加载，最终周期检查点、发布 adapter 与评估 adapter 校验一致，
  优化器、随机数状态及 `OPTSPlugin` 状态均保存在检查点中。
- AMC23、AIME24 均完成 step 0、1、2 评估；验证规模为每集合 2 题 × 每题 2 回复，
  训练最大回复 128、评估最大回复 256 tokens。该结果验证执行链路，不代表正式 benchmark 性能。
- [双卡验证记录](https://swanlab.cn/@qhe/OPTS/runs/2bevwh4b)：API 核对状态为 `FINISHED`、Group 为 `Qwen3`、
  项目可见性为 `PUBLIC`，`opts` 指标和两个评估集合指标均已记录。

验证配置、测试代码与原始产物保留在本机或双卡服务器的 `tests/` 中，不提交到 GitHub。
正式八卡 YAML 使用同一插件和启动脚本；8 卡规模特有的峰值显存、通信与吞吐由用户在 H800 上确认。

### OLMo3-Think 补充验证（2026-12-14）

- 使用真实的 `allenai/Olmo-3-7B-Think` 权重，revision 为 `d97e442d7cc678210054dbcc9b440894d62c89a4`。
- CPU：验证正式配置、逐层 RoPE、跨原始 8K 边界的位置、LoRA 更新、基础模型冻结及 adapter 交接。
- GPU：以实际 Think 配置比较 Transformers 与 vLLM 的旋转位置编码；head size 为 128，
  检查位置为 0、8191、8192、32768、40959、65535。
  full-attention cos/sin 最大绝对误差约 `1.19e-7`，sliding-attention 约 `5.96e-8`。
- 双卡 RTX 4090：真实 Think 7B、LoRA 64/128、CUDA Graph、逐卡 Actor/Learner 共卡，
  两步同步优化正常完成，训练链路用时约 206 秒；周期检查点、发布 adapter、评估 adapter 校验一致。
- AMC23、AIME24 都完成 step 0、1、2 评估，每集合 2 题 × 每题 2 回复。
  验证服务上下文为 8192，训练最大回复 128、评估最大回复 256；原生 64K YaRN 参数保持不变。
  正式八卡配置仍为 40960 服务上下文、8192 训练回复和 32768 评估回复；完整长序列显存需在 H800 确认。
- [实际 Think 双卡验证记录](https://swanlab.cn/@qhe/OPTS/runs/mzpzcc2k)：API 核对状态 `FINISHED`、
  项目 `OPTS` 为公开、Group 为 `OLMo3`，算法参数 `G=20`、`tau=50`。
