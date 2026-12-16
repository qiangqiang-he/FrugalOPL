# OPTS：Thinking 模型训练

本分支提供 `opts` 算法，以及 Qwen3 和 Olmo-3-7B-Think 的八卡配置。
实验均使用对数调度、`tau=50`，训练 100 个优化步；01–04 使用 `G=20`，05–09 使用 `G=10`，10–17 使用 `G=5`。

## 启动准备

以下每组实验独占 8 × H800（每卡 80 GB），请逐个运行。
在八卡服务器部署模型和数据后，在仓库根目录执行对应命令。
训练集为 `data/openthoughts_math_27K.json`，评估集为 `data/AMC-2023.json` 和 `data/AIME-2024.json`。

```bash
git clone --branch OPTS https://github.com/qiangqiang-he/FrugalOPL.git
cd FrugalOPL

# 使用已部署的 post_train；凭据文件放在仓库外，内容为 SWANLAB_API_KEY。
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"

# 执行机器需要运行 Redis；默认连接 127.0.0.1:6379。
redis-cli -p 6379 ping
```

模型默认从每组列出的本地目录读取，也可通过 `FRUGALOPL_MODEL_PATH` 指定。
需要指定 Python 时，设置 `FRUGALOPL_PYTHON`。

## 实验列表

编号按新增顺序递增，后续从 `18` 开始；已分配编号不重排、不复用。
配置文件、`run.name` 和 Redis key prefix 使用同一个编号。
新增模型或超参数变体时，复制已有配置并分配新编号，再在新配置中覆盖参数。
复选框勾选表示该组实验已跑完；后续新增实验先使用未勾选状态。

- [x] **01 · Qwen3-1.7B · Thinking**

  配置：[01_qwen3_1p7b_thinking_100steps_8GPU.yaml](configs/training/opts/01_qwen3_1p7b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-1.7B`。

  参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_01_Qwen3-1.7B_thinking_G20_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/01_qwen3_1p7b_thinking_100steps_8GPU.yaml
  ```

- [x] **02 · Qwen3-4B · Thinking**

  配置：[02_qwen3_4b_thinking_100steps_8GPU.yaml](configs/training/opts/02_qwen3_4b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B`。

  参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_02_Qwen3-4B_thinking_G20_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/02_qwen3_4b_thinking_100steps_8GPU.yaml
  ```

- [x] **03 · Qwen3-8B · Thinking**

  配置：[03_qwen3_8b_thinking_100steps_8GPU.yaml](configs/training/opts/03_qwen3_8b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-8B`。

  参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_03_Qwen3-8B_thinking_G20_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/03_qwen3_8b_thinking_100steps_8GPU.yaml
  ```

- [x] **04 · Olmo-3-7B-Think · Thinking**

  配置：[04_olmo3_7b_think_100steps_8GPU.yaml](configs/training/opts/04_olmo3_7b_think_100steps_8GPU.yaml)；模型目录：`/models/Olmo-3-7B-Think`。

  参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **OLMo3**；运行名：`opts_04_Olmo-3-7B-Think_G20_tau50_100steps_8GPU`。

  位置编码：使用模型原生 **YaRN ×8 / 64K** 设置，详见下文。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/04_olmo3_7b_think_100steps_8GPU.yaml
  ```

- [ ] **05 · Qwen3-4B-Thinking-2507 · Thinking · G=10**

  配置：[05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml](configs/training/opts/05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B-Thinking-2507`。

  参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_05_Qwen3-4B-Thinking-2507_thinking_G10_tau50_100steps_8GPU`。

  位置编码：保留 Thinking-2507 [官方配置](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/main/config.json)中的 **262144** 上下文及 RoPE 设置，无需额外 YaRN 扩展。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml
  ```

- [ ] **06 · Qwen3-4B · Thinking · G=10**

  配置：[06_qwen3_4b_thinking_g10_100steps_8GPU.yaml](configs/training/opts/06_qwen3_4b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B`。

  参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_06_Qwen3-4B_thinking_G10_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/06_qwen3_4b_thinking_g10_100steps_8GPU.yaml
  ```

- [ ] **07 · Olmo-3-7B-Think · Thinking · G=10**

  配置：[07_olmo3_7b_think_g10_100steps_8GPU.yaml](configs/training/opts/07_olmo3_7b_think_g10_100steps_8GPU.yaml)；模型目录：`/models/Olmo-3-7B-Think`。

  参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **OLMo3**；运行名：`opts_07_Olmo-3-7B-Think_G10_tau50_100steps_8GPU`。

  位置编码：沿用模型原生 **YaRN ×8 / 64K** 设置。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/07_olmo3_7b_think_g10_100steps_8GPU.yaml
  ```

- [ ] **08 · Qwen3-1.7B · Thinking · G=10**

  配置：[08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml](configs/training/opts/08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-1.7B`。

  参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_08_Qwen3-1.7B_thinking_G10_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml
  ```

- [ ] **09 · Qwen3-8B · Thinking · G=10**

  配置：[09_qwen3_8b_thinking_g10_100steps_8GPU.yaml](configs/training/opts/09_qwen3_8b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-8B`。

  参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_09_Qwen3-8B_thinking_G10_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/09_qwen3_8b_thinking_g10_100steps_8GPU.yaml
  ```

- [ ] **10 · Qwen3-4B-Thinking-2507 · Instruct 无特权教师 · G=5**

  配置：[10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml](configs/training/opts/10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3-4B-Instruct-2507`，普通题目上下文，无特权，Instruct 模式；学生：`Qwen3-4B-Thinking-2507`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens（32K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3**；运行名：`opts_10_Qwen3-4B-Thinking-2507_instruct_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **11 · Olmo-3-7B-Think · Instruct 无特权教师 · G=5**

  词表处理：使用 `opts_excluded_token_ids` 排除 **100266–100275** 这 10 个不一致的 ID，在剩余词表上计算损失；回复若出现其中一个，从该位置起不计损失，避免教师后续条件前缀错位。

  配置：[11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml](configs/training/opts/11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml)。

  教师：`Olmo-3-7B-Instruct`，普通题目上下文，无特权，Instruct 模式；学生：`Olmo-3-7B-Think`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens（32K）**。

  SwanLab：公开项目 **OPTS**，Group **OLMo3**；运行名：`opts_11_Olmo-3-7B-Think_instruct_teacher_G5_tau50_100steps_8GPU`。

  教师与学生均保留 OLMo3 原生 YaRN，采用 full-attention 层 YaRN、sliding-attention 层普通 RoPE 的一致语义。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **12 · Qwen3.5-2B · Thinking 特权教师 · G=5**

  配置：[12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/opts/12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-2B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-2B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_12_Qwen3.5-2B_privileged_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **13 · Qwen3.5-4B · Thinking 特权教师 · G=5**

  配置：[13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/opts/13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-4B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-4B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_13_Qwen3.5-4B_privileged_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **14 · Qwen3.5-9B · Thinking 特权教师 · G=5**

  配置：[14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/opts/14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-9B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-9B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_14_Qwen3.5-9B_privileged_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **15 · Qwen3.5-2B · No-thinking 无特权教师 · G=5**

  配置：[15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/opts/15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-2B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-2B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_15_Qwen3.5-2B_nothinking_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **16 · Qwen3.5-4B · No-thinking 无特权教师 · G=5**

  配置：[16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/opts/16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-4B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-4B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_16_Qwen3.5-4B_nothinking_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml
  ```

- [ ] **17 · Qwen3.5-9B · No-thinking 无特权教师 · G=5**

  配置：[17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/opts/17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml)。

  教师：`Qwen3.5-9B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-9B`，Thinking，普通题目上下文。

  参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。

  评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。

  SwanLab：公开项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_17_Qwen3.5-9B_nothinking_teacher_G5_tau50_100steps_8GPU`。

  启动命令：

  ```bash
  bash scripts/start_train.sh configs/training/opts/17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml
  ```

## 共享训练与评估参数

以上实验继承 [opts_8GPU.yaml](configs/common/opts_8GPU.yaml)：

- 每卡一个 Actor 和一个 Learner，分时共卡；Actor TP=1，Learner 使用 8 卡数据并行。
- 同步训练，仅一个全局 batch 在途：rollout 完成 → Learner 优化 → 发布并加载 LoRA → 下一批。
- 每个全局 batch 为 32 个问题 × 每题 8 个回复，共 256 条 rollout。
- LoRA rank 64、alpha 128，基础模型冻结；学习率 `2e-5`，梯度裁剪 `0.1`。
- 训练采样：Thinking、最大回复 8192 tokens、temperature 1.0、top_p 1.0。
- 评估覆盖 AMC23 和 AIME24 完整数据集，每题 16 个回复，记录 Avg@16、Pass@16、平均回复长度及截断率。
- 评估采样：01–11 最大回复 32768 tokens，12–17 为 49152 tokens；temperature 0.6、top_p 0.95，单次 Actor rollout 最多 64 条。
- Actor 上下文预算：01–11 为 40960，12–17 为 57344，分别覆盖 8192 prompt + 32K/48K 回复；Learner 训练序列预算均为 16384。
- vLLM 使用 CUDA Graph，`enforce_eager: false`。
- SwanLab 使用公开项目 **[OPTS](https://swanlab.cn/@qhe/OPTS)**，Group 见各组实验。

启动脚本默认创建 tmux 会话，并打印日志、退出状态文件及 attach 命令。
正式结果保存在 `outputs/<run.name>/`，评估对应的 adapter 保存在 `eval_adapters/step_*`；
恢复训练需保留对应的 LoRA、优化器、随机数和 Controller 进度状态。

## 目标分布与损失

记初始冻结学生在普通 Thinking 上下文下的分布为 $p_0^t$，对应实验指定的冻结教师分布为 $q^t$。
教师可以是同模型的特权 Thinking 分布、同模型的普通 No-thinking 分布，或独立 Instruct 模型的普通分布。
教师在学生生成的同一回复 token 上给出分布，不另外采样教师回复；所有无特权设置均只向教师提供题目。
学生 $p_\theta^t$ 只更新 LoRA，基础模型和教师保持冻结。
训练步数为 $k$，回复 token 位置为 $t$。忽略 clip 的简化表达为：

$$
p_{\mathrm{target},k}^{t}
=\mathrm{Normalize}\left[p_0^t\left(\frac{q^t}{p_0^t}\right)^{a_k}\right],
\qquad a_k=G\log\left(1+\frac{k}{\tau}\right).
$$

这是从初始模型朝教师移动并继续外推的方向。$\tau=50$ 时，第 100 步的幅度为 $a_{100}=G\log3$：
01–04 的 $G=20$ 对应约 $21.972$，05–09 的 $G=10$ 对应约 $10.986$，10–17 的 $G=5$ 对应约 $5.493$。
该幅度不是回复长度的直接控制器，1000 tokens 是实验目标，不是配置保证。

实际计算使用基础模型和教师各自 Top-256 的并集 $S$，先将二者在 $S$ 内归一化。
对数比在乘幅度之前裁剪：

$$
r_{k}^{t}(v)=\mathrm{Normalize}_{v\in S}
\left[p_0^{t,S}(v)\exp\left(a_k\mathrm{clip}
\left(\log\frac{q^{t,S}(v)}{p_0^{t,S}(v)},-C,C\right)\right)\right],\quad C=4.
$$

令 $m_0^t=\sum_{v\in S}p_0^t(v)$，完整目标在选中 token 上为 $m_0^t r_k^t(v)$，
其余 token 合并为 OTHER，目标质量保持 $1-m_0^t$。
学生在 $S+\mathrm{OTHER}$ 上最小化 $D_{\mathrm{KL}}(p_{\mathrm{target},k}^t\Vert p_\theta^t)$，
对所有有效回复 token 求平均。目标不使用正确率奖励，不对 EOS 或低概率 token 设置特殊规则。

同模型教师使用 `OPTSPlugin`，独立 Instruct 教师使用 `ExternalOPTSPlugin`；两者均为 `algorithm.algo_name: opts`，公开指标使用 `opts/opts_*` 命名空间。
外部教师与学生必须通过参与学习的 token ID 及 BOS/EOS/PAD 一致性检查；$p_0$ 始终来自初始学生。
仅第 11 组排除 `100266–100275`：先从学生、初始学生和教师的 logits 中删除这 10 列，再在剩余词表上进行 Top-K、归一化和上述 S+OTHER 损失计算；这 10 个 ID 不参与 OTHER，也不参与回复位置的学习。
它复用 signed-ray 计算后端。OPTS 检查点记录算法名、对数调度、参数及步数；
不接受 TRA_v2 检查点直接续训，也不接受改变 G、tau、方向或调度的续训。

## 学生的方向位置

SwanLab 记录 `opts/opts_directional_position`，衡量当前学生沿冻结初始学生 $p_0$ 到冻结教师 $q_0$ 的方向位置。
它与设定训练目标的 `opts_amplitude` 分开：初始学生为 0，教师为 1，负数与大于 1 的数值均保留。

每个回答前缀固定取 $p_0$ 与 $q_0$ 各自 Top-1024 的并集 $S$，在 $S$ 内分别归一化三个分布，记为 $p_0^S,q_0^S,p_\theta^S$，统计

$$
\hat a=
\frac{\sum_h\langle q_0^S-p_0^S,\log p_\theta^S-\log p_0^S\rangle}
{\sum_h\langle q_0^S-p_0^S,\log q_0^S-\log p_0^S\rangle}.
$$

- 诊断参数为 `opts_position_top_k: 1024`，并集至多 2048 个 token；训练损失仍使用原来的 Top-256 并集。该位置是条件化 Top-K 坐标。
- 在选中项上用 FP32 计算，分子和分母以 FP64 汇总；分块、micro-batch 和多卡分别累加后统一相除，不平均各 token 的位置比值。
- 复用训练已有的三个模型 forward，仅保留 Top-K 张量与逐前缀统计，不缓存全词表分布。位置统计不产生梯度，也不进入训练损失。
- 第 11 组先排除不一致的 10 个 ID；位置指标与损失使用同一个有效回答前缀 mask。
- 同时记录分子、分母的全局有效前缀均值 `opts_position_numerator`、`opts_position_denominator`，平均有效并集大小 `opts_position_support_size` 和 `opts_position_valid`。平均分母不超过 `opts_position_min_denominator: 1.0e-8` 时不生成位置点；该阈值用于数值判定。
- 测量使用当前 rollout 的回答前缀，属于优化前策略。`opts_position_policy_step` 标明对应 checkpoint；位置曲线使用该 step，常规训练指标继续使用完成优化的 step。

条件化同一个固定 $S$ 后，未裁剪几何路径上的策略仍可恢复原系数 $a$。OPTS 的 clip 与 S+OTHER 训练目标、学生偏离路径，以及不同 step 的前缀分布变化，都会影响实际测得的位置；不应要求它等于目标幅度。跨 checkpoint 的严格横向比较应固定同一批回答前缀。

## OLMo3 的原生 YaRN

正式模型为 [allenai/Olmo-3-7B-Think](https://huggingface.co/allenai/Olmo-3-7B-Think)。
其[官方配置](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/config.json)已经包含 YaRN，参数如下：

- 原始位置范围：8192。
- `max_position_embeddings`：65536。
- YaRN `factor`：8.0。
- `rope_theta`：500000。
- `attention_factor`：1.2079441541679836。
- `beta_fast` / `beta_slow`：32 / 1。
- `sliding_window`：4096。

本配置复用 [olmo3_native_yarn.yaml](configs/common/olmo3_native_yarn.yaml)，保留原生 64K 位置编码设置。

OLMo3 混合使用 sliding attention 与 full attention。当前 vLLM 0.19.1 的
[OLMo 实现](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/models/olmo2.py)
只在 full-attention 层应用 YaRN，sliding-attention 层保留普通 RoPE。
因此正式配置启用 `run.policy.olmo3_full_attention_yarn: true`，让 Transformers Learner 使用仓库内的逐层 RoPE 兼容实现，
使冻结基础模型、特权上下文教师、LoRA 学生和 vLLM Actor 采用一致的位置编码语义。
训练与评估继承同一套 HF overrides；不得在后续独立评估时单独改变这些设置。
