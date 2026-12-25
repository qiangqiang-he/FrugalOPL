> **旧实验暂时不用跑。** 新实验见文末的 [Universal_OPTS](#universal_opts)。

<details>
<summary><del>原 OPTS 实验 01–17（暂停）</del></summary>

# ~~OPTS：Thinking 模型训练~~

~~本分支提供 `opts` 算法，以及 Qwen3 和 Olmo-3-7B-Think 的八卡配置。~~
~~实验均使用对数调度、`tau=50`，训练 100 个优化步；01–04 使用 `G=20`，05–09 使用 `G=10`，10–17 使用 `G=5`。~~

## ~~启动准备~~

~~以下每组实验独占 8 × H800（每卡 80 GB），请逐个运行。~~
~~在八卡服务器部署模型和数据后，在仓库根目录执行对应命令。~~
~~训练集统一为 `data/OPTS_train.json`；训练验证和独立评测默认读取项目根目录的 `./data/OPTS_test.json`，通过 key 选择 `AMC23` 和 `AIME24`。~~
~~合并文件包含 10 个分组、1,578 条样本，原有 `AIME26` 保留。训练配置使用 `controller.data.eval: [AMC23, AIME24]`，独立评测使用 `actor.evaluation.datasets: [AMC23, AIME24]`。~~
~~评估点仍为 step 0、10、20、…、100，每题 16 个回复。分组分别统计，SciBench 等基准沿用各自判分规则。~~

~~八卡独立评测使用 `bash scripts/start_eval.sh --no-tmux configs/eval/opts_8GPU.yaml`，可在该配置覆盖模型、LoRA 路径及数据集 key；`start_eval.sh` 未传配置时也使用此文件。~~

<pre><del>git clone --branch OPTS https://github.com/qiangqiang-he/FrugalOPL.git
cd FrugalOPL

# 使用已部署的 post_train；凭据文件放在仓库外，内容为 SWANLAB_API_KEY。
export FRUGALOPL_SWANLAB_ENV_FILE="$HOME/.config/frugalopl/swanlab.env"

# 执行机器需要运行 Redis；默认连接 127.0.0.1:6379。
redis-cli -p 6379 ping</del></pre>

~~模型默认从每组列出的本地目录读取，也可通过 `FRUGALOPL_MODEL_PATH` 指定。~~
~~需要指定 Python 时，设置 `FRUGALOPL_PYTHON`。~~

~~启用在线记录后，新实验会向私有项目 `Post_Training/OPTS` 上传完整配置、终端输出、异常堆栈、系统与硬件信息、Git 信息、依赖环境和运行指标。配置、命令行和日志中的路径、主机名与提示词会原样记录。请只通过仓库外的环境文件提供凭据，避免在配置、命令行或日志中写入密钥。~~

~~续跑沿用原实验 ID。SwanLab 0.10.1 对已有实验会限制部分采集功能，包括硬件监控。完整的进程输出可在启动脚本打印的 `Log` 路径查看。~~

## ~~实验列表~~

~~编号按新增顺序递增，后续从 `18` 开始；已分配编号不重排、不复用。~~
~~配置文件、`run.name` 和 Redis key prefix 使用同一个编号。~~
~~新增模型或超参数变体时，复制已有配置并分配新编号，再在新配置中覆盖参数。~~
~~复选框勾选表示该组实验已跑完；后续新增实验先使用未勾选状态。~~

- [x] ~~**01 · Qwen3-1.7B · Thinking**~~

  ~~配置：[01_qwen3_1p7b_thinking_100steps_8GPU.yaml](configs/training/01_qwen3_1p7b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-1.7B`。~~

  ~~参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_01_Qwen3-1.7B_thinking_G20_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/01_qwen3_1p7b_thinking_100steps_8GPU.yaml</del></pre>

- [x] ~~**02 · Qwen3-4B · Thinking**~~

  ~~配置：[02_qwen3_4b_thinking_100steps_8GPU.yaml](configs/training/02_qwen3_4b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B`。~~

  ~~参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_02_Qwen3-4B_thinking_G20_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/02_qwen3_4b_thinking_100steps_8GPU.yaml</del></pre>

- [x] ~~**03 · Qwen3-8B · Thinking**~~

  ~~配置：[03_qwen3_8b_thinking_100steps_8GPU.yaml](configs/training/03_qwen3_8b_thinking_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-8B`。~~

  ~~参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_03_Qwen3-8B_thinking_G20_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/03_qwen3_8b_thinking_100steps_8GPU.yaml</del></pre>

- [x] ~~**04 · Olmo-3-7B-Think · Thinking**~~

  ~~配置：[04_olmo3_7b_think_100steps_8GPU.yaml](configs/training/04_olmo3_7b_think_100steps_8GPU.yaml)；模型目录：`/models/Olmo-3-7B-Think`。~~

  ~~参数：`G=20`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **OLMo3**；运行名：`opts_04_Olmo-3-7B-Think_G20_tau50_100steps_8GPU`。~~

  ~~位置编码：使用模型原生 **YaRN ×8 / 64K** 设置，详见下文。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/04_olmo3_7b_think_100steps_8GPU.yaml</del></pre>

- [ ] ~~**05 · Qwen3-4B-Thinking-2507 · Thinking · G=10**~~

  ~~配置：[05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml](configs/training/05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B-Thinking-2507`。~~

  ~~参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_05_Qwen3-4B-Thinking-2507_thinking_G10_tau50_100steps_8GPU`。~~

  ~~位置编码：保留 Thinking-2507 [官方配置](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/main/config.json)中的 **262144** 上下文及 RoPE 设置，无需额外 YaRN 扩展。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/05_qwen3_4b_thinking_2507_g10_100steps_8GPU.yaml</del></pre>

- [ ] ~~**06 · Qwen3-4B · Thinking · G=10**~~

  ~~配置：[06_qwen3_4b_thinking_g10_100steps_8GPU.yaml](configs/training/06_qwen3_4b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-4B`。~~

  ~~参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_06_Qwen3-4B_thinking_G10_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/06_qwen3_4b_thinking_g10_100steps_8GPU.yaml</del></pre>

- [ ] ~~**07 · Olmo-3-7B-Think · Thinking · G=10**~~

  ~~配置：[07_olmo3_7b_think_g10_100steps_8GPU.yaml](configs/training/07_olmo3_7b_think_g10_100steps_8GPU.yaml)；模型目录：`/models/Olmo-3-7B-Think`。~~

  ~~参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **OLMo3**；运行名：`opts_07_Olmo-3-7B-Think_G10_tau50_100steps_8GPU`。~~

  ~~位置编码：沿用模型原生 **YaRN ×8 / 64K** 设置。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/07_olmo3_7b_think_g10_100steps_8GPU.yaml</del></pre>

- [ ] ~~**08 · Qwen3-1.7B · Thinking · G=10**~~

  ~~配置：[08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml](configs/training/08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-1.7B`。~~

  ~~参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_08_Qwen3-1.7B_thinking_G10_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/08_qwen3_1p7b_thinking_g10_100steps_8GPU.yaml</del></pre>

- [ ] ~~**09 · Qwen3-8B · Thinking · G=10**~~

  ~~配置：[09_qwen3_8b_thinking_g10_100steps_8GPU.yaml](configs/training/09_qwen3_8b_thinking_g10_100steps_8GPU.yaml)；模型目录：`/models/Qwen3-8B`。~~

  ~~参数：`G=10`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_09_Qwen3-8B_thinking_G10_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/09_qwen3_8b_thinking_g10_100steps_8GPU.yaml</del></pre>

- [ ] ~~**10 · Qwen3-4B-Thinking-2507 · Instruct 无特权教师 · G=5**~~

  ~~配置：[10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml](configs/training/10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3-4B-Instruct-2507`，普通题目上下文，无特权，Instruct 模式；学生：`Qwen3-4B-Thinking-2507`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens（32K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3**；运行名：`opts_10_Qwen3-4B-Thinking-2507_instruct_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/10_qwen3_4b_thinking_2507_instruct_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**11 · Olmo-3-7B-Think · Instruct 无特权教师 · G=5**~~

  ~~词表处理：使用 `opts_excluded_token_ids` 排除 **100266–100275** 这 10 个不一致的 ID，在剩余词表上计算损失；回复若出现其中一个，从该位置起不计损失，避免教师后续条件前缀错位。~~

  ~~配置：[11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml](configs/training/11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Olmo-3-7B-Instruct`，普通题目上下文，无特权，Instruct 模式；学生：`Olmo-3-7B-Think`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **32768 tokens（32K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **OLMo3**；运行名：`opts_11_Olmo-3-7B-Think_instruct_teacher_G5_tau50_100steps_8GPU`。~~

  ~~教师与学生均保留 OLMo3 原生 YaRN，采用 full-attention 层 YaRN、sliding-attention 层普通 RoPE 的一致语义。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/11_olmo3_7b_think_instruct_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**12 · Qwen3.5-2B · Thinking 特权教师 · G=5**~~

  ~~配置：[12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-2B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-2B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_12_Qwen3.5-2B_privileged_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/12_qwen3_5_2b_privileged_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**13 · Qwen3.5-4B · Thinking 特权教师 · G=5**~~

  ~~配置：[13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-4B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-4B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_13_Qwen3.5-4B_privileged_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/13_qwen3_5_4b_privileged_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**14 · Qwen3.5-9B · Thinking 特权教师 · G=5**~~

  ~~配置：[14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml](configs/training/14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-9B`，Thinking，使用参考解特权上下文；学生：`Qwen3.5-9B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_14_Qwen3.5-9B_privileged_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/14_qwen3_5_9b_privileged_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**15 · Qwen3.5-2B · No-thinking 无特权教师 · G=5**~~

  ~~配置：[15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-2B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-2B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_15_Qwen3.5-2B_nothinking_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/15_qwen3_5_2b_nothinking_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**16 · Qwen3.5-4B · No-thinking 无特权教师 · G=5**~~

  ~~配置：[16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-4B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-4B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_16_Qwen3.5-4B_nothinking_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/16_qwen3_5_4b_nothinking_teacher_g5_100steps_8GPU.yaml</del></pre>

- [ ] ~~**17 · Qwen3.5-9B · No-thinking 无特权教师 · G=5**~~

  ~~配置：[17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml](configs/training/17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml)。~~

  ~~教师：`Qwen3.5-9B`，普通题目上下文，无特权，No-thinking；学生：`Qwen3.5-9B`，Thinking，普通题目上下文。~~

  ~~参数：`G=5`、`tau=50`、`clip=4`，对数调度；训练 **100 steps**，最大回复 **8192 tokens**。~~

  ~~评估：step **0、10、20、…、100**，AMC23 + AIME24，**Avg@16**，最大回复 **49152 tokens（48K）**。~~

  ~~SwanLab 私有项目 **OPTS**，Group **Qwen3.5**；运行名：`opts_17_Qwen3.5-9B_nothinking_teacher_G5_tau50_100steps_8GPU`。~~

  ~~启动命令：~~

  <pre><del>  bash scripts/start_train.sh --no-tmux configs/training/17_qwen3_5_9b_nothinking_teacher_g5_100steps_8GPU.yaml</del></pre>

## ~~共享训练与评估参数~~

~~以上实验继承 [opts_8GPU.yaml](configs/training/_base/opts_8GPU.yaml)：~~

- ~~每卡一个 Actor 和一个 Learner，分时共卡；Actor TP=1，Learner 使用 8 卡数据并行。~~
- ~~同步训练，仅一个全局 batch 在途：rollout 完成 → Learner 优化 → 发布并加载 LoRA → 下一批。~~
- ~~每个全局 batch 为 32 个问题 × 每题 8 个回复，共 256 条 rollout。~~
- ~~LoRA rank 64、alpha 128，基础模型冻结；学习率 `2e-5`，梯度裁剪 `0.1`。~~
- ~~训练采样：Thinking、最大回复 8192 tokens、temperature 1.0、top_p 1.0。~~
- ~~评估覆盖 AMC23 和 AIME24 完整数据集，每题 16 个回复，记录 Avg@16、Pass@16、平均回复长度及截断率。~~
- ~~评估采样：01–11 最大回复 32768 tokens，12–17 为 49152 tokens；temperature 0.6、top_p 0.95，单次 Actor rollout 最多 64 条。~~
- ~~Actor 上下文预算：01–11 为 40960，12–17 为 57344，分别覆盖 8192 prompt + 32K/48K 回复；Learner 训练序列预算均为 16384。~~
- ~~vLLM 使用 CUDA Graph，`enforce_eager: false`。~~
- ~~SwanLab 使用私有项目 **[Post_Training/OPTS](https://swanlab.cn/@Post_Training/OPTS)**，Group 见各组实验。~~

~~八卡服务器使用上文的 `--no-tmux` 命令，在前台运行；双卡小模型验证使用~~
~~`bash scripts/start_train.sh --tmux <双卡验证配置.yaml>`，评测使用~~
~~`bash scripts/start_eval.sh --tmux <双卡评测配置.yaml>`。~~
~~tmux 模式会打印日志、退出状态文件及 attach 命令。~~
~~正式结果保存在 `outputs/<run.name>/`，评估对应的 adapter 保存在 `eval_adapters/step_*`；~~
~~恢复训练需保留对应的 LoRA、优化器、随机数和 Controller 进度状态。~~

## ~~目标分布与损失~~

~~记初始冻结学生在普通 Thinking 上下文下的分布为 $p_0^t$，对应实验指定的冻结教师分布为 $q^t$。~~
~~教师可以是同模型的特权 Thinking 分布、同模型的普通 No-thinking 分布，或独立 Instruct 模型的普通分布。~~
~~教师在学生生成的同一回复 token 上给出分布，不另外采样教师回复；所有无特权设置均只向教师提供题目。~~
~~学生 $p_\theta^t$ 只更新 LoRA，基础模型和教师保持冻结。~~
~~训练步数为 $k$，回复 token 位置为 $t$。忽略 clip 的简化表达为：~~

<pre><del>p_{\mathrm{target},k}^{t}
=\mathrm{Normalize}\left[p_0^t\left(\frac{q^t}{p_0^t}\right)^{a_k}\right],
\qquad a_k=G\log\left(1+\frac{k}{\tau}\right).</del></pre>

~~这是从初始模型朝教师移动并继续外推的方向。$\tau=50$ 时，第 100 步的幅度为 $a_{100}=G\log3$：~~
~~01–04 的 $G=20$ 对应约 $21.972$，05–09 的 $G=10$ 对应约 $10.986$，10–17 的 $G=5$ 对应约 $5.493$。~~
~~该幅度不是回复长度的直接控制器，1000 tokens 是实验目标，不是配置保证。~~

~~实际计算使用基础模型和教师各自 Top-256 的并集 $S$，先将二者在 $S$ 内归一化。~~
~~对数比在乘幅度之前裁剪：~~

<pre><del>r_{k}^{t}(v)=\mathrm{Normalize}_{v\in S}
\left[p_0^{t,S}(v)\exp\left(a_k\mathrm{clip}
\left(\log\frac{q^{t,S}(v)}{p_0^{t,S}(v)},-C,C\right)\right)\right],\quad C=4.</del></pre>

~~令 $m_0^t=\sum_{v\in S}p_0^t(v)$，完整目标在选中 token 上为 $m_0^t r_k^t(v)$，~~
~~其余 token 合并为 OTHER，目标质量保持 $1-m_0^t$。~~
~~学生在 $S+\mathrm{OTHER}$ 上最小化 $D_{\mathrm{KL}}(p_{\mathrm{target},k}^t\Vert p_\theta^t)$，~~
~~对所有有效回复 token 求平均。目标不使用正确率奖励，不对 EOS 或低概率 token 设置特殊规则。~~

~~同模型教师使用 `OPTSPlugin`，独立 Instruct 教师使用 `ExternalOPTSPlugin`。两者均为 `algorithm.algo_name: opts`。~~
~~每个训练步在 SwanLab 记录 `opts/teacher_student_forward_kl`，并同步到 `learner/teacher_student_forward_kl`。~~
~~该指标在同一回复前缀上计算静态教师到本步更新前学生的 $D_{\mathrm{KL}}(q^t\Vert p_\theta^t)$，~~
~~使用完整有效词表，不做 Top-K 截断或裁剪，按有效回复 token 加权平均，单位为 nats/token。~~
~~它仅用于观测，训练仍优化 `opts/opts_loss` 对应的动态目标。~~

~~外部教师与学生必须通过参与学习的 token ID 及 BOS/EOS/PAD 一致性检查；$p_0$ 始终来自初始学生。~~
~~仅第 11 组排除 `100266–100275`：先从学生、初始学生和教师的 logits 中删除这 10 列，再在剩余词表上进行 Top-K、归一化和上述 S+OTHER 损失计算；这 10 个 ID 不参与 OTHER，也不参与回复位置的学习。~~
~~它复用 signed-ray 计算后端。OPTS 检查点记录算法名、对数调度、参数及步数；~~
~~不接受 TRA_v2 检查点直接续训，也不接受改变 G、tau、方向或调度的续训。~~

## ~~OLMo3 的原生 YaRN~~

~~正式模型为 [allenai/Olmo-3-7B-Think](https://huggingface.co/allenai/Olmo-3-7B-Think)。~~
~~其[官方配置](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/config.json)已经包含 YaRN，参数如下：~~

- ~~原始位置范围：8192。~~
- ~~`max_position_embeddings`：65536。~~
- ~~YaRN `factor`：8.0。~~
- ~~`rope_theta`：500000。~~
- ~~`attention_factor`：1.2079441541679836。~~
- ~~`beta_fast` / `beta_slow`：32 / 1。~~
- ~~`sliding_window`：4096。~~

~~本配置复用 [olmo3_native_yarn.yaml](configs/training/_base/olmo3_native_yarn.yaml)，保留原生 64K 位置编码设置。~~

~~OLMo3 混合使用 sliding attention 与 full attention。当前 vLLM 0.19.1 的~~
~~[OLMo 实现](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/models/olmo2.py)~~
~~只在 full-attention 层应用 YaRN，sliding-attention 层保留普通 RoPE。~~
~~因此正式配置启用 `run.policy.olmo3_full_attention_yarn: true`，让 Transformers Learner 使用仓库内的逐层 RoPE 兼容实现，~~
~~使冻结基础模型、特权上下文教师、LoRA 学生和 vLLM Actor 采用一致的位置编码语义。~~
~~训练与评估继承同一套 HF overrides；不得在后续独立评估时单独改变这些设置。~~

</details>

# Universal_OPTS

[共用配置](./configs/training/universal_opts/base.yaml) · B（Assistant Prefill） · `G=8` · `tau=25` · 每次 rollout 1 个 batch · 仅评估 AMC23 · 每题 16 个回复 · 每个回复最多 16,384 tokens

## 01 · [Qwen3-4B-Thinking-2507](./configs/training/universal_opts/01_qwen3_4b_thinking_2507_8GPU.yaml) · 共置 · TP=1 · in-flight=1

```bash
bash scripts/start_train.sh --no-tmux configs/training/universal_opts/01_qwen3_4b_thinking_2507_8GPU.yaml
```

## 02 · [OLMo-3-7B-Think](./configs/training/universal_opts/02_olmo_3_7b_think_8GPU.yaml) · 共置 · TP=1 · in-flight=1

```bash
bash scripts/start_train.sh --no-tmux configs/training/universal_opts/02_olmo_3_7b_think_8GPU.yaml
```

## 03 · [DeepSeek-R1-Distill-Qwen-14B](./configs/training/universal_opts/03_deepseek_r1_distill_qwen_14b_8GPU.yaml) · 分离 · TP=1 · in-flight=2

```bash
bash scripts/start_train.sh --no-tmux configs/training/universal_opts/03_deepseek_r1_distill_qwen_14b_8GPU.yaml
```

## 04 · [Qwen3-30B-A3B-Thinking-2507](./configs/training/universal_opts/04_qwen3_30b_a3b_thinking_2507_8GPU.yaml) · 分离 · TP=2 · in-flight=2

```bash
bash scripts/start_train.sh --no-tmux configs/training/universal_opts/04_qwen3_30b_a3b_thinking_2507_8GPU.yaml
```
