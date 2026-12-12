# Supplement_Abalations：26组八卡补充实验

本清单已按确认后的 **26组**编号：01–10为仅训练的补记录实验；11–26为四个模型的Gain网格实验。SwanLab统一使用Workspace=`qhe`、Project=`TRA_v2`、Group=`Supplement_Abalations`，Group末尾包含s。

## 统一设置

- 全部使用TRA_v2、No thinking；教师为冻结的初始学生模型加特权参考solution。除02–07外，参考为当前问题的正确solution。
- 每组训练100步，训练集为`data/openthoughts_math_27K.json`；训练prompt上限8192、训练回复上限8192；学习率2e-5、LoRA rank64/alpha128、clip=4、tau=100。
- 每个全局batch为32题×8回复，共256条rollouts；Actor和Learner都使用显式GPU0–7，每卡共卡，`max_inflight_batches: 1`。生成1个batch后训练1次，完成后再生成下一个batch；不做Actor/Learner重叠、训练预取或4-batch波次。
- 训练temperature=1.0、top_p=1.0。vLLM的`enforce_eager`始终为false，允许CUDA Graph。
- 01–10：Gain=20，完全关闭初始、周期和最终评估，评估数据列表为空。
- 11–26：模型为Qwen3-1.7B、Qwen3-4B、Qwen3-8B、Olmo-3-7B-Instruct，每个模型分别Gain=1/5/10/20。在step0及10/20/…/100评估AMC23和AIME24，均为Avg@16；每次Actor评估调用最多64条回复，回复上限32768，temperature=0.6、top_p=0.95。
- 每步训练记录`tra_v2/teacher_student_forward_kl`：在学生实际rollout前缀上，计算全词表`KL(Teacher || Student)`，单位nats/token，按有效回复token加权；该指标脱离梯度，不改变原TRA_v2目标，也不使用TRA移动target替代原始教师。
- 不保留初始、周期或最终训练checkpoint，也不保存优化器状态。评估直接使用当前已发布的临时LoRA，不另存评估adapter快照。启动入口在训练结束后清理本组`/dev/shm/heqiangqiang_Supplement_Abalations/`下的临时LoRA；训练日志、指标和SwanLab记录保留。
- Olmo-3-7B-Instruct沿用仓库已经使用的原生Full-Attention-only YaRN配置，Sliding Attention仍使用4096窗口；Qwen3沿用原生位置编码。所有YAML均独立完整，不使用extends。

带评估的Gain=20组与前10组中的同模型正确solution组分别保留：它们的评估设置不同，因此属于本清单中的不同实验。

## 启动前填写路径

在项目根目录执行。以下是占位符，请替换为当前服务器的真实路径，不依赖此前机器上的模型目录名：

```bash
export QWEN3_1P7B_MODEL="/absolute/path/to/Qwen3-1.7B"
export QWEN3_4B_MODEL="/absolute/path/to/Qwen3-4B"
export QWEN3_8B_MODEL="/absolute/path/to/Qwen3-8B"
export OLMO3_7B_INSTRUCT_MODEL="/absolute/path/to/Olmo-3-7B-Instruct"

# 使用服务器已有的训练环境；也可在已激活环境中省略此项。
export FRUGALOPL_PYTHON="/absolute/path/to/environment/bin/python"
export FRUGALOPL_SWANLAB_ENV_FILE="/absolute/path/to/private/swanlab.env"
chmod 600 "$FRUGALOPL_SWANLAB_ENV_FILE"

# Redis端口不同时在此修改；默认配置为6379。
export FRUGALOPL_REDIS_URL="redis://127.0.0.1:6379/0"

export GPU_OWNER=heqiangqiang
export GPU_TASK="logic RL"
export GPU_KIND=train
# 每次启动前按当前模型、评估开销和本机实测步速填写正数，不能保留占位符。
export GPU_HOURS="<本组预计占用小时数>"
```

API Key只放在仓库外的私有环境文件中，不写入配置、启动参数或本文档。

启动脚本是[`scripts/start_supplement_abalations.sh`](../scripts/start_supplement_abalations.sh)。它接受编号或本目录的完整YAML路径，检查本地模型、数据、凭据路径、Redis和空闲GPU，然后通过仓库正式入口启动：

```bash
# 列出全部26组；不加载模型、不创建实验。
bash scripts/start_supplement_abalations.sh --list

# CPU入口检查；不加载模型权重，不占GPU，不创建SwanLab实验。
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" \
  bash scripts/start_supplement_abalations.sh --check-only 01

# 八卡正式入口始终为无tmux的前台训练：
# bash scripts/start_train.sh --no-tmux <本组YAML>
# 外层编号脚本负责登记环境与临时LoRA收尾，下面各编号使用该脚本。
```

`GPU_LOG`默认生成为项目`outputs/.logs/`中的宿主机绝对路径，也可在启动前export自定义绝对路径；`GPU_RUN`由实验名和本次UTC时间生成。八张目标卡必须均无GPU进程且显存占用小于1GiB；入口不会停止他人任务。已有同名运行输出或临时LoRA目录时会拒绝覆盖，重复实验应同步修改YAML中的run.name、Redis key_prefix和临时LoRA目录名。

## 26组清单

| 编号 | 模型（均No thinking） | 教师参考 | Gain | 评估 | 独立配置 |
|---:|---|---|---:|---|---|
| 01 | Qwen3-8B | correct | 20 | 无 | [01_qwen3_8b_correct_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/01_qwen3_8b_correct_g20_train_only_8GPU.yaml) |
| 02 | Qwen3-8B | incorrect | 20 | 无 | [02_qwen3_8b_incorrect_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/02_qwen3_8b_incorrect_g20_train_only_8GPU.yaml) |
| 03 | Qwen3-8B | irrelevant | 20 | 无 | [03_qwen3_8b_irrelevant_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/03_qwen3_8b_irrelevant_g20_train_only_8GPU.yaml) |
| 04 | Qwen3-8B | universal | 20 | 无 | [04_qwen3_8b_universal_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/04_qwen3_8b_universal_g20_train_only_8GPU.yaml) |
| 05 | Qwen3-8B | nonsense | 20 | 无 | [05_qwen3_8b_nonsense_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/05_qwen3_8b_nonsense_g20_train_only_8GPU.yaml) |
| 06 | Qwen3-8B | simple | 20 | 无 | [06_qwen3_8b_simple_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/06_qwen3_8b_simple_g20_train_only_8GPU.yaml) |
| 07 | Qwen3-8B | shuffled | 20 | 无 | [07_qwen3_8b_shuffled_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/07_qwen3_8b_shuffled_g20_train_only_8GPU.yaml) |
| 08 | Olmo-3-7B-Instruct | correct | 20 | 无 | [08_olmo3_7b_instruct_correct_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/08_olmo3_7b_instruct_correct_g20_train_only_8GPU.yaml) |
| 09 | Qwen3-1.7B | correct | 20 | 无 | [09_qwen3_1p7b_correct_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/09_qwen3_1p7b_correct_g20_train_only_8GPU.yaml) |
| 10 | Qwen3-4B | correct | 20 | 无 | [10_qwen3_4b_correct_g20_train_only_8GPU.yaml](../configs/training/supplement_abalations/10_qwen3_4b_correct_g20_train_only_8GPU.yaml) |
| 11 | Qwen3-1.7B | correct | 1 | 每10步，AMC23/AIME24，32K Avg@16 | [11_qwen3_1p7b_correct_g1_eval_8GPU.yaml](../configs/training/supplement_abalations/11_qwen3_1p7b_correct_g1_eval_8GPU.yaml) |
| 12 | Qwen3-1.7B | correct | 5 | 每10步，AMC23/AIME24，32K Avg@16 | [12_qwen3_1p7b_correct_g5_eval_8GPU.yaml](../configs/training/supplement_abalations/12_qwen3_1p7b_correct_g5_eval_8GPU.yaml) |
| 13 | Qwen3-1.7B | correct | 10 | 每10步，AMC23/AIME24，32K Avg@16 | [13_qwen3_1p7b_correct_g10_eval_8GPU.yaml](../configs/training/supplement_abalations/13_qwen3_1p7b_correct_g10_eval_8GPU.yaml) |
| 14 | Qwen3-1.7B | correct | 20 | 每10步，AMC23/AIME24，32K Avg@16 | [14_qwen3_1p7b_correct_g20_eval_8GPU.yaml](../configs/training/supplement_abalations/14_qwen3_1p7b_correct_g20_eval_8GPU.yaml) |
| 15 | Qwen3-4B | correct | 1 | 每10步，AMC23/AIME24，32K Avg@16 | [15_qwen3_4b_correct_g1_eval_8GPU.yaml](../configs/training/supplement_abalations/15_qwen3_4b_correct_g1_eval_8GPU.yaml) |
| 16 | Qwen3-4B | correct | 5 | 每10步，AMC23/AIME24，32K Avg@16 | [16_qwen3_4b_correct_g5_eval_8GPU.yaml](../configs/training/supplement_abalations/16_qwen3_4b_correct_g5_eval_8GPU.yaml) |
| 17 | Qwen3-4B | correct | 10 | 每10步，AMC23/AIME24，32K Avg@16 | [17_qwen3_4b_correct_g10_eval_8GPU.yaml](../configs/training/supplement_abalations/17_qwen3_4b_correct_g10_eval_8GPU.yaml) |
| 18 | Qwen3-4B | correct | 20 | 每10步，AMC23/AIME24，32K Avg@16 | [18_qwen3_4b_correct_g20_eval_8GPU.yaml](../configs/training/supplement_abalations/18_qwen3_4b_correct_g20_eval_8GPU.yaml) |
| 19 | Qwen3-8B | correct | 1 | 每10步，AMC23/AIME24，32K Avg@16 | [19_qwen3_8b_correct_g1_eval_8GPU.yaml](../configs/training/supplement_abalations/19_qwen3_8b_correct_g1_eval_8GPU.yaml) |
| 20 | Qwen3-8B | correct | 5 | 每10步，AMC23/AIME24，32K Avg@16 | [20_qwen3_8b_correct_g5_eval_8GPU.yaml](../configs/training/supplement_abalations/20_qwen3_8b_correct_g5_eval_8GPU.yaml) |
| 21 | Qwen3-8B | correct | 10 | 每10步，AMC23/AIME24，32K Avg@16 | [21_qwen3_8b_correct_g10_eval_8GPU.yaml](../configs/training/supplement_abalations/21_qwen3_8b_correct_g10_eval_8GPU.yaml) |
| 22 | Qwen3-8B | correct | 20 | 每10步，AMC23/AIME24，32K Avg@16 | [22_qwen3_8b_correct_g20_eval_8GPU.yaml](../configs/training/supplement_abalations/22_qwen3_8b_correct_g20_eval_8GPU.yaml) |
| 23 | Olmo-3-7B-Instruct | correct | 1 | 每10步，AMC23/AIME24，32K Avg@16 | [23_olmo3_7b_instruct_correct_g1_eval_8GPU.yaml](../configs/training/supplement_abalations/23_olmo3_7b_instruct_correct_g1_eval_8GPU.yaml) |
| 24 | Olmo-3-7B-Instruct | correct | 5 | 每10步，AMC23/AIME24，32K Avg@16 | [24_olmo3_7b_instruct_correct_g5_eval_8GPU.yaml](../configs/training/supplement_abalations/24_olmo3_7b_instruct_correct_g5_eval_8GPU.yaml) |
| 25 | Olmo-3-7B-Instruct | correct | 10 | 每10步，AMC23/AIME24，32K Avg@16 | [25_olmo3_7b_instruct_correct_g10_eval_8GPU.yaml](../configs/training/supplement_abalations/25_olmo3_7b_instruct_correct_g10_eval_8GPU.yaml) |
| 26 | Olmo-3-7B-Instruct | correct | 20 | 每10步，AMC23/AIME24，32K Avg@16 | [26_olmo3_7b_instruct_correct_g20_eval_8GPU.yaml](../configs/training/supplement_abalations/26_olmo3_7b_instruct_correct_g20_eval_8GPU.yaml) |

## 每组启动指令

每条命令前确认上面的模型路径、私有凭据和GPU_HOURS已填写。每次选定一组执行；脚本不会自动提交下一组。

### 01 · Qwen3-8B · correct · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 01
```

### 02 · Qwen3-8B · incorrect · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 02
```

### 03 · Qwen3-8B · irrelevant · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 03
```

### 04 · Qwen3-8B · universal · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 04
```

### 05 · Qwen3-8B · nonsense · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 05
```

### 06 · Qwen3-8B · simple · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 06
```

### 07 · Qwen3-8B · shuffled · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 07
```

### 08 · Olmo-3-7B-Instruct · correct · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$OLMO3_7B_INSTRUCT_MODEL" bash scripts/start_supplement_abalations.sh 08
```

### 09 · Qwen3-1.7B · correct · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_1P7B_MODEL" bash scripts/start_supplement_abalations.sh 09
```

### 10 · Qwen3-4B · correct · Gain=20 · 仅训练

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_4B_MODEL" bash scripts/start_supplement_abalations.sh 10
```

### 11 · Qwen3-1.7B · correct · Gain=1 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_1P7B_MODEL" bash scripts/start_supplement_abalations.sh 11
```

### 12 · Qwen3-1.7B · correct · Gain=5 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_1P7B_MODEL" bash scripts/start_supplement_abalations.sh 12
```

### 13 · Qwen3-1.7B · correct · Gain=10 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_1P7B_MODEL" bash scripts/start_supplement_abalations.sh 13
```

### 14 · Qwen3-1.7B · correct · Gain=20 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_1P7B_MODEL" bash scripts/start_supplement_abalations.sh 14
```

### 15 · Qwen3-4B · correct · Gain=1 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_4B_MODEL" bash scripts/start_supplement_abalations.sh 15
```

### 16 · Qwen3-4B · correct · Gain=5 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_4B_MODEL" bash scripts/start_supplement_abalations.sh 16
```

### 17 · Qwen3-4B · correct · Gain=10 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_4B_MODEL" bash scripts/start_supplement_abalations.sh 17
```

### 18 · Qwen3-4B · correct · Gain=20 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_4B_MODEL" bash scripts/start_supplement_abalations.sh 18
```

### 19 · Qwen3-8B · correct · Gain=1 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 19
```

### 20 · Qwen3-8B · correct · Gain=5 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 20
```

### 21 · Qwen3-8B · correct · Gain=10 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 21
```

### 22 · Qwen3-8B · correct · Gain=20 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$QWEN3_8B_MODEL" bash scripts/start_supplement_abalations.sh 22
```

### 23 · Olmo-3-7B-Instruct · correct · Gain=1 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$OLMO3_7B_INSTRUCT_MODEL" bash scripts/start_supplement_abalations.sh 23
```

### 24 · Olmo-3-7B-Instruct · correct · Gain=5 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$OLMO3_7B_INSTRUCT_MODEL" bash scripts/start_supplement_abalations.sh 24
```

### 25 · Olmo-3-7B-Instruct · correct · Gain=10 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$OLMO3_7B_INSTRUCT_MODEL" bash scripts/start_supplement_abalations.sh 25
```

### 26 · Olmo-3-7B-Instruct · correct · Gain=20 · 带AMC23/AIME24评估

```bash
FRUGALOPL_MODEL_PATH="$OLMO3_7B_INSTRUCT_MODEL" bash scripts/start_supplement_abalations.sh 26
```

## 校验范围

交付前对26份配置逐一执行Ubuntu CPU配置/Controller/插件检查，并检查批量、串行调度、评估矩阵、模型导出入口、KL数值与梯度、临时adapter评估和无checkpoint发布行为。此次仅交付配置与文档，不启动新的正式训练；未将CPU检查表述为26组八卡完整训练实测。
