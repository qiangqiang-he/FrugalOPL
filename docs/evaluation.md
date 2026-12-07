# 独立评估

默认使用8张GPU，每题生成16条回复，单卡单次最多64条rollout。五个数据集为AMC23、AIME24、AIME25、AIME26、HMMT-Feb-2025，共160题、2,560条回复。回复上限32,768 tokens，temperature=0.6、top_p=0.95、top_k=-1；长度预算还需容纳题目和聊天模板。

评估只启动Actor，不启动训练、Teacher或Learner。默认通过tmux持久运行，使用CUDA Graph，enforce_eager=false。

## 配置与启动

| 模型 | 模式 | 配置 |
| --- | --- | --- |
| Qwen3-8B No thinking | 基础模型 | [math_8GPU.yaml](../configs/eval/math_8GPU.yaml) |
| Qwen3-8B No thinking | 基础模型＋LoRA | [math_lora_8GPU.yaml](../configs/eval/math_lora_8GPU.yaml) |
| Olmo-3-7B-Instruct | 基础模型 | [olmo3_7b_instruct_8GPU.yaml](../configs/eval/olmo3_7b_instruct_8GPU.yaml) |
| Olmo-3-7B-Instruct | 基础模型＋LoRA | [olmo3_7b_instruct_lora_8GPU.yaml](../configs/eval/olmo3_7b_instruct_lora_8GPU.yaml) |

先设置执行服务器上的模型目录和私有凭据文件路径：

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Qwen3-8B
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

### Qwen3-8B基础模型

默认不带参数即使用八卡配置：

```bash
bash scripts/start_eval.sh
```

也可以显式指定：

```bash
bash scripts/start_eval.sh configs/eval/math_8GPU.yaml
```

### Qwen3-8B＋LoRA

先修改LoRA评估YAML中的actor.lora.path，指向同时包含adapter_config.json和adapter_model.safetensors的adapter目录。每个检查点分别设置run.name和run.output_dir，便于保存并比较结果。

```bash
bash scripts/start_eval.sh configs/eval/math_lora_8GPU.yaml
```

actor.lora.path=null表示基础模型；非空路径表示必须加载该LoRA。路径缺失、文件无效、rank超过Actor容量或实际加载失败都会报错。默认adapter容量为rank64，与项目训练配置一致。

### Olmo-3-7B-Instruct基础模型

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_eval.sh configs/eval/olmo3_7b_instruct_8GPU.yaml
```

### Olmo-3-7B-Instruct＋LoRA

先在对应YAML中填写实际adapter目录和本次评估的名称、输出目录：

```bash
export FRUGALOPL_MODEL_PATH=/your/existing/models/Olmo-3-7B-Instruct
bash scripts/start_eval.sh configs/eval/olmo3_7b_instruct_lora_8GPU.yaml
```

## 使用和修改配置

日常评估参数写在YAML中。启动脚本接受一个配置文件路径，默认读取configs/eval/math_8GPU.yaml；从项目根目录执行下面的命令。

### 完整示例：评估训练第100步的LoRA

新建`configs/eval/my_qwen3_step100.yaml`，填写以下内容，并将基座模型和adapter路径替换为执行服务器上的实际目录：

```yaml
extends: math_lora_8GPU.yaml
run:
  name: Eval_Qwen3-8B_TRA_v2_S07_step100_avg16
  group: Abalation_Solutions
  output_dir: outputs/evaluation/qwen3_8b_tra_v2_s07_step100
  policy:
    model_name_or_path: /your/existing/models/Qwen3-8B
actor:
  lora:
    path: /your/project/outputs/experiment/checkpoints/step_100/adapter_lora
```

这份配置继承八卡、五个数据集、32K回复上限和每题16条等默认设置。每换一个检查点，填写对应的actor.lora.path，并给run.name、run.output_dir设置新的名称。

```bash
# 本例在YAML里指定基座路径，清除此前设置的环境变量覆盖。
unset FRUGALOPL_MODEL_PATH
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
export FRUGALOPL_TMUX_SESSION=eval-qwen3-8b-s07-step100
bash scripts/start_eval.sh configs/eval/my_qwen3_step100.yaml
```

如果使用环境变量指定基座，设置`FRUGALOPL_MODEL_PATH=/实际模型目录`即可；它的优先级高于YAML中的run.policy.model_name_or_path。更换LoRA时，基座路径应指向训练该adapter时使用的模型。

### 切换基础模型、OLMo和Thinking模式

基础模型评估将actor.lora.path设为null，并使用新的输出目录：

```yaml
actor:
  lora:
    path: null
```

评估OLMo LoRA时，上面的完整示例改为继承`olmo3_7b_instruct_lora_8GPU.yaml`，填写OLMo基座路径、对应adapter路径及新的run名称和输出目录。它会继续继承共享的OLMo模板和分层YaRN配置。

Qwen3示例默认No thinking。需要评估支持Thinking的模型时，在对应模型配置中设置：

```yaml
algorithm:
  enable_thinking: true
```

同时使用对应模型的基座和adapter，并将模式写入run.name以便区分。OLMo Instruct继续使用其专用Instruct配置。

### 常改参数对照

通常在自己的评估YAML中覆盖这些字段；修改公共文件会影响全部继承它的配置。

| 要修改的内容 | YAML字段 | 默认值或修改方式 |
| --- | --- | --- |
| 实验名称 | run.name | 每个模型、检查点分别命名 |
| SwanLab分组 | run.group | 例如Abalation_Solutions |
| 结果目录 | run.output_dir | 每次修改配置使用新的目录 |
| 基座模型 | run.policy.model_name_or_path | 执行服务器上已有的模型目录；也可用FRUGALOPL_MODEL_PATH覆盖 |
| LoRA目录 | actor.lora.path | null为基础模型；非空时指向adapter目录 |
| LoRA容量 | actor.lora.max_rank | 64；应不小于adapter_config.json中的r及rank_pattern。缩放使用adapter保存的参数 |
| 使用哪些GPU | actor.gpu_ids | [0, 1, 2, 3, 4, 5, 6, 7]；填写实际GPU编号 |
| 每GPU的并行规模 | actor.engine.tensor_parallel_size | 1；当前默认每GPU一个独立Actor |
| 最大回复长度 | actor.evaluation.generation.max_response_length | 32768；单位为生成token数 |
| 模型总上下文预算 | actor.engine.max_model_len | 40960；需容纳题目、模板和回复 |
| 温度 | actor.evaluation.generation.temperature | 0.6 |
| top-p | actor.evaluation.generation.top_p | 0.95 |
| 每题回复数 | actor.evaluation.rollouts_per_prompt | 16；可设正整数N≤64，指标名随之变为Avg@N、Pass@N |
| 单卡单次rollout数 | actor.evaluation.rollouts_per_batch | 保持64，框架上限为64 |
| 最大并发序列数 | actor.engine.max_num_seqs | 64；调试时可降低，结合单卡显存实测调整 |
| vLLM显存比例 | actor.engine.gpu_memory_utilization | 0.85；结合模型和KV cache需求调整 |
| CUDA Graph | actor.engine.enforce_eager | 保持false |
| 评估题数 | actor.evaluation.max_examples | null为全量；调试时可设正整数 |
| 某数据集的题数 | actor.evaluation.datasets.数据集名.max_examples | 优先于上面的全局max_examples |
| 保存回复正文 | actor.evaluation.save_rollouts | true |
| SwanLab项目 | run.swanlab.project | 按项目约定使用TCDO |
| SwanLab空间 | run.swanlab.workspace | qhe或对应的已有空间 |

例如，将执行卡位改为双卡，只需在自己的YAML中覆盖卡位；并发和KV cache另按模型的单卡显存需求设置：

```yaml
actor:
  gpu_ids: [0, 1]
```

### 修改评测数据集

数据集在`actor.evaluation.datasets`中配置，每个文件包含question和answer字段。例如以下是仅评AIME24的datasets块：

```yaml
actor:
  evaluation:
    datasets:
      aime24:
        path: data/AIME-2024.json
```

继承采用递归合并：只在子配置中写aime24，会保留父配置中的其他数据集。要真正只评这一项，可按以下步骤制作专用配置：

1. 复制configs/common/evaluation_8GPU.yaml为configs/common/my_evaluation_8GPU.yaml。
2. 在副本的actor.evaluation.datasets中删除其余数据集条目，仅保留aime24。
3. 新建configs/eval/my_aime24.yaml，继承副本和模型配置：

```yaml
extends:
  - ../common/my_evaluation_8GPU.yaml
  - ../models/qwen3_8b.yaml
run:
  name: Eval_Qwen3-8B_base_aime24_avg16
  output_dir: outputs/evaluation/qwen3_8b_base_aime24
```

```bash
bash scripts/start_eval.sh configs/eval/my_aime24.yaml
```

OLMo专用配置同样继承自己的评估公共副本、../models/olmo3_7b_instruct.yaml和../common/olmo3_native_yarn.yaml，以保持现有模板和位置扩展逻辑。

### 查看运行进度与结果

启动时会打印tmux会话、日志和退出状态文件路径。使用上面指定的会话名时：

```bash
tmux attach -t eval-qwen3-8b-s07-step100
```

也可以在另一个终端查看日志：

```bash
tail -f outputs/.logs/eval-qwen3-8b-s07-step100.log
```

任务结束后检查退出状态：

```bash
cat outputs/.logs/eval-qwen3-8b-s07-step100.status
```

在tmux中按Ctrl+B、再按D可退出查看并让任务继续。status文件在任务结束后生成，0表示成功，其他值表示失败。summary.json和details.json位于本次run.output_dir；SwanLab记录每个数据集的四项指标。

需要前台运行时，可以显式使用下列入口；默认仍为tmux：

```bash
bash scripts/start_eval.sh --no-tmux configs/eval/my_qwen3_step100.yaml
```

前台模式保留控制台和日志输出，不生成tmux会话及.status文件。

### 需要修改代码时的入口

| 内容 | 文件 |
| --- | --- |
| 启动参数、tmux和环境变量 | [scripts/start_eval.sh](../scripts/start_eval.sh) |
| 默认评估参数与数据集 | [configs/common/evaluation_8GPU.yaml](../configs/common/evaluation_8GPU.yaml) |
| 生成调度、答案判分与指标汇总 | [utils/eval.py](../utils/eval.py) |
| SwanLab上报与run绑定 | [utils/evaluation_logging.py](../utils/evaluation_logging.py) |
| OLMo训练和评估共用的位置配置 | [configs/common/olmo3_native_yarn.yaml](../configs/common/olmo3_native_yarn.yaml) |

## OLMo模板和YaRN

OLMo评估复用训练中的[olmo3_native_yarn.yaml](../configs/common/olmo3_native_yarn.yaml)，使用原生Instruct聊天模板及KL_OPSD_STUDENT_PROMPT，与已有训练后评估一致。

原始位置预算8,192，YaRN factor=8.0，模型位置上限65,536，RoPE theta=500,000，sliding_window=4,096。32层中第4、8、12、16、20、24、28、32层为Full Attention，应用YaRN；其余Sliding Attention层沿用原生RoPE。Actor继续使用vLLM原生的分层选择，Learner已有的分层修复保持相同语义。

回复上限仍为32,768，Actor上下文预算40,960，包含题目和模板。LoRA与基础模型使用完全相同的模板、位置编码与采样参数。

## 指标和SwanLab

每个数据集均记录：

| 指标 | 口径 | SwanLab键 |
| --- | --- | --- |
| Avg@16 | 每题16条回复的正确率，再对题目取平均 | evaluation/数据集/avg_at_16 |
| Pass@16 | 16条中至少一条正确的题目比例 | evaluation/数据集/pass_at_16 |
| 平均长度 | 全部回复的平均生成token数，包含错误及截断回复 | evaluation/数据集/average_response_length |
| 截断率 | 截断回复数除以总回复数 | evaluation/数据集/truncation_rate |

截断回复一律判错。正确率和截断率取值为0到1。数据集键为amc23、aime24、aime25、aime26、hmmt_feb2025。

默认上传到SwanLab项目TCDO；项目、workspace、group可在run配置中指定。只上传公开参数和标量指标，逐题题目、答案与生成文本保存在执行机器上。启用在线记录时，启动前必须加载仓库外的私有凭据文件。

输出目录包含summary.json、details.json、逐批rollouts，以及swanlab_run.json和swanlab_metrics.json。summary同时标明base或lora模式；LoRA结果包含adapter指纹。SwanLab上报失败会使任务报错，已生成的本地结果仍然保存。

输出目录绑定本次配置、adapter和评测数据指纹；更换检查点或数据后设置新的run.output_dir。

## 验证

CPU检查：81项通过，包含五个数据集的四项指标、基础/LoRA选择、无效adapter、严格截断判错、SwanLab标量边界、数据指纹绑定及默认启动命令。

双卡GPU验证于2026-12-07完成，**7/7通过**，共生成1,072条测试回复：

| 验证 | 模型 | 模式 | 结果 |
| --- | --- | --- | --- |
| 五数据集、64条批次及尾批 | Qwen3-1.7B | 基础/LoRA分别运行 | 两组通过 |
| 五数据集、64条批次及尾批 | Olmo-3-7B-Instruct | 基础/LoRA分别运行 | 两组通过 |
| 实际32K回复预算 | Qwen3-1.7B、Olmo-3-7B-Instruct | 基础模型 | 两组通过 |
| 超过原始8K的输入 | Olmo-3-7B-Instruct | 9,072-token输入 | 通过 |

批次验证使用缩短的回复上限；32K预算和长输入探针使用专门测试题。LoRA均来自已有训练，分别确认196/224个非零LoRA B模块及两卡实际加载。上述小规模测试用于验证执行链路，正式八卡完整评测由用户在目标服务器运行。

使用SwanLab API回读全部7个run的**140项必需指标**（每run五个数据集×四项），数值均与本地summary一致。独立OLMo分层审计还确认了8个Full Attention层、24个Sliding层，以及HF与vLLM在float32/bfloat16下逐层位置编码一致。
