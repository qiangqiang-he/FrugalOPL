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
