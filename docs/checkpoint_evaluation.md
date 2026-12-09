# 八卡检查点评估清单

选择快照时间：**2026-12-09T21:23:20+08:00**。共 **25 个正式评估任务**；Phi-4-mini-reasoning 已按要求移除。

## 统一设置

- 仅在用户的8卡服务器运行正式评估；本机和双卡服务器不评估本清单中的正式检查点。
- 回复上限 **32768 tokens**，**temperature=0.6、top_p=0.95、top_k=-1**，每题16条回复，单卡单次最多64条rollout。
- 数据集：AMC23、AIME24、AIME25、AIME26、HMMT-Feb-2025、MATH500、SciBench、LogiQA2.0，共1060条样本、16960条回复。
- 每个数据集记录 **Avg@16、Pass@16、average_response_length、truncation_rate**，并记录题目数、回复数；截断回复一律计错。
- SwanLab：**Project=TRA_v2，Group=Checkpoint_Evaluation**。每个来源run和step单独建一个评估run；保存来源run_id、step及LoRA SHA256。
- 全部为基础模型＋LoRA，rank容量64，CUDA Graph开启，enforce_eager=false；缺失LoRA会直接报错，禁止回退成base评估。

## 检查点选择规则

通过SwanLab API完整读取 `evaluation/aime24/avg_at_16`，按实际训练step排除step 0；最高分并列时选择最早的step，并在下方保留全部并列step。
快照中的RUNNING训练可能继续产生新结果；本清单固定使用上述时间点的选择，正式启动时不会自动换成其他step。

## 启动前准备

在项目根目录执行，先加载凭据文件路径：

```bash
export FRUGALOPL_SWANLAB_ENV_FILE=/your/private/path/swanlab.env
```

每条任务下面都给出两项export和完整启动命令。模型目录应与训练使用的基础模型相同。LoRA变量必须指向直接包含 `adapter_config.json` 和 `adapter_model.safetensors` 的目录。保留策略不同，目录可能是：

```text
<训练run目录>/eval_adapters/step_N
<训练run目录>/checkpoint_adapters/step_N
<训练run目录>/checkpoints/step_N/adapter_lora
```

评测数据使用以下项目相对路径，无需逐任务修改：

```text
data/AMC-2023.json
data/AIME-2024.json
data/AIME-2025.json
data/AIME-2026.json
data/HMMT-Feb-2025.json
data/MATH500.json
data/SciBench.json
data/LogiQA2.0.json
```

全部标准化为仅含 `question`、`answer` 的JSON数组。MATH500由用户提供的MATH500.jsonl恢复为完整500条；SciBench与LogiQA2.0分别从MSL_Eval.json拆分200条，保留源数据顺序。LogiQA2.0源数据第39、192条为相同题目，答案均为D，按提供的200条原样保留。

### 判分规则

只有SciBench采用数值近似判分，复用[r2opl参考实现](https://github.com/qiangqiang-he/r2opl/blob/1d3e04f01bd4d2752690e5bbdf9df7c0fc54a8d7/utils/answer_verifier.py)的 `math.isclose(prediction, target, rel_tol=0.05)`，绝对容差为默认0。先提取最终boxed答案，再尝试完整数值及首个空白分隔数值；支持普通小数与科学计数法，不做单位换算。其余数据集保持数学等价或选项字母的精确判分；全部数据集的截断回复均计错。

| 数据集 | 样本数 | 判分 |
|---|---:|---|
| AMC23 | 40 | 数学精确判分 |
| AIME24 | 30 | 数学精确判分 |
| AIME25 | 30 | 数学精确判分 |
| AIME26 | 30 | 数学精确判分 |
| HMMT-Feb-2025 | 30 | 数学精确判分 |
| MATH500 | 500 | 数学等价判分 |
| SciBench | 200 | 5%相对容差 |
| LogiQA2.0 | 200 | 选项字母精确判分 |

脚本会在LoRA目录的上级查找 `merged_config.json`，找到后会先核对thinking模式和位置编码，再启动GPU。如adapter被单独复制，可额外设置：

```bash
export FRUGALOPL_TRAIN_CONFIG=/your/training/run/merged_config.json
```

每次换任务时，如果设置了此变量，也应同步换成该任务对应的训练配置；不需要显式指定时执行 `unset FRUGALOPL_TRAIN_CONFIG`。

## 模型模式与位置编码

Qwen3的Thinking／No thinking由每份YAML显式指定，采用原生RoPE。OLMo-3-7B-Instruct与当前训练共享 `olmo3_native_yarn.yaml`：原始8192、factor=8、模型位置上限65536、theta=500000、sliding window=4096；仅第4、8、…、32层Full Attention应用YaRN，其余Sliding层使用普通RoPE。评估回复上限仍为32K。

正式配置面向每卡80GB的8卡服务器；vLLM执行上下文预算为40960，包含prompt和最多32768个回复token。本次双卡代码检查仅使用2048总上下文、最多4个回复token，不测试正式长度的显存或吞吐。

## 检查点总表

| 编号 | 实验 | 模型／模式 | 来源run_id | 最佳step | AIME24 Avg@16 | 来源状态 |
|---|---|---|---|---:|---:|---|
| [01](#01) | TRA_v2主实验 | Qwen3-8B · No thinking | [`8moy57pu`](https://swanlab.cn/@qhe/TRA_v2/runs/8moy57pu/chart) | 30 | 68.54% | RUNNING |
| [02](#02) | TRA_v2主实验 | Qwen3-8B · Thinking | [`jgus2wjl`](https://swanlab.cn/@qhe/TRA_v2/runs/jgus2wjl/chart) | 20 | 75.83% | FINISHED |
| [03](#03) | TRA_v2主实验 | Qwen3-4B · No thinking | [`4hzufx5z`](https://swanlab.cn/@qhe/TRA_v2/runs/4hzufx5z/chart) | 20 | 64.58% | ABORTED |
| [04](#04) | TRA_v2主实验 | Qwen3-4B · Thinking | [`nah5t84e`](https://swanlab.cn/@qhe/TRA_v2/runs/nah5t84e/chart) | 30 | 75.00% | FINISHED |
| [05](#05) | TRA_v2主实验 | Qwen3-1.7B · No thinking | [`h8fov7pa`](https://swanlab.cn/@qhe/TRA_v2/runs/h8fov7pa/chart) | 40 | 48.54% | FINISHED |
| [06](#06) | TRA_v2主实验 | Qwen3-1.7B · Thinking | [`yi9wy3uj`](https://swanlab.cn/@qhe/TRA_v2/runs/yi9wy3uj/chart) | 180 | 51.25% | FINISHED |
| [07](#07) | TRA_v2主实验 | Olmo-3-7B-Instruct · No thinking | [`7vvt7wqx`](https://swanlab.cn/@qhe/TRA_v2/runs/7vvt7wqx/chart) | 10 | 62.08% | FINISHED |
| [08](#08) | s02_wrong_fkl | Qwen3-8B · No thinking | [`326c3ov8`](https://swanlab.cn/@qhe/TRA_v2/runs/326c3ov8/chart) | 80 | 24.58% | FINISHED |
| [09](#09) | s02_wrong_standard_opsd | Qwen3-8B · No thinking | [`uz7cs0zp`](https://swanlab.cn/@qhe/TRA_v2/runs/uz7cs0zp/chart) | 40 | 70.00% | FINISHED |
| [10](#10) | s02_wrong_tra_v2 | Qwen3-8B · No thinking | [`9m6dlt56`](https://swanlab.cn/@qhe/TRA_v2/runs/9m6dlt56/chart) | 40 | 73.96% | FINISHED |
| [11](#11) | s03_unrelated_fkl | Qwen3-8B · No thinking | [`f6vnk0vz`](https://swanlab.cn/@qhe/TRA_v2/runs/f6vnk0vz/chart) | 90 | 25.83% | FINISHED |
| [12](#12) | s03_unrelated_standard_opsd | Qwen3-8B · No thinking | [`rjsvl8xq`](https://swanlab.cn/@qhe/TRA_v2/runs/rjsvl8xq/chart) | 50 | 68.54% | FINISHED |
| [13](#13) | s03_unrelated_tra_v2 | Qwen3-8B · No thinking | [`lqh9zqr9`](https://swanlab.cn/@qhe/TRA_v2/runs/lqh9zqr9/chart) | 80 | 72.50% | FINISHED |
| [14](#14) | s04_fixed_fkl | Qwen3-8B · No thinking | [`vnha02r7`](https://swanlab.cn/@qhe/TRA_v2/runs/vnha02r7/chart) | 90 | 27.71% | FINISHED |
| [15](#15) | s04_fixed_standard_opsd | Qwen3-8B · No thinking | [`pr9ynmf6`](https://swanlab.cn/@qhe/TRA_v2/runs/pr9ynmf6/chart) | 50 | 69.38% | FINISHED |
| [16](#16) | s04_fixed_tra_v2 | Qwen3-8B · No thinking | [`3d8vn0sr`](https://swanlab.cn/@qhe/TRA_v2/runs/3d8vn0sr/chart) | 90 | 63.54% | FINISHED |
| [17](#17) | s05_meaningless_fkl | Qwen3-8B · No thinking | [`1q14s1cc`](https://swanlab.cn/@qhe/TRA_v2/runs/1q14s1cc/chart) | 40 | 26.25% | FINISHED |
| [18](#18) | s05_meaningless_standard_opsd | Qwen3-8B · No thinking | [`f2giiddq`](https://swanlab.cn/@qhe/TRA_v2/runs/f2giiddq/chart) | 50 | 62.92% | FINISHED |
| [19](#19) | s05_meaningless_tra_v2 | Qwen3-8B · No thinking | [`6jxnc3hz`](https://swanlab.cn/@qhe/TRA_v2/runs/6jxnc3hz/chart) | 70 | 70.21% | FINISHED |
| [20](#20) | s06_shuffle_fkl | Qwen3-8B · No thinking | [`f9j6bod1`](https://swanlab.cn/@qhe/TRA_v2/runs/f9j6bod1/chart) | 80 | 27.50% | FINISHED |
| [21](#21) | s06_shuffle_standard_opsd | Qwen3-8B · No thinking | [`0w76y8bx`](https://swanlab.cn/@qhe/TRA_v2/runs/0w76y8bx/chart) | 40 | 66.88% | FINISHED |
| [22](#22) | s06_shuffle_tra_v2 | Qwen3-8B · No thinking | [`84cjzcap`](https://swanlab.cn/@qhe/TRA_v2/runs/84cjzcap/chart) | 60 | 68.75% | FINISHED |
| [23](#23) | s07_simple_fkl | Qwen3-8B · No thinking | [`1s63gy3a`](https://swanlab.cn/@qhe/TRA_v2/runs/1s63gy3a/chart) | 30 | 26.67% | FINISHED |
| [24](#24) | s07_simple_standard_opsd | Qwen3-8B · No thinking | [`3rnirjv8`](https://swanlab.cn/@qhe/TRA_v2/runs/3rnirjv8/chart) | 60 | 54.17% | FINISHED |
| [25](#25) | s07_simple_tra_v2 | Qwen3-8B · No thinking | [`anz60r5i`](https://swanlab.cn/@qhe/TRA_v2/runs/anz60r5i/chart) | 90 | 58.75% | FINISHED |

## 逐项启动

<a id="01"></a>

### 01 · Qwen3-8B · 8moy57pu

- **训练run_name：** `TRA_v2_03_Qwen3-8B_native_gain20_no-thinking_200steps_8gpus`
- **run_id：** [`8moy57pu`](https://swanlab.cn/@qhe/TRA_v2/runs/8moy57pu/chart)
- **选择：** step **30**，AIME24 Avg@16 **68.54%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_8moy57pu_step30_32K_Avg16`
- **配置：** [01_8moy57pu_step30_8GPU.yaml](../configs/eval/checkpoints/01_8moy57pu_step30_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/8moy57pu/step_30/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/01_8moy57pu_step30_8GPU.yaml
```

<a id="02"></a>

### 02 · Qwen3-8B · jgus2wjl

- **训练run_name：** `TRA_v2_06_Qwen3-8B_native_gain1_thinking_200steps_8gpus`
- **run_id：** [`jgus2wjl`](https://swanlab.cn/@qhe/TRA_v2/runs/jgus2wjl/chart)
- **选择：** step **20**，AIME24 Avg@16 **75.83%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_thinking_jgus2wjl_step20_32K_Avg16`
- **配置：** [02_jgus2wjl_step20_8GPU.yaml](../configs/eval/checkpoints/02_jgus2wjl_step20_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/jgus2wjl/step_20/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/02_jgus2wjl_step20_8GPU.yaml
```

<a id="03"></a>

### 03 · Qwen3-4B · 4hzufx5z

- **训练run_name：** `TRA_v2_02_Qwen3-4B_native_gain20_no-thinking_200steps_8gpus`
- **run_id：** [`4hzufx5z`](https://swanlab.cn/@qhe/TRA_v2/runs/4hzufx5z/chart)
- **选择：** step **20**，AIME24 Avg@16 **64.58%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-4B_no-thinking_4hzufx5z_step20_32K_Avg16`
- **配置：** [03_4hzufx5z_step20_8GPU.yaml](../configs/eval/checkpoints/03_4hzufx5z_step20_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-4B
export FRUGALOPL_LORA_PATH=/your/checkpoints/4hzufx5z/step_20/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/03_4hzufx5z_step20_8GPU.yaml
```

<a id="04"></a>

### 04 · Qwen3-4B · nah5t84e

- **训练run_name：** `TRA_v2_05_Qwen3-4B_native_gain1_thinking_200steps_8gpus`
- **run_id：** [`nah5t84e`](https://swanlab.cn/@qhe/TRA_v2/runs/nah5t84e/chart)
- **选择：** step **30**，AIME24 Avg@16 **75.00%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-4B_thinking_nah5t84e_step30_32K_Avg16`
- **配置：** [04_nah5t84e_step30_8GPU.yaml](../configs/eval/checkpoints/04_nah5t84e_step30_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-4B
export FRUGALOPL_LORA_PATH=/your/checkpoints/nah5t84e/step_30/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/04_nah5t84e_step30_8GPU.yaml
```

<a id="05"></a>

### 05 · Qwen3-1.7B · h8fov7pa

- **训练run_name：** `TRA_v2_01_Qwen3-1.7B_native_gain20_no-thinking_200steps_8gpus`
- **run_id：** [`h8fov7pa`](https://swanlab.cn/@qhe/TRA_v2/runs/h8fov7pa/chart)
- **选择：** step **40**，AIME24 Avg@16 **48.54%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-1.7B_no-thinking_h8fov7pa_step40_32K_Avg16`
- **配置：** [05_h8fov7pa_step40_8GPU.yaml](../configs/eval/checkpoints/05_h8fov7pa_step40_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-1.7B
export FRUGALOPL_LORA_PATH=/your/checkpoints/h8fov7pa/step_40/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/05_h8fov7pa_step40_8GPU.yaml
```

<a id="06"></a>

### 06 · Qwen3-1.7B · yi9wy3uj

- **训练run_name：** `TRA_v2_04_Qwen3-1.7B_native_gain1_thinking_200steps_8gpus`
- **run_id：** [`yi9wy3uj`](https://swanlab.cn/@qhe/TRA_v2/runs/yi9wy3uj/chart)
- **选择：** step **180**，AIME24 Avg@16 **51.25%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-1.7B_thinking_yi9wy3uj_step180_32K_Avg16`
- **配置：** [06_yi9wy3uj_step180_8GPU.yaml](../configs/eval/checkpoints/06_yi9wy3uj_step180_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-1.7B
export FRUGALOPL_LORA_PATH=/your/checkpoints/yi9wy3uj/step_180/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/06_yi9wy3uj_step180_8GPU.yaml
```

<a id="07"></a>

### 07 · Olmo-3-7B-Instruct · 7vvt7wqx

- **训练run_name：** `TRA_v2_13_Olmo-3-7B-Instruct_full_only_yarn_gain20_no-thinking_200steps_8gpus`
- **run_id：** [`7vvt7wqx`](https://swanlab.cn/@qhe/TRA_v2/runs/7vvt7wqx/chart)
- **选择：** step **10**，AIME24 Avg@16 **62.08%**；已排除step 0。
- **评估run_name：** `Eval_Olmo-3-7B-Instruct_no-thinking_7vvt7wqx_step10_32K_Avg16`
- **配置：** [07_7vvt7wqx_step10_8GPU.yaml](../configs/eval/checkpoints/07_7vvt7wqx_step10_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Olmo-3-7B-Instruct
export FRUGALOPL_LORA_PATH=/your/checkpoints/7vvt7wqx/step_10/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/07_7vvt7wqx_step10_8GPU.yaml
```

<a id="08"></a>

### 08 · Qwen3-8B · 326c3ov8

- **训练run_name：** `s02_wrong_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`326c3ov8`](https://swanlab.cn/@qhe/TRA_v2/runs/326c3ov8/chart)
- **选择：** step **80**，AIME24 Avg@16 **24.58%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_326c3ov8_step80_32K_Avg16`
- **配置：** [08_326c3ov8_step80_8GPU.yaml](../configs/eval/checkpoints/08_326c3ov8_step80_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/326c3ov8/step_80/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/08_326c3ov8_step80_8GPU.yaml
```

<a id="09"></a>

### 09 · Qwen3-8B · uz7cs0zp

- **训练run_name：** `s02_wrong_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`uz7cs0zp`](https://swanlab.cn/@qhe/TRA_v2/runs/uz7cs0zp/chart)
- **选择：** step **40**，AIME24 Avg@16 **70.00%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_uz7cs0zp_step40_32K_Avg16`
- **配置：** [09_uz7cs0zp_step40_8GPU.yaml](../configs/eval/checkpoints/09_uz7cs0zp_step40_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/uz7cs0zp/step_40/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/09_uz7cs0zp_step40_8GPU.yaml
```

<a id="10"></a>

### 10 · Qwen3-8B · 9m6dlt56

- **训练run_name：** `s02_wrong_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`9m6dlt56`](https://swanlab.cn/@qhe/TRA_v2/runs/9m6dlt56/chart)
- **选择：** step **40**，AIME24 Avg@16 **73.96%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_9m6dlt56_step40_32K_Avg16`
- **配置：** [10_9m6dlt56_step40_8GPU.yaml](../configs/eval/checkpoints/10_9m6dlt56_step40_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/9m6dlt56/step_40/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/10_9m6dlt56_step40_8GPU.yaml
```

<a id="11"></a>

### 11 · Qwen3-8B · f6vnk0vz

- **训练run_name：** `s03_unrelated_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`f6vnk0vz`](https://swanlab.cn/@qhe/TRA_v2/runs/f6vnk0vz/chart)
- **选择：** step **90**，AIME24 Avg@16 **25.83%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_f6vnk0vz_step90_32K_Avg16`
- **配置：** [11_f6vnk0vz_step90_8GPU.yaml](../configs/eval/checkpoints/11_f6vnk0vz_step90_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/f6vnk0vz/step_90/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/11_f6vnk0vz_step90_8GPU.yaml
```

<a id="12"></a>

### 12 · Qwen3-8B · rjsvl8xq

- **训练run_name：** `s03_unrelated_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`rjsvl8xq`](https://swanlab.cn/@qhe/TRA_v2/runs/rjsvl8xq/chart)
- **选择：** step **50**，AIME24 Avg@16 **68.54%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_rjsvl8xq_step50_32K_Avg16`
- **配置：** [12_rjsvl8xq_step50_8GPU.yaml](../configs/eval/checkpoints/12_rjsvl8xq_step50_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/rjsvl8xq/step_50/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/12_rjsvl8xq_step50_8GPU.yaml
```

<a id="13"></a>

### 13 · Qwen3-8B · lqh9zqr9

- **训练run_name：** `s03_unrelated_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`lqh9zqr9`](https://swanlab.cn/@qhe/TRA_v2/runs/lqh9zqr9/chart)
- **选择：** step **80**，AIME24 Avg@16 **72.50%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_lqh9zqr9_step80_32K_Avg16`
- **配置：** [13_lqh9zqr9_step80_8GPU.yaml](../configs/eval/checkpoints/13_lqh9zqr9_step80_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/lqh9zqr9/step_80/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/13_lqh9zqr9_step80_8GPU.yaml
```

<a id="14"></a>

### 14 · Qwen3-8B · vnha02r7

- **训练run_name：** `s04_fixed_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`vnha02r7`](https://swanlab.cn/@qhe/TRA_v2/runs/vnha02r7/chart)
- **选择：** step **90**，AIME24 Avg@16 **27.71%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_vnha02r7_step90_32K_Avg16`
- **配置：** [14_vnha02r7_step90_8GPU.yaml](../configs/eval/checkpoints/14_vnha02r7_step90_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/vnha02r7/step_90/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/14_vnha02r7_step90_8GPU.yaml
```

<a id="15"></a>

### 15 · Qwen3-8B · pr9ynmf6

- **训练run_name：** `s04_fixed_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`pr9ynmf6`](https://swanlab.cn/@qhe/TRA_v2/runs/pr9ynmf6/chart)
- **选择：** step **50**，AIME24 Avg@16 **69.38%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_pr9ynmf6_step50_32K_Avg16`
- **配置：** [15_pr9ynmf6_step50_8GPU.yaml](../configs/eval/checkpoints/15_pr9ynmf6_step50_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/pr9ynmf6/step_50/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/15_pr9ynmf6_step50_8GPU.yaml
```

<a id="16"></a>

### 16 · Qwen3-8B · 3d8vn0sr

- **训练run_name：** `s04_fixed_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`3d8vn0sr`](https://swanlab.cn/@qhe/TRA_v2/runs/3d8vn0sr/chart)
- **选择：** step **90**，AIME24 Avg@16 **63.54%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_3d8vn0sr_step90_32K_Avg16`
- **配置：** [16_3d8vn0sr_step90_8GPU.yaml](../configs/eval/checkpoints/16_3d8vn0sr_step90_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/3d8vn0sr/step_90/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/16_3d8vn0sr_step90_8GPU.yaml
```

<a id="17"></a>

### 17 · Qwen3-8B · 1q14s1cc

- **训练run_name：** `s05_meaningless_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`1q14s1cc`](https://swanlab.cn/@qhe/TRA_v2/runs/1q14s1cc/chart)
- **选择：** step **40**，AIME24 Avg@16 **26.25%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_1q14s1cc_step40_32K_Avg16`
- **配置：** [17_1q14s1cc_step40_8GPU.yaml](../configs/eval/checkpoints/17_1q14s1cc_step40_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/1q14s1cc/step_40/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/17_1q14s1cc_step40_8GPU.yaml
```

<a id="18"></a>

### 18 · Qwen3-8B · f2giiddq

- **训练run_name：** `s05_meaningless_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`f2giiddq`](https://swanlab.cn/@qhe/TRA_v2/runs/f2giiddq/chart)
- **选择：** step **50**，AIME24 Avg@16 **62.92%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_f2giiddq_step50_32K_Avg16`
- **配置：** [18_f2giiddq_step50_8GPU.yaml](../configs/eval/checkpoints/18_f2giiddq_step50_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/f2giiddq/step_50/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/18_f2giiddq_step50_8GPU.yaml
```

<a id="19"></a>

### 19 · Qwen3-8B · 6jxnc3hz

- **训练run_name：** `s05_meaningless_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`6jxnc3hz`](https://swanlab.cn/@qhe/TRA_v2/runs/6jxnc3hz/chart)
- **选择：** step **70**，AIME24 Avg@16 **70.21%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_6jxnc3hz_step70_32K_Avg16`
- **配置：** [19_6jxnc3hz_step70_8GPU.yaml](../configs/eval/checkpoints/19_6jxnc3hz_step70_8GPU.yaml)
- **并列最高分steps：** 70, 80；采用最早step。

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/6jxnc3hz/step_70/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/19_6jxnc3hz_step70_8GPU.yaml
```

<a id="20"></a>

### 20 · Qwen3-8B · f9j6bod1

- **训练run_name：** `s06_shuffle_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`f9j6bod1`](https://swanlab.cn/@qhe/TRA_v2/runs/f9j6bod1/chart)
- **选择：** step **80**，AIME24 Avg@16 **27.50%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_f9j6bod1_step80_32K_Avg16`
- **配置：** [20_f9j6bod1_step80_8GPU.yaml](../configs/eval/checkpoints/20_f9j6bod1_step80_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/f9j6bod1/step_80/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/20_f9j6bod1_step80_8GPU.yaml
```

<a id="21"></a>

### 21 · Qwen3-8B · 0w76y8bx

- **训练run_name：** `s06_shuffle_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`0w76y8bx`](https://swanlab.cn/@qhe/TRA_v2/runs/0w76y8bx/chart)
- **选择：** step **40**，AIME24 Avg@16 **66.88%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_0w76y8bx_step40_32K_Avg16`
- **配置：** [21_0w76y8bx_step40_8GPU.yaml](../configs/eval/checkpoints/21_0w76y8bx_step40_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/0w76y8bx/step_40/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/21_0w76y8bx_step40_8GPU.yaml
```

<a id="22"></a>

### 22 · Qwen3-8B · 84cjzcap

- **训练run_name：** `s06_shuffle_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`84cjzcap`](https://swanlab.cn/@qhe/TRA_v2/runs/84cjzcap/chart)
- **选择：** step **60**，AIME24 Avg@16 **68.75%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_84cjzcap_step60_32K_Avg16`
- **配置：** [22_84cjzcap_step60_8GPU.yaml](../configs/eval/checkpoints/22_84cjzcap_step60_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/84cjzcap/step_60/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/22_84cjzcap_step60_8GPU.yaml
```

<a id="23"></a>

### 23 · Qwen3-8B · 1s63gy3a

- **训练run_name：** `s07_simple_fkl_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`1s63gy3a`](https://swanlab.cn/@qhe/TRA_v2/runs/1s63gy3a/chart)
- **选择：** step **30**，AIME24 Avg@16 **26.67%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_1s63gy3a_step30_32K_Avg16`
- **配置：** [23_1s63gy3a_step30_8GPU.yaml](../configs/eval/checkpoints/23_1s63gy3a_step30_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/1s63gy3a/step_30/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/23_1s63gy3a_step30_8GPU.yaml
```

<a id="24"></a>

### 24 · Qwen3-8B · 3rnirjv8

- **训练run_name：** `s07_simple_standard_opsd_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`3rnirjv8`](https://swanlab.cn/@qhe/TRA_v2/runs/3rnirjv8/chart)
- **选择：** step **60**，AIME24 Avg@16 **54.17%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_3rnirjv8_step60_32K_Avg16`
- **配置：** [24_3rnirjv8_step60_8GPU.yaml](../configs/eval/checkpoints/24_3rnirjv8_step60_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/3rnirjv8/step_60/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/24_3rnirjv8_step60_8GPU.yaml
```

<a id="25"></a>

### 25 · Qwen3-8B · anz60r5i

- **训练run_name：** `s07_simple_tra_v2_qwen3_8b_no-thinking_100steps_8GPU`
- **run_id：** [`anz60r5i`](https://swanlab.cn/@qhe/TRA_v2/runs/anz60r5i/chart)
- **选择：** step **90**，AIME24 Avg@16 **58.75%**；已排除step 0。
- **评估run_name：** `Eval_Qwen3-8B_no-thinking_anz60r5i_step90_32K_Avg16`
- **配置：** [25_anz60r5i_step90_8GPU.yaml](../configs/eval/checkpoints/25_anz60r5i_step90_8GPU.yaml)

```bash
export FRUGALOPL_MODEL_PATH=/your/models/Qwen3-8B
export FRUGALOPL_LORA_PATH=/your/checkpoints/anz60r5i/step_90/adapter_lora
bash scripts/start_eval.sh configs/eval/checkpoints/25_anz60r5i_step90_8GPU.yaml
```

## 无法选择检查点的组内run

以下run也已通过API检查，但没有非零step的AIME24 Avg@16，不能凭空指定最佳检查点：

- `solution_gradient_matrix_Qwen3-8B_32x8_20261209`，run_id=`zz0x64n7`：无可选指标（梯度诊断，无正式训练检查点）。

## 代码验证范围

2026-12-09完成31项CPU检查，覆盖非零step选择、并列处理、LoRA路径覆盖、源训练位置编码核对、8个数据集的指标记录，以及SciBench在普通与分布式回复路径中的近似判分。25份正式YAML均通过配置、数据格式和样本数量检查；OLMo评估与训练的位置编码配置一致。

双卡RTX4090完成3组小规模代码检查：Qwen3-1.7B No thinking、Qwen3-1.7B Thinking、OLMo-3-7B-Instruct分层YaRN。每组仅2条人工输入、总上下文2048、回复上限4；两张GPU均成功加载已有临时测试LoRA、完成CUDA Graph捕获和生成，并写出SwanLab标量。代码检查使用单独分组Checkpoint_Evaluation_CodeTests，不混入正式评估分组。

本次没有加载或评估表中的正式检查点，没有运行真实评测集。真实adapter文件、8卡80GB环境的32K峰值显存与吞吐需在用户服务器确认。来源状态为ABORTED的run仍按有效历史曲线选step，启动前需确认对应adapter已保留。
