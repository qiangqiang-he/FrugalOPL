# error_solution 数据准备

## 训练集清理（2026-12-06）

已从 `data/openthoughts_math30k.json` 删除7条answer为空的记录，29,434条变为 **29,427条**。非空答案（含数值0）保留，其余记录的question、answer、solution及顺序均不变。本机与双卡服务器的清理后SHA256一致：

```text
24ccf2ee18d7946d30b0fab5dc66f70050918fd03651c3cad8fdb9794ba102c7
```

删除记录仅保存在各执行机器的 `tests/outputs/answer_cleanup_20261206/removed_records.json` 供审计，不再进入训练数据。后续错误解答收集以清理后的29,427题为输入。

## 收集协议

使用初始Qwen3-1.7B No thinking，最大回复2048 tokens；问题提示词沿用项目训练模板，不向生成模型展示标准答案或原solution。每题保留一条error_solution：必须正常结束、未截断、能提取最终boxed答案，且按项目答案比较器判错。正确、截断及缺少最终答案的回复均不写入该字段。判分器内部比较报错的候选单独计入unverifiable并丢弃，不能当成错误解答。

累计收集不足16000题时，对尚未收集到错误解答的题每次生成1条；累计达到16000题后改为每题4条。全局未收集成功的题数不足1000时，再改为每题8条。每题选择第一条符合条件的错误回复，已经收集成功的题不再生成。使用独立种子重新采样，并保存进度以便断点恢复。

每次每卡提交 **256条rollout**，两张卡并行。每题1条时每卡一次256题，每题4条时每卡一次64题，尾段每题8条时每卡一次32题。轮末不足一批时只处理剩余题目，不重复已完成题凑批。

采样器为每个Actor预取一个后续批次。Actor仍逐批生成，每次每卡256条；Controller判分时，Actor可以开始已排队的下一批。此链路只做固定初始模型的数据收集。

## 1. 错误解答收集（双卡）

配置：`configs/collection/qwen3_1p7b_error_solution_2GPU.yaml`。

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_2GPU.yaml
```

该命令由tmux托管，进度记录在SwanLab的`TRA_v2`项目、`Qwen3-1.7B`模型分组。模型从`/models/Qwen3-1.7B`读取，加载已校验所有LoRA B矩阵为0的初始adapter，不进行优化器更新。CUDA Graph保持开启。

输出文件为远端的`data/openthoughts_math30k_error_solution_qwen3_1p7b_nt_2048.json`，保留原有question、answer、solution，新增error_solution。收集过程中的未完成记录该字段为null。只有全部题目收集成功并逐题复核通过，才会写入运行目录的`complete.json`；不能把中间文件当作完成数据集。

运行目录`outputs/error_solution_qwen3_1p7b_nt_2048_20261206/`保存SQLite进度、逐轮统计和输入指纹。同配置重新启动可续采，不重新生成已收集成功的题。原始采样输出与新增数据集留在远端，不随源码同步。

判分在独立CPU进程内完成。单条候选超过5秒仍无法完成比较时，强制回收该判分进程，将候选计入unverifiable并继续；此题后续仍会重新采样。这个外部超时保护用于避免符号计算的内部超时失效后卡住整个收集任务。SwanLab身份写入运行目录，恢复时沿用同一个run。

项目判分器只比较最后一个boxed内的答案。同一批次中，提取出的最终答案相同、对应标准答案也相同的回复，只运行一次答案比较，其余回复复用结果。例如标准答案均为2、最终答案均为3的回复复用“错误”判分。每条回复仍独立检查截断、超长、空回复及最终答案是否有效。超时或判分异常的结果复用后仍为unverifiable，继续丢弃；判分缓存在下一批清空，后续重试仍可重新验证。实际复用次数与判分耗时写入进度指标。

2026-12-07完成本机WSL与双卡远端23项CPU回归，并验证16批真实生成：4,096条回复中复用2,431次比较（59.4%），独立判分调用1,665次，判分耗时合计57.735秒。其中12次复用的是unverifiable，均继续丢弃。42条新增解答用独立判分进程逐条重新验证，全部仍判错；断点前24,485条已接受解答及其全部采样元数据保持不变，采样manifest保持一致。该比例衡量判分调用复用率，生成吞吐需按实际运行耗时单独统计。

### 已完成验证与当前状态（2026-12-06）

- CPU验证覆盖错误/正确/截断/判分异常过滤、逐题重试、16000题与1000题切换边界、进度恢复、每卡256条限制，以及判分进程卡死后的回收与恢复。
- 双卡真实CUDA Graph与初始LoRA路径验证通过，每卡256条，共512条；250条正确、95条截断、2条判分异常均丢弃，165条可判定错误的候选中为39道题各保留1条。39条均逐条复核通过，原始字段保持不变。
- 全量29,427题提示词预检通过，最长1771 tokens，与2048-token回复之和低于8192上下文上限。
- 正式收集已在远端tmux会话`error-solution-collect-20261206`启动。全量收集尚未完成，不能将上述64题验证结果视为全量覆盖率。
- 首轮收集8,260题；第二轮新增3,464题，累计11,724题。第三轮在累计12,616题时遇到符号判分卡住，加入独立进程超时保护后已从断点恢复。恢复验证确认原12,616条解答及其采样次数全部保持不变，后续批次已正常推进。

## 2. temperature=1.5 有界试跑

用户授权仅对未收集成功的题试跑temperature=1.5，最大回复2048、No thinking、每题4条、每卡256条保持当前协议。16个新批次完成后自动停止本次试跑，约4096条回复、1024次逐题采样。

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_temperature1p5_trial_2GPU.yaml
```

沿用同一SQLite数据与SwanLab run。恢复时先给历史记录补充temperature=1.0来源，再记录新温度；每个新增解答和批次均在数据库中保留temperature。原训练JSON的已有字段保持不变。试跑起点保存在`trial_temperature1p5_20261206.json`，重启不会重新增加16批预算，结束记录为`trial_temperature1p5_20261206_stop.json`。

### 试跑结果（2026-12-06）

| 配置 | 回复数 | 新收集题数 | 每千条回复新增题数 | 截断率 | 无最终答案比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| temperature=1.0，前一整轮（第13轮） | 27,536 | 251 | 9.1 | 6.62% | 0.01% |
| temperature=1.5，16批试跑 | 4,096 | 117 | 28.6 | 6.59% | 2.93% |

试跑含Actor启动耗时318.6秒，约每分钟新增22.0题。117条新增解答全部重新判分通过；原22,800条已接受解答及采样次数保持不变。初始LoRA、CUDA Graph、每卡256条以及2048-token回复上限均在双卡真实运行中保持。预取已观察到Actor在Controller判分期间开始下一批。

这些题目与前一轮不同，且调度同时增加预取，因此不能把差异当成温度的严格因果对照。温度1.5下缺少最终答案的回复更多，仍全部丢弃。根据当前效率改善，沿用1.5继续收集未完成题；试跑结束时累计22,917题，仍缺6,510题，数据集尚未完成。

### 持续收集结果（2026-12-07 05:59）

![错误解答累计收集进度和剩余题目的命中率](assets/error_solution_collection_progress_20261207.png)

左图按30分钟取最后一条进度记录，另保留首条与最新记录；右图只统计已完成的轮次。第14轮的星号表示仅统计temperature=1.5部分。两种温度对应的待采样题目集合不同，该图反映实际收集效率，不构成温度的严格因果对照。[精简汇总数据](assets/error_solution_collection_progress_20261207_summary.json)仅包含标量统计，原始回复留在远端。

| 阶段 | 回复数 | 新收集题数 | 每千条回复新增题数 | 截断率 |
| --- | ---: | ---: | ---: | ---: |
| 第14轮temperature=1.5部分，包含上述16批试跑 | 26,020 | 575 | 22.1 | 4.26% |
| 第15轮，全程temperature=1.5 | 24,208 | 396 | 16.4 | 3.37% |
| 第16轮，全程temperature=1.5 | 22,624 | 281 | 12.4 | 3.24% |
| 第17轮，全程temperature=1.5 | 21,500 | 224 | 10.4 | 3.08% |
| 第18轮，全程temperature=1.5 | 20,604 | 209 | 10.1 | 3.26% |
| 第19轮，全程temperature=1.5 | 19,768 | 174 | 8.8 | 3.21% |
| 第20轮，全程temperature=1.5 | 19,072 | 140 | 7.3 | 3.21% |
| 第21轮，全程temperature=1.5 | 18,512 | 120 | 6.5 | 2.84% |
| 第22轮，全程temperature=1.5 | 18,032 | 141 | 7.8 | 2.87% |
| 第23轮，全程temperature=1.5 | 17,468 | 116 | 6.6 | 2.98% |
| 第24轮，全程temperature=1.5 | 17,004 | 107 | 6.3 | 2.88% |
| 第25轮，全程temperature=1.5 | 16,576 | 96 | 5.8 | 2.79% |
| 第26轮，全程temperature=1.5 | 16,192 | 87 | 5.4 | 2.69% |
| 第27轮，全程temperature=1.5 | 15,844 | 82 | 5.2 | 2.94% |
| 第28轮，全程temperature=1.5 | 15,516 | 80 | 5.2 | 2.78% |
| 第29轮，全程temperature=1.5 | 15,196 | 86 | 5.7 | 3.08% |
| 第30轮，全程temperature=1.5 | 14,852 | 76 | 5.1 | 2.67% |
| 第31轮，全程temperature=1.5 | 14,548 | 46 | 3.2 | 2.67% |
| 第32轮，全程temperature=1.5 | 14,364 | 66 | 4.6 | 2.72% |
| 第33轮，全程temperature=1.5 | 14,100 | 57 | 4.0 | 2.46% |
| 第34轮，全程temperature=1.5 | 13,872 | 58 | 4.2 | 2.63% |
| 第35轮，全程temperature=1.5 | 13,640 | 56 | 4.1 | 2.52% |
| 第36轮，全程temperature=1.5 | 13,416 | 58 | 4.3 | 2.65% |
| 第37轮，全程temperature=1.5 | 13,184 | 57 | 4.3 | 2.62% |
| 第38轮，全程temperature=1.5 | 12,956 | 51 | 3.9 | 2.54% |
| 第39轮，全程temperature=1.5 | 12,752 | 38 | 3.0 | 2.53% |
| 第40轮，全程temperature=1.5 | 12,600 | 37 | 2.9 | 2.48% |
| 第41轮，全程temperature=1.5 | 12,452 | 46 | 3.7 | 2.50% |
| 第42轮，全程temperature=1.5 | 12,268 | 36 | 2.9 | 2.49% |

第14轮最初128题仍用temperature=1.0，另外生成512条回复、收集6题，不计入表中1.5的统计。第42轮结束时累计26,396题，剩余3,031题，已进入第43轮。用户后续明确选择继续temperature=1.5，采样保持该值。随着成功题移出待采样集合，后期新增命中率总体降低，各轮仍会波动；不能用初始试跑速度线性推算全部完成时间。所有轮次的进度与实际温度持续记录在同一个SwanLab run中。

## 3. 验证后继续temperature=1.5

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_temperature1p5_continue_2GPU.yaml
```

## 4. 恢复temperature=1.0

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_temperature1p0_resume_2GPU.yaml
```

使用显式允许温度变更的恢复配置，数据库仍分别记录各条解答的实际生成温度。输入、模型、提示词、seed及其他采样参数变更仍会触发指纹检查。

此次仅做数据准备；用户后续实验限定Qwen3-8B No thinking、训练回复4K、评估回复32K、100 steps，具体训练配置另行准备。
