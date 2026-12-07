# error_solution 数据准备

最新数据交付已改为**先用Qwen3 tokenizer过滤，再按五位字符串idx拆分**：最终27,738题，两个文件现均以`27K`结尾。第7节记录拆分过程，第8节是当前命名和训练入口规范。先前27,748题的四字段合并文件为本次过滤的输入版本；历史采集配置与输入指纹保留用于复核。

**已按用户要求结束：保留27,748题，剔除1,679题未收集记录。四字段JSON已放Windows桌面，见第6节；不再续采至28,000题。**

## 训练集清理（2026-12-06）

已从 `data/openthoughts_math30k.json` 删除7条answer为空的记录，29,434条变为 **29,427条**。非空答案（含数值0）保留，其余记录的question、answer、solution及顺序均不变。本机与双卡服务器的清理后SHA256一致：

```text
24ccf2ee18d7946d30b0fab5dc66f70050918fd03651c3cad8fdb9794ba102c7
```

删除记录仅保存在各执行机器的 `tests/outputs/answer_cleanup_20261206/removed_records.json` 供审计，不再进入训练数据。后续错误解答收集以清理后的29,427题为输入。

## 收集协议

使用初始Qwen3-1.7B No thinking，最大回复2048 tokens；问题提示词沿用项目训练模板，不向生成模型展示标准答案或原solution。每题保留一条error_solution：必须正常结束、未截断、能提取最终boxed答案，且按项目答案比较器判错。正确、截断及缺少最终答案的回复均不写入该字段。判分器内部比较报错的候选单独计入unverifiable并丢弃，不能当成错误解答。

最初协议为每题1条，累计达到16000题后每题4条，剩余不足1000题时每题8条。2026-12-07用户改为**每题固定16条，累计28,000题结束**，覆盖此前的回复数切换规则。每题选择第一条符合条件的错误回复，已经收集成功的题不再生成。使用独立种子重新采样，并保存进度以便断点恢复。

每次每卡提交 **256条rollout**，两张卡并行。当前每卡一次16题×每题16条。轮末不足一批时只处理剩余题目，不重复已完成题凑批。

采样器为每个Actor预取一个后续批次。Actor仍逐批生成，每次每卡256条；Controller判分时，Actor可以开始已排队的下一批。此链路只做固定初始模型的数据收集。

## 1. 错误解答收集（双卡）

配置：`configs/collection/qwen3_1p7b_error_solution_2GPU.yaml`。

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_2GPU.yaml
```

该命令由tmux托管，进度记录在SwanLab的`TRA_v2`项目、`Qwen3-1.7B`模型分组。模型从`/models/Qwen3-1.7B`读取，加载已校验所有LoRA B矩阵为0的初始adapter，不进行优化器更新。CUDA Graph保持开启。

进度文件为远端的`data/openthoughts_math30k_error_solution_qwen3_1p7b_nt_2048.json`，保留29,427题的原有question、answer、solution，新增error_solution；未完成记录为null。当前28,000题交付使用第5节的独立文件和`target_complete.json`。`complete.json`仍只表示全量29,427题均已收集并逐题复核，不能把中间文件当作完成数据集。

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

### 最终收集结果（已结束，2026-12-07 14:07）

![错误解答累计收集进度和剩余题目的命中率](assets/error_solution_collection_progress_20261207.png)

左图按30分钟取最后一条进度记录，另保留首条与最新记录；28,000题为提前结束前的历史目标。右图只统计已完成的轮次，第14轮的星号表示仅统计temperature=1.5部分；第98轮为提前结束的部分统计，不计入右图。第91轮中途由每题4条切换为固定16条；各轮的待采样题目与回复数不同，图中效率不构成温度或回复数的严格因果对照。[精简汇总数据](assets/error_solution_collection_progress_20261207_summary.json)仅包含标量统计，逐条采样日志仍留在远端。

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
| 第43轮，全程temperature=1.5 | 12,124 | 45 | 3.7 | 2.47% |
| 第44轮，全程temperature=1.5 | 11,944 | 41 | 3.4 | 2.60% |
| 第45轮，全程temperature=1.5 | 11,780 | 24 | 2.0 | 2.42% |
| 第46轮，全程temperature=1.5 | 11,684 | 45 | 3.9 | 2.23% |
| 第47轮，全程temperature=1.5 | 11,504 | 44 | 3.8 | 2.35% |
| 第48轮，全程temperature=1.5 | 11,328 | 29 | 2.6 | 2.57% |
| 第49轮，全程temperature=1.5 | 11,212 | 31 | 2.8 | 2.45% |
| 第50轮，全程temperature=1.5 | 11,088 | 39 | 3.5 | 2.38% |
| 第51轮，全程temperature=1.5 | 10,932 | 31 | 2.8 | 2.64% |
| 第52轮，全程temperature=1.5 | 10,808 | 22 | 2.0 | 2.32% |
| 第53轮，全程temperature=1.5 | 10,720 | 24 | 2.2 | 2.35% |
| 第54轮，全程temperature=1.5 | 10,624 | 29 | 2.7 | 2.38% |
| 第55轮，全程temperature=1.5 | 10,508 | 33 | 3.1 | 2.36% |
| 第56轮，全程temperature=1.5 | 10,376 | 31 | 3.0 | 2.43% |
| 第57轮，全程temperature=1.5 | 10,252 | 22 | 2.1 | 2.35% |
| 第58轮，全程temperature=1.5 | 10,164 | 25 | 2.5 | 2.45% |
| 第59轮，全程temperature=1.5 | 10,064 | 27 | 2.7 | 2.35% |
| 第60轮，全程temperature=1.5 | 9,956 | 21 | 2.1 | 2.03% |
| 第61轮，全程temperature=1.5 | 9,872 | 24 | 2.4 | 2.16% |
| 第62轮，全程temperature=1.5 | 9,776 | 17 | 1.7 | 2.14% |
| 第63轮，全程temperature=1.5 | 9,708 | 26 | 2.7 | 2.14% |
| 第64轮，全程temperature=1.5 | 9,604 | 19 | 2.0 | 2.35% |
| 第65轮，全程temperature=1.5 | 9,528 | 20 | 2.1 | 2.24% |
| 第66轮，全程temperature=1.5 | 9,448 | 21 | 2.2 | 2.02% |
| 第67轮，全程temperature=1.5 | 9,364 | 16 | 1.7 | 2.07% |
| 第68轮，全程temperature=1.5 | 9,300 | 16 | 1.7 | 1.95% |
| 第69轮，全程temperature=1.5 | 9,236 | 13 | 1.4 | 2.13% |
| 第70轮，全程temperature=1.5 | 9,184 | 16 | 1.7 | 2.35% |
| 第71轮，全程temperature=1.5 | 9,120 | 20 | 2.2 | 2.38% |
| 第72轮，全程temperature=1.5 | 9,040 | 15 | 1.7 | 2.01% |
| 第73轮，全程temperature=1.5 | 8,980 | 12 | 1.3 | 2.22% |
| 第74轮，全程temperature=1.5 | 8,932 | 21 | 2.4 | 2.43% |
| 第75轮，全程temperature=1.5 | 8,848 | 16 | 1.8 | 2.18% |
| 第76轮，全程temperature=1.5 | 8,784 | 21 | 2.4 | 2.17% |
| 第77轮，全程temperature=1.5 | 8,700 | 5 | 0.6 | 2.13% |
| 第78轮，全程temperature=1.5 | 8,680 | 27 | 3.1 | 2.41% |
| 第79轮，全程temperature=1.5 | 8,572 | 18 | 2.1 | 2.32% |
| 第80轮，全程temperature=1.5 | 8,500 | 11 | 1.3 | 1.91% |
| 第81轮，全程temperature=1.5 | 8,456 | 13 | 1.5 | 1.90% |
| 第82轮，全程temperature=1.5 | 8,404 | 19 | 2.3 | 2.31% |
| 第83轮，全程temperature=1.5 | 8,328 | 15 | 1.8 | 2.07% |
| 第84轮，全程temperature=1.5 | 8,268 | 20 | 2.4 | 2.04% |
| 第85轮，全程temperature=1.5 | 8,188 | 13 | 1.6 | 1.92% |
| 第86轮，全程temperature=1.5 | 8,136 | 13 | 1.6 | 1.99% |
| 第87轮，全程temperature=1.5 | 8,084 | 11 | 1.4 | 1.94% |
| 第88轮，全程temperature=1.5 | 8,040 | 12 | 1.5 | 2.13% |
| 第89轮，全程temperature=1.5 | 7,992 | 14 | 1.8 | 2.01% |
| 第90轮，全程temperature=1.5 | 7,936 | 11 | 1.4 | 1.61% |
| 第91轮，temperature=1.5，每题4→16条 | 26,960 | 39 | 1.4 | 1.65% |
| 第92轮，temperature=1.5，每题16条 | 30,944 | 42 | 1.4 | 2.08% |
| 第93轮，temperature=1.5，每题16条 | 30,272 | 39 | 1.3 | 1.73% |
| 第94轮，temperature=1.5，每题16条 | 29,648 | 43 | 1.5 | 1.76% |
| 第95轮，temperature=1.5，每题16条 | 28,960 | 45 | 1.6 | 1.85% |
| 第96轮，temperature=1.5，每题16条 | 28,240 | 33 | 1.2 | 1.68% |
| 第97轮，temperature=1.5，每题16条 | 27,712 | 45 | 1.6 | 1.71% |
| 第98轮，temperature=1.5，每题16条，提前结束 | 9,984 | 8 | 0.8 | 2.77% |

第14轮最初128题仍用temperature=1.0，另外生成512条回复、收集6题，不计入表中1.5的统计。第91轮中途改为每题16条。第97轮结束时累计27,740题，第98轮再收集8题后，用户要求提前结束。最终保留27,748题，未收集的1,679题从交付文件剔除；不再追求原28,000题目标。各轮进度及实际温度记录在同一个SwanLab run中。

后期效率核对：第40—45轮各轮回复中，正确答案占94.77%—94.99%，截断占2.42%—2.60%，缺少有效最终答案占1.41%—1.77%，无法判分占0.68%—0.85%。剩余集合以持续答对的题为主，因此合格错误解答命中率较低；截断和无法判分的回复继续丢弃，题目保留待重采。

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

## 5. 每题16条，累计28,000题结束（历史配置）

```bash
FRUGALOPL_SWANLAB_ENV_FILE=/root/.config/frugalopl/swanlab.env \
bash scripts/start_eval.sh configs/collection/qwen3_1p7b_error_solution_temperature1p5_n16_target28000_2GPU.yaml
```

切换前已保存27,458题，还需542题。沿用同一数据库、初始模型、提示词、2048-token回复上限与temperature=1.5；每卡每批16题×16回复，共256条。已有解答及其采样元数据保持不变，后续轮次持续采样尚未收集成功的问题。

单批写入也受剩余题数约束，到达28,000题后停止接收新解答；已预取的批次结果不再判分或写入，回收在途结果后正常关闭Actor与vLLM子进程、释放显存。随后对已保留的解答逐条重新判分，复核通过后输出：

- `data/openthoughts_math28k_error_solution_qwen3_1p7b_nt_2048.json`：只包含28,000条合格记录，保留原字段并附非空error_solution。
- `outputs/error_solution_qwen3_1p7b_nt_2048_20261206/target_complete.json`：记录目标达成、复核数量与最终文件位置。

原29,427题的输入不再删题；包含未完成记录的进度文件继续保留，供追溯使用。

验证：本机WSL与双卡远端29项CPU回归通过，包含较大IPC结果、预取队列和子进程退出的控制流程。双卡真实CUDA Graph与初始LoRA验证中，两卡均完成256条生成；首个判分批次有98条错误候选，精确保留目标3题并逐条复核。最终ready文件恰好3条，原始字段不变，进程退出码0，两卡显存均回到1 MiB。

首次边界验证发现强制终止Actor会遗留vLLM EngineCore，已改为回收预取结果后调用Actor正常关闭；复验确认两卡EngineCore均关闭并释放显存。正式采集使用修复后的同一份源码。

正式续采验证：前4批生成1,024条回复，全部按每题16条调度，每卡调用上限256；新增2题。断点前27,458条解答及其全部采样元数据、既有批次记录均未变化，输入SHA256不变，temperature仍为1.5。

## 6. 提前结束与四字段最终数据集

用户认为当前覆盖已足够，要求立即结束，删除未收集到错误解答的记录，并只保留`question`、`solution`、`error_solution`、`answer`四个字段。采集停止时保存27,748题，原29,427题中有1,679题未收集成功。

最终导出命令只执行CPU数据复核，不启动生成模型：

```bash
python -m utils.finalize_error_solutions \
  --input data/openthoughts_math30k.json \
  --run-dir outputs/error_solution_qwen3_1p7b_nt_2048_20261206 \
  --output data/openthoughts_math_error_solution_20261207.json
```

输入及采样数据库保持不变；最终文件删除未收集记录与额外字段，保持所保留记录的原始顺序及原字段值。导出前对每条error_solution重新检查回复长度、最终答案及错误判定。正确、截断、格式无效或最终仍无法判分的候选均不进入交付文件。

### 最终交付

| 项目 | 结果 |
| --- | ---: |
| 清理后原输入 | 29,427题 |
| 最终保留 | **27,748题** |
| 剔除未收集记录 | 1,679题 |
| 已收集解答逐条复核 | 27,748题全部通过，额外剔除0题 |
| error_solution平均长度 | 1,037.76 tokens |
| error_solution最大长度 | 2,048 tokens |
| 文件大小 | 142,108,064 bytes |

JSON为UTF-8数组，每条记录严格只有以下字段，顺序一致：

```text
question, solution, error_solution, answer
```

文件已复制至Windows桌面：`openthoughts_math_error_solution_20261207.json`。本机WSL再次验证记录数、四字段结构、无空error_solution、无重复question，并确认SHA256与远端一致：

```text
1968edbe9c968ec71092a9a798db9143b7c3c18b6ce5e9133c89ea8d746624f4
```

最终数据中22,800题来自temperature=1.0阶段，4,948题来自temperature=1.5阶段；固定每题16条续采阶段新增290题。原始采样元数据继续保存在远端数据库中，未加入用户要求的四字段JSON。

导出工具的3项CPU检查在本机WSL和远端均通过。SwanLab同一run已记录用户提前结束及最终数据统计；生成任务已停止，两卡显存回到1 MiB。最终JSON按用户本次要求返回桌面，原始日志、SQLite与审计记录留在远端。

## 7. 先过滤超长正文，再编号拆分（本地更新，未推送GitHub）

对上一版27,748条记录中的完整`error_solution`正文，使用采集模型目录`/models/Qwen3-1.7B`的原始tokenizer重新分词；`add_special_tokens=false`，不加聊天模板、不截断文本。删除正文超过2,048 tokens的整条记录，正好2,048 tokens的保留。重新分词前的最大值为2,105 tokens，共删除10条，最终**27,738条**；这次统计的是解码后保存的正文重新编码长度，前一版统计的是生成时的token数，两者不完全等价。

过滤后按原始样本顺序，从字符串`"00001"`开始连续编号，到`"27738"`结束。两份UTF-8 JSON数组逐条对应，原始question、solution、answer与保留的error_solution均不改写。

| 文件 | 每条记录的字段 | 大小 |
| --- | --- | ---: |
| `openthoughts_math.json` | `idx, question, solution, answer` | 61,528,146 bytes |
| `openthoughts_math_error_solutions.json` | `idx, error_solution` | 82,408,413 bytes |

两份文件均小于100,000,000 bytes，各27,738条。桌面旧合并文件在新文件校验通过后移除；远端原始输入与采集状态保留，便于追溯。

所有原先使用`data/openthoughts_math30k.json`的训练配置已迁移，包含通过公共配置继承该数据集的TRA_v2及其他训练方案。数据设置为：

```yaml
controller:
  data:
    train:
      name: openthoughts_math
      path: data/openthoughts_math.json
      error_solution_path: data/openthoughts_math_error_solutions.json
```

加载器按`idx`关联，保留主文件顺序；在采样或`max_examples`截取前验证完整编号集合，拒绝编号缺失、重复、非五位字符串以及空错误解答。现有算法仍使用原`solution`，同时可以读取关联后的`error_solution`。历史采集配置中的`collection.input_path`保留原文件及其不可变指纹，不作为新训练数据入口。

本机WSL已通过8项过滤/关联检查、4项现有数据过滤回归，以及127个训练配置的继承解析检查。真实Qwen3 tokenizer在远端CPU完成全量过滤；交付检查还核对了所有保留字段的原值、顺序、两份文件的编号集合、大小、SHA256及训练加载器的实际关联结果。本次不启动训练，也不提交或推送GitHub。

## 8. 27K文件命名与统一训练入口

两份文件在项目data目录、TCPO_v1工作目录及桌面均已改名：

| 当前文件名 | 精确样本数 | 字段 |
| --- | ---: | --- |
| `openthoughts_math_27K.json` | 27,738 | `idx, question, solution, answer` |
| `openthoughts_math_error_solutions_27K.json` | 27,738 | `idx, error_solution` |

仅修改文件名，内容、五位字符串idx、顺序和SHA256保持不变。standard-OPSD、FKL、standard-FKL及TRA_v2各模型配置统一使用主文件中的原始solution，默认不关联错误解答文件：

```yaml
controller:
  data:
    train:
      name: openthoughts_math_27K
      path: data/openthoughts_math_27K.json
      drop_missing_answer: true
```

解析后的37份配置均已核对，包含12份FKL、6份standard-OPSD、3份standard-FKL和16份TRA_v2；其中包含梯度对照配置及原有双卡配置。除数据集标识、路径和去掉默认错误解答关联以外，模型、LoRA、算法、学习率、训练步数和评估参数与改名前逐项一致。本机CPU还验证了基础模型及参考模型冻结、只有LoRA adapter更新，以及两份文件的完整性和关联编号。

双卡4090使用Qwen3-1.7B及改名后的真实训练数据进行四条链路验证，每条2步、每步2题×4回复，保留LoRA rank64/alpha128、CUDA Graph、Actor/Learner逐卡共卡、同步batch、更新后adapter发布和加载。验证配置位于`tests/configs/training_dataset_27k_20261207/`；日志、检查点和逐步结果只保留在远端`tests/outputs/`，精简检查结论另行记录。本次不提交或推送GitHub。

四条实际双卡训练均已完成并通过检查：

| 算法 | 完成步数 | 每步rollout | 第1步与第2步adapter参数差的平方和 |
| --- | ---: | ---: | ---: |
| standard-OPSD | 2 | 8 | 0.000345053 |
| FKL | 2 | 8 | 0.000350094 |
| TRA_v2 | 2 | 8 | 0.005815778 |
| standard-FKL | 2 | 8 | 0.000365158 |

每条链路均确认：两张卡参与rollout、两rank Learner完成优化、adapter文件仅含LoRA参数、196个LoRA B模块非零，第二批rollout使用版本1，两个训练后评估分别加载版本1和2。四条链路使用CUDA Graph，未发生CUDA OOM；完成后两张卡均恢复1 MiB显存占用。此前本机的8项拆分/关联检查、2项实际CPU LoRA更新与冻结检查，以及37份配置的完整参数对照均通过。本次GPU结果验证的是Qwen3-1.7B双卡小规模训练路径，其他模型及原有4/8卡配置通过继承解析和参数检查，8卡规模仍由用户在目标服务器确认。

检查脚本最初引用了异步模式的`per_rank_rollout_counts`字段；同步模式不输出该字段。已改为核对实际的分卡rollout统计、双rank启动/销毁记录、优化步数、非零梯度和adapter内容。首条成功训练直接复用其已有产物完成复核，没有重复训练或修改训练算法。
