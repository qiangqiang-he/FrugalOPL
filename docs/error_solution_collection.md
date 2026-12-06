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

### 已完成验证与当前状态（2026-12-06）

- CPU验证覆盖错误/正确/截断/判分异常过滤、逐题重试、16000题与1000题切换边界、进度恢复、每卡256条限制，以及判分进程卡死后的回收与恢复。
- 双卡真实CUDA Graph与初始LoRA路径验证通过，每卡256条，共512条；250条正确、95条截断、2条判分异常均丢弃，165条可判定错误的候选中为39道题各保留1条。39条均逐条复核通过，原始字段保持不变。
- 全量29,427题提示词预检通过，最长1771 tokens，与2048-token回复之和低于8192上下文上限。
- 正式收集已在远端tmux会话`error-solution-collect-20261206`启动。全量收集尚未完成，不能将上述64题验证结果视为全量覆盖率。
- 首轮收集8,260题；第二轮新增3,464题，累计11,724题。第三轮在累计12,616题时遇到符号判分卡住，加入独立进程超时保护后已从断点恢复。恢复验证确认原12,616条解答及其采样次数全部保持不变，后续批次已正常推进。

此次仅做数据准备；用户后续实验限定Qwen3-8B No thinking、训练回复4K、评估回复32K、100 steps，具体训练配置另行准备。
