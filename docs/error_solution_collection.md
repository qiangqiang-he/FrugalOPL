# error_solution 数据准备

## 训练集清理（2026-12-06）

已从 `data/openthoughts_math30k.json` 删除7条answer为空的记录，29,434条变为 **29,427条**。非空答案（含数值0）保留，其余记录的question、answer、solution及顺序均不变。本机与双卡服务器的清理后SHA256一致：

```text
24ccf2ee18d7946d30b0fab5dc66f70050918fd03651c3cad8fdb9794ba102c7
```

删除记录仅保存在各执行机器的 `tests/outputs/answer_cleanup_20261206/removed_records.json` 供审计，不再进入训练数据。后续错误解答收集以清理后的29,427题为输入。

## 收集协议

使用初始Qwen3-1.7B No thinking，最大回复2048 tokens；问题提示词沿用项目训练模板，不向生成模型展示标准答案或原solution。每题保留一条error_solution：必须正常结束、未截断、能提取最终boxed答案，且按项目答案比较器判错。正确、截断及缺少最终答案的回复均不写入该字段。

初始及后续轮次对尚未收集到错误解答的题每次生成1条；当剩余题数不足1000时改为每题生成8条，选择其中第一条符合条件的错误回复。已经收集成功的题不再生成。使用独立种子重新采样，并保存进度以便断点恢复。

此次仅做数据准备；用户后续实验限定Qwen3-8B No thinking、训练回复4K、评估回复32K、100 steps，具体训练配置另行准备。
