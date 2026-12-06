# TRA_v2 算法与验证记录

2026-12-06当前配置：15组八卡实验；OLMo恢复官方原生YaRN，新增OLMo Think及Phi两组LongRoPE配置。指定的八组gain为1，包含清单第9项Phi Reasoning与第10项OLMo Think；三组Qwen3 No thinking（清单5、6、7）与OLMo Instruct的gain为20；Phi Instruct与两组Math的gain为5。按用户要求已停止双卡完整评估，本轮交付不以新的GPU测试或完整AIME结果为前提。当前设置、优先级及CPU检查见文末；前文旧gain和位置编码设置均为历史记录。

逐层修正：OLMo Instruct/Think当前通过 `olmo3_full_attention_yarn: true` 让HF训练与vLLM一样，仅8个Full层用YaRN、24个Sliding层用普通RoPE。此前仅核对独立rotary模块的cos/sin差为0，不能证明逐层训推一致；原“完全一致”结论检查不充分。修复及逐层验证见文末，使用新的 `full_only_yarn` run名称。

2026-12-04：按用户要求，已删除SwanLab项目TRA_v2中双卡服务器实验的23条run，并经API确认删除完成；7条八卡和3条独立单卡服务器记录保留。文中已删除run以历史ID标识，验证结论、服务器日志、LoRA及检查点保留。

本文的实验编号沿用历史配置文件编号，便于对应日志与SwanLab记录；当前八卡实验的运行优先级及启动命令见[启动清单](tra_v2.md)。

## Qwen2.5-Math 原生 4K 预算

实验 7 使用 Qwen2.5-Math-1.5B-Instruct，原生位置上限为 4096。按用户确认的口径，**4096 是 prompt 与回复的总和**，训练和评估均不扩展 RoPE，也不沿用 Qwen3 的 32K 评估回复预算。

通过 `controller.data.max_context_length: 4096` 启用原生预算。训练保留教师 conversation self-shot 的完整题目与角色边界；设这些不可裁剪部分长度为 I，将剩余的 `4096-I` 平分给参考解答和生成回复，只缩短参考解答。实际解答较短时，将空余位置还给回复。每题训练回复上限为 `4096-max(学生prompt长度,教师prompt长度)`；评估回复上限为 `4096-实际评估prompt长度`。截断按各条回复实际预算标记并计错。

本次数据检查覆盖全部 29,434 条训练记录：学生 prompt 最长 1787 tokens，教师不可裁剪部分最长 3556 tokens，全部可以在上述预算内运行，无需删除或截断题目。预算策略随算法状态保存，续训会核对总上下文与 prompt 上限。该可选项未设置时，实验 1–6 的行为不变。

实验 7 保持全局 32 题 × 8 回复、LoRA64/128、学习率 2e-5、C=4、tau=100、每10步 AMC23/AIME24 Avg@16；当前配置gain=20，Actor/Learner 同用 GPU 0、1，CUDA Graph 开启。已有训练的第1–50步使用旧gain=5，按用户要求从第51步切换到20，接续原有LoRA、优化器、数据游标和步数；不能将该历史当作全程gain=20的结果。

Qwen2/Qwen3 的 CPU LoRA 回归与原生预算检查均通过。双卡原生 4K 实测已正常完成 1 步优化、更新后 adapter 加载和 AMC23/AIME24 小样本评估，392 个 LoRA 张量有效、196 个 B 矩阵非零，完整 optimizer/RNG/算法状态及 CUDA Graph 经审计通过：验证记录（历史run `cprevkpa`，云端已删除）。

200 步正式实验记录在 TRA_v2 / Qwen2.5-Math-1.5B-Instruct（历史run `oawxyvvt`，云端已删除）。评估现已明确执行“截断即错误”，包括文本已出现正确答案的情况；旧评估缓存重载时也会纠正评分，保留原回复和完整性校验。启动阶段复核了完整基线的 640 条 AMC23 与 480 条 AIME24 回复：7 条及 11 条截断均原本计错，基线指标未因此改变。

实验 7–9 按用户选择启用 `learner.checkpoint.periodic_max_keep: 1`：每 10 步的 LoRA 全部保留，仅保留最新已确认的定期完整恢复状态。清理前验证新状态中的步数、optimizer、RNG，以及旧 LoRA 的副本与校验和；LoRA 位于 `eval_adapters/step_N`，没有相同评估副本时归档到 `checkpoint_adapters/step_N`。旧节点仍可加载评估，但无法精确恢复其优化器状态。日志、逐样本结果和模型目录保留。

`learner.checkpoint.max_keep` 只管理 Actor 发布的滚动池；同步训练仍须保留框架要求的至少 4 份滚动状态，以保证 adapter 交接与恢复，不能用它限制定期快照。未配置 `periodic_max_keep` 的其他实验继续保留全部定期快照。支持 reflink 的文件系统使用独立的写时复制文件保存快照，其他文件系统正常复制。实验7的旧进程最初通过同一清理函数的tmux辅助进程应用此策略；此次切换gain后，续训直接使用Learner内置策略，辅助清理进程退出，避免并发清理。

配置8、9为Qwen2.5-Math-1.5B/7B-Instruct八卡版本，当前恢复为 **原生4K总上下文、gain5、普通RoPE**；配置4–6的Qwen3 Thinking当前为 **8K训练回复 / 32K评估回复、gain5、普通RoPE**，细节见文末当前记录。采样、batch、学习率和Avg@16评估口径保持原协议。旧双卡配置7已按用户要求暂停在66步。八卡配置尚未在H800运行。

配置10为Qwen3-4B-Instruct-2507 No thinking八卡配置，与Qwen3基础No thinking采用同一训练协议：当前gain5、训练回复8K、评估回复32K、200步。最初准备时各配置曾统一使用gain20，该历史检查不代表当前gain。部署模型元数据与tokenizer检查通过：Qwen3ForCausalLM、36层、原生262144上下文、No thinking模板；252组目标线性层匹配，rank64 adapter参数132,120,576。复用此前双卡小模型验证的同一Qwen3执行路径，尚未在八卡H800实测。

正式实验第 40 步另做了 LoRA 生效审计：两种 Qwen2.5-Math 模型实际权重均匹配 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`，28 层共 196 组目标模块；rank64 的 adapter 参数量分别为 73,859,072 与 161,480,704。1.5B 的 392 个 A/B 张量相对初始状态全部变化，196 个 B 矩阵均非零。用该 adapter 在远端 CPU 上对同一输入切换开/关，末位置 logits 平均绝对差 0.127934、最大差 1.639050、KL(adapter‖base)=0.004360；再次关闭 adapter 后精确恢复 base 输出。此为单输入功能检查，不是评测指标。两张 GPU 的训练/评估策略版本均核对通过，Actor 已加载至 step48，日志未出现退回 base 的记录。

算法名称为 `tra_v2`，插件为 `TRAV2Plugin`。训练与评估统一记录到 SwanLab `qhe/TRA_v2`；`run.group` 按模型区分，实验名称同时包含编号与 Thinking 模式。GitHub 分支为 `TCPO_v1`。

## 目标与三个超参

在当前学生生成的每个回复前缀上，关闭 LoRA，用普通上下文计算初始 base 分布 $p_0$，用同题标准解答的 conversation self-shot 上下文计算教师分布 $q$。两者参数始终冻结。当前学生的概率不参与目标构造。

$$
d_i=\operatorname{clip}(\log p_{0,i}-\log q_i,-C,C),\qquad
a_t=A\ln(1+t/\tau),\qquad
u_{t,i}=\frac{p_{0,i}\exp(a_t d_i)}{\sum_jp_{0,j}\exp(a_t d_j)}.
$$

$$
\mathcal L=\mathrm{KL}(\operatorname{stopgrad}(u_t)\Vert p_\theta).
$$

| YAML 参数 | 含义 | 默认值 |
|---|---|---:|
| `algorithm.tra_v2_clip` | 直接裁剪 log 概率差的绝对值 $C$，不是 $\log C$ | 4 |
| `algorithm.tra_v2_gain` | 对数推进强度 $A$ | 公共默认5；指定配置覆盖为1，三组Qwen3 No thinking与OLMo Instruct为20，见启动清单 |
| `algorithm.tra_v2_tau` | 时间尺度 $\tau$ | 100 |

**当前15组八卡配置中，八组 $A=1$，四组 $A=20$（三组Qwen3 No thinking及OLMo Instruct），三组 $A=5$（Phi Instruct及两组Math），逐组取值见[启动清单](tra_v2.md)。下文早期gain设置属于历史验证。** $t$ 是已执行的逻辑优化步：第1步使用 $A\ln(1+1/\tau)$，第200步使用 $A\ln(1+200/\tau)$。恢复训练接续原步数，并核对超参和Thinking模式；评估不会推进时钟。旧实验7的gain修改通过留档的一次性恢复状态迁移执行；常规恢复仍拒绝超参不匹配。

三个参数均为正有限数。可在任一编号配置的 `algorithm` 下分别覆盖 `tra_v2_clip`、`tra_v2_gain`、`tra_v2_tau`；共同默认值位于 `configs/common/tra_v2_8GPU.yaml`。

实现沿用研究原型的 base/teacher 各 top256 并集：$p_0,q$ 在这个固定来源的支持集内归一化。目标保留 base 在支持集上的总质量，集合外聚合为 OTHER 桶并保留 base 总质量，优化完整的“选中 token + OTHER”Forward KL。支持集、比较方向、OTHER 质量均不依赖当前学生。

本版**没有概率 epsilon、概率 floor 或双方低概率豁免**，直接从 logits 的 log-softmax 计算概率差，避免先取 exp 再 log 的下溢。所有回复使用相同目标，没有 EOS 专项处理，也不按答对、答错或截断分流。截断在评估时计错。

这与旧研究原型的 `log(16)` 裁剪和 `1e-5` floor 不完全相同；旧的 160 步曲线不能当作本版六组正式实验的结果。推进坐标增长也不保证回复长度单调或精确满足截断率。

## 验证记录

验证日期：2026-12-03（北京时间）。**CPU 与双卡共卡验证均已通过。**

- 本机 Ubuntu CPU：8 组检查通过，覆盖精确目标公式、直接 C 裁剪、无概率 floor、低概率与数值下溢、S+OTHER Forward KL、当前学生之外的参数无梯度、真实微型 Qwen3 LoRA 更新与 adapter 重载、六份正式配置、200 步进度及断点状态兼容性。基础参数保持不变。
- 已部署的 Qwen3-1.7B、4B、8B：读取本地模型元数据、权重形状与 tokenizer，确认两种聊天模式、40960 上下文及全部七类 LoRA 目标层。rank64 可训练参数分别为 69,730,304、132,120,576、174,587,904；此项未加载模型权重或下载模型。

| 双卡实测 | 模型 | 训练回复预算 | 评估回复预算 | 正常完成 | 结果 |
|---|---|---:|---:|---|---|
| No thinking | Qwen3-1.7B | 128 | **32768** | 2 步，随后完整恢复到 3 步 | SwanLab（历史run `rx92hg5j`，云端已删除） |
| Thinking | Qwen3-1.7B | 256 | 512 | 2 步 | SwanLab（历史run `kp1b6hyc`，云端已删除） |

双卡验证每步为 3 题 × 3 回复，共 9 条，覆盖两 rank 分配不均的尾批。Actor/Learner 同用 GPU 0、1，单 batch 同步交接；两模式均完成真实 rollout、Learner 优化、LoRA 发布和 Actor 加载，以及初始/每步 AMC23、AIME24 小样本评估。每个数据集取 2 题、每题 1 回复，评估请求上限仍为 64。正式配置的 Avg@16 与完整数据集设置已在 CPU 展开检查中核对。

审计确认两组各有 392 个有限 LoRA 张量，196 个 B 矩阵均非零；完整 optimizer/RNG/算法状态有效，学习率均为 2e-5；No thinking 恢复后的策略版本为 3，Thinking 为 2，$a_t$ 均与对应步数一致。实际 CUDA Graph 捕获成功，Actor 睡眠与重新唤醒正常，两组退出码均为 0。SwanLab 最终状态及训练/评估指标均通过 API 核对。

双卡实测使用与正式配置相同的算法源码和启动脚本，缩小了 batch 和生成长度；**尚未在八卡 H800 上实测，也未在双卡上验证完整 16K 训练峰值或完成六组 200 步正式实验。** 八卡完整预算下的峰值显存、通信与吞吐由目标环境确认。

远端验证目录：`/root/projects/FrugalOPL-tra-v2-20261203`。原始日志、回复、LoRA 和恢复状态保留远端；本机仅保留派生审计结论。`tests/` 下的验证脚本、配置和产物均不提交 GitHub。

## DeepSeek 与 Olmo 的 LoRA 验证（实验 11–13）

三组均在远程单卡 **48 GB RTX 4090** 上使用正式的 **LoRA rank64/alpha128、gain20** 完成两步训练、初始及每步评估、adapter 发布与加载；vLLM 使用 CUDA Graph。每步为 GSM8K 2题×4回复，训练/评估回复上限1024，单次评估上限仍为64。正式配置保留200步、32题×8回复、训练8K/评估32K以及每10步AMC23/AIME24 Avg@16。

实际逐层匹配 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`，校验每个 A/B 矩阵的形状及训练前后变化；所有线性分支的 $2B(Ax)$ 探针均非零。另用真实训练 adapter 在 CPU float32 下对同一输入做开/关检查，再次关闭均精确恢复 base 输出。表中差值为该输入末位置 logits 的平均绝对差。

| 模型 | 层数 | LoRA投影组数 | 已更新A/B张量 | LoRA参数 | 开关logits均差 | 实测记录 |
|---|---:|---:|---:|---:|---:|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 28 | 196 | 392/392 | 73,859,072 | 0.036470 | [SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/gqxbpxfq/chart) |
| DeepSeek-R1-Distill-Qwen-7B | 28 | 196 | 392/392 | 161,480,704 | 0.056300 | [SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/ezpvxta6/chart) |
| Olmo-3-7B-Instruct | 32 | 224 | 448/448 | 159,907,840 | 0.023893 | [SwanLab](https://swanlab.cn/@qhe/TRA_v2/runs/1q7n2uyd/chart) |

核对了 vLLM 的实际模型注册与 `qkv_proj`、`gate_up_proj` 打包映射；Olmo3 在该版本由 `Olmo2ForCausalLM` 实现接入。三组 Actor 均实际加载至 step2，训练和评估策略版本一致，日志无退回 base 记录。SwanLab API 已逐点核对梯度、gain与推进幅度，三组状态均为FINISHED。

GPU监控间隔0.5秒，观察到的显存峰值37.43 GiB、最低空闲10.56 GiB，保留3 GiB安全线，保护未触发。环境为PyTorch2.10.0+cu129、Transformers5.9.0、vLLM0.19.1、DeepSpeed0.19.7。7B正式配置的Actor显存比例为0.70，给共卡Learner及交接留出空间；八卡H800峰值显存、通信与吞吐由目标环境确认。

首次启动在模型加载前因本机GSM8K为最终答案格式而停止。新增显式`record_format: answer_only`后，以已知答案的boxed文本作为测试Teacher特权参考；原始题目、答案和数据文件保持不变。CPU回归同时覆盖标准GSM8K完整解答格式、零答案、默认raw行为及截断计错。正式实验继续使用原训练集的完整`solution`；本节验证的是LoRA训练与交接链路。

Olmo在远端直接下载，三个权重分片与官方Hugging Face固定版本`6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`的SHA256逐一匹配。模型、日志、逐样本回复、LoRA和恢复状态均保留远端，本机只保存精简结论。

## 第一次长度配置更新（2026-12-04，实验8/9已由文末设置替代）

此节保留第一次调试的历史结果。实验 8、9 当时训练使用 **4096 总上下文**、评估使用 **8192 回复 tokens**，YaRN `factor=4`、原始窗口4096、`rope_theta=10000`，Actor总窗口16384。该旧配置已被文末的新配置替代，当前启动命令见[实验表](tra_v2.md)。

通过 `run.policy.hf_overrides.rope_parameters` 把同一配置传给 vLLM Actor 和 Transformers Learner，固定 base/teacher 分布也在该位置编码下计算。此处使用静态 YaRN，训练长度仍保持4K，但位置编码与旧原生4K实验不同；实验8、9使用新的运行名称，实验7的暂停状态和原生配置保留。未配置该字段的模型加载方式保持不变。接口参考[vLLM 上下文扩展文档](https://docs.vllm.ai/en/v0.22.0/features/context_extension/)，实际兼容性以本次 vLLM0.19.1 / Transformers5.9.0 实测为准。

训练的 `controller.data.max_context_length` 继续由 TRA_v2 插件保留教师 prompt 并分配回复；Actor 对训练和评估请求按自己的推理窗口检查，避免把8K评估再次压回4K。评估仍按实际回复预算判断截断，截断计错。

实验11、12显式配置训练回复8192、评估回复32768、Actor总窗口40960，保留[DeepSeek原生131072位置窗口](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/raw/main/config.json)。实验13使用相同训练/评估长度和40960推理窗口，保留[OLMo 3原生65536窗口与自带YaRN](https://huggingface.co/allenai/Olmo-3-7B-Instruct/raw/main/config.json)。两者均为完整32K回复另加prompt空间。

OLMo 3 还显式设置 `actor.engine.scheduler_reserve_full_isl: false`。在vLLM0.19.1中，默认的完整输入预留会在尚未处理prompt时检查整段输入的KV需求；滑动窗口此时尚不能回收旧块。双4090以7 GiB KV缓存运行32909-token输入时，引擎初始化和CUDA Graph捕获正常，但请求停在接收阶段，GPU保持空闲。进程栈定位到调度循环，并核对上游`can_fit_full_sequence`与缓存块计算后，改为分块申请KV；相同模型、LoRA、7 GiB缓存和长输入随后在两卡各约6.1秒完成。正式配置也保留此调度设置，启用chunked prefill。

本机CPU回归覆盖训练/评估预算分离、旧实验7的4K预算、真实微型Qwen2的YaRN/LoRA更新与adapter重载、基础权重冻结、调度参数透传及类型检查、有效卡位与非法部分共卡组合、截断计错。实际AMC23的40题及AIME24的30题逐模型检查，共350个模型/题目组合均能保留完整回复预算；其中最长prompt为400 tokens。

**五组真实模型均通过训练与长位置检查。** 短算术题评估使用正式的8K/32K回复上限；另用下面的长prompt加最多32个生成tokens，检查位置编码与KV缓存边界。后者没有强制生成完整8K/32K回复，也不是AMC/AIME准确率评测。

| 编号 | 模型 | 评估回复预算 | 长prompt tokens | 更新LoRA张量 | 训练记录 |
|---:|---|---:|---:|---:|---|
| 8 | Qwen2.5-Math-1.5B-Instruct | 8192 | 8325 | 392/392 | SwanLab（历史run `ft7l5m6i`，云端已删除） |
| 9 | Qwen2.5-Math-7B-Instruct | 8192 | 8325 | 392/392 | SwanLab（历史run `js96tomd`，云端已删除） |
| 11 | DeepSeek-R1-Distill-Qwen-1.5B | 32768 | 32878 | 392/392 | SwanLab（历史run `pmyh3bew`，云端已删除） |
| 12 | DeepSeek-R1-Distill-Qwen-7B | 32768 | 32878 | 392/392 | SwanLab（历史run `5t7r001p`，云端已删除） |
| 13 | Olmo-3-7B-Instruct | 32768 | 32909 | 448/448 | SwanLab（历史run `lg9ifjh4`，云端已删除） |

实验8、9、11、12各完成两步双Actor/双Learner同步共卡训练，验证时每步2题×2回复、训练回复上限128；7B验证配置在回合之间把冻结base换出到CPU，LoRA与optimizer保留在GPU。实验13为适配两张24 GB卡，先在GPU0上用单Actor/单Learner分时共卡、完整CPU换出完成两步训练，每步2题×1回复、训练回复上限64；再在GPU0、1上分别加载训练后的adapter完成长位置验证。正式八卡配置仍是八Actor/八Learner逐卡共卡。

全部使用rank64/alpha128、CUDA Graph，完成真实rollout、Learner优化、adapter发布和加载；逐层校验了七类线性投影的A/B形状、初始/训练后变化与base模型路径，所有B均非零。SwanLab API核对了两步梯度、推进幅度及评估平均长度，五组最终训练记录均为FINISHED。0.5秒显存采样观察到峰值22.96 GiB；结束后双卡计算进程均退出。尚未在H800八卡上运行，也未验证正式8K训练回复下的峰值显存、通信和吞吐。

OLMo两次测试卡位预检均在模型加载前拦截了部分共卡组合，未产生检查点；补齐了训练和离线评估的卡位检查。随后定位并修正上述完整输入预留问题。新增调度开关后，用最终源码重新完成实验8、13的训练及双卡长位置验证；其他模型的默认参数通路在CPU回归中核对保持一致。旧定期状态和滚动状态中的多余optimizer已清理，adapter和日志保留。实验7仍暂停在66步。

## 第二次长度配置：Math 8K/32K、Qwen3 Thinking 12K/64K（2026-12-04，已由文末无YaRN配置替代）

本节替代上文实验4–6、8–9的旧长度设置；DeepSeek、OLMo和No thinking Qwen3的配置不变。以下训练和评估长度均指**回复token上限**，另为普通/教师prompt预留8192 tokens。

| 编号 | 模型 | 训练回复 | 评估回复 | Actor总窗口 | Learner序列上限 | YaRN factor | 原始位置窗口 | rope_theta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8、9 | Qwen2.5-Math-1.5B/7B-Instruct | 8192 | 32768 | 40960 | 16384 | 10 | 4096 | 10000 |
| 4、5、6 | Qwen3-1.7B/4B/8B Thinking | 12288 | 65536 | 73728 | 20480 | 2.25 | 32768 | 1000000 |

共同配置分别为 `configs/common/tra_v2_qwen25_math_train8k_eval32k_yarn.yaml`、`configs/common/tra_v2_qwen3_thinking_train12k_eval64k_yarn.yaml`。Qwen3原始位置窗口按[官方模型说明](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/README.md)的32768处理；总窗口还包含prompt，因此缩放因子分别取40960/4096=10、73728/32768=2.25。静态YaRN在短训练输入和长评估输入上使用相同设置。

`run.policy.hf_overrides` 同时定义 `max_position_embeddings` 和 `rope_parameters`，由 vLLM Actor、Transformers Learner 及其冻结base/teacher共同读取；没有Actor专用的另一份缩放值。训练和评估可以有不同的长度上限，但位置频率保持一致。没有修改磁盘上的模型配置文件，也没有修改TRA_v2公式、EOS或基础模型参数。

Math不再继承原生4K总预算，删除了该继承带来的 `controller.data.max_context_length: 4096`，避免8K训练回复再次被压回4K。首次长输入GPU检查发现：仅覆盖RoPE参数仍会被Learner的原生4096位置检查拒绝；补齐上述共享的扩展位置上限后，CPU回归覆盖了真实Learner的16K/20K序列准备、超过训练上限时仍拒绝输入，以及微型Qwen2/Qwen3的LoRA更新、基础权重冻结与adapter重载。

五个模型均用远端已部署的真实配置构造HF与vLLM的rotary实现，比较逆频率及cos/sin。Math检查到位置40959，Thinking检查到73727；全部采样位置上的最大绝对差均为**0**。同时检查实际权重中的全部七类LoRA投影层，以及AMC23/AIME24全部70道题在各模型模板下能够保留完整回复预算。实验4–6显式保留Thinking模式，防止模型profile的默认No thinking覆盖。

所有五组继续使用200步、学习率2e-5、gain20、C=4、tau=100、rank64/alpha128、全局32题×8回复、每10步AMC23/AIME24 Avg@16和最多64条/请求。新运行名称区分了位置编码和长度预算，应从头运行；原生4K的实验7仍暂停在66步。编号与逐组启动命令见[实验启动清单](tra_v2.md)。

双卡实测使用与正式配置相同的源码和启动脚本，Actor/Learner同用GPU0、1，每步2题×2回复、训练回复上限128，两步优化后再次评估并检查Actor加载step2。Math 1.5B训练的教师prompt长4737 tokens，实际HF训练输入已越过原生4096上限。Math两组、Qwen3 1.7B/4B的短算术评估分别设置完整32768/65536回复预算；随后在两张卡上分别加载训练后的adapter，执行下表的长输入加最多32个生成tokens。长位置探针没有强制生成完整32K/64K回复，也不是AMC/AIME准确率测评。

| 编号 | 模型 | 实际推理总窗口 | 长输入tokens | 更新LoRA张量 | 双卡记录 |
|---:|---|---:|---:|---:|---|
| 8 | Qwen2.5-Math-1.5B-Instruct | 40960 | 32900 | 392/392 | SwanLab（历史run `tq10qle1`，云端已删除） |
| 9 | Qwen2.5-Math-7B-Instruct | 40960 | 32900 | 392/392 | SwanLab（历史run `fmtdrysx`，云端已删除） |
| 4 | Qwen3-1.7B Thinking | 73728 | 65648 | 392/392 | SwanLab（历史run `p3emi8ru`，云端已删除） |
| 5 | Qwen3-4B Thinking | 73728 | 65648 | 504/504 | SwanLab（历史run `xcl45dit`，云端已删除） |
| 6 | Qwen3-8B Thinking（缩短上下文） | 4096 | 未做GPU长输入检查 | 504/504 | SwanLab（历史run `71o6vxh7`，云端已删除） |

Qwen3-8B的完整72K窗口，单条BF16 KV约10.125 GiB，加权重约15.26 GiB，已超过一张24GB卡容量。其正式配置仍为12K训练回复/64K评估回复、72K总窗口；双卡验证缩小为4096总窗口、128训练回复/512评估回复，保持相同YaRN、LoRA、双Learner同步训练及共卡交接。**8B的完整窗口目前完成元数据及rotary数值一致性检查，真实64K生成仍待H800验证。**

五组均完成两步真实LoRA训练、更新后adapter发布/加载、初始及step2评估，完整optimizer/RNG状态校验通过；全部目标层的A/B张量发生变化、所有B非零，SwanLab最终FINISHED状态及梯度、推进幅度和评估平均长度已通过API核对。Math 7B、Qwen3 4B/8B的验证配置在回合之间将冻结base换出到CPU，LoRA和optimizer留在GPU；正式八卡配置仍按80GB H800逐卡共卡运行。

本次环境为PyTorch2.10.0+cu129、Transformers5.9.0、vLLM0.19.1、DeepSpeed0.19.7，全程CUDA Graph。八卡H800尚未实测，双卡也没有验证完整8K/12K训练回复的峰值显存；目标规模下的显存、通信和吞吐仍需在H800确认。失败尝试的多余optimizer已清理，验证成功后各组仅保留最新完整恢复状态，adapter、日志和逐样本结果保留远端；`tests/`验证文件不提交GitHub。

0.5秒显存采样观察到峰值23.59 GiB，全部检查完成后双卡各占1 MiB、无GPU计算进程。五份正式配置及两份共同配置的SHA256与双卡测试版本逐一匹配。实验7仍为66步、退出码130，最新完整恢复状态和LoRA保留，未恢复训练。

## 2026-12-04配置：全部停用YaRN，默认gain5，DeepSeek gain3（OLMo已由文末修正替代）

本节替代前两次YaRN长度配置；前文训练结果及运行编号作为历史记录保留。Math两组按用户新要求排至最后：7B为第11优先级、1.5B为第12优先级；逐组顺序、配置和命令见[启动清单](tra_v2.md)。

| 模型组 | gain | 训练预算 | 评估预算 | 位置编码 |
|---|---:|---|---|---|
| Qwen3系列，含Thinking及2507 | 5 | 回复8192 | 回复32768 | 模型原始普通RoPE |
| DeepSeek-R1-Distill-Qwen两组 | 3 | 回复8192 | 回复32768 | 模型原始普通RoPE |
| Qwen2.5-Math两组 | 5 | prompt+回复合计4096 | prompt+回复合计4096 | 模型原始普通RoPE |
| Olmo-3-7B-Instruct | 5 | 回复8192 | 回复32768 | 共享覆盖为default，theta500000 |

八卡共同配置的gain由20改为5，DeepSeek两组显式覆盖为3；其余算法公式、C=4、tau=100、LoRA64/128、学习率2e-5、32题×8回复、200步和每10步AMC23/AIME24 Avg@16保持原协议。新运行名称区分gain和位置编码设置。仅修改gain的模型不额外启动GPU训练。

移除了Math与Qwen3 Thinking的两份YaRN共同profile及扩展位置上限，Thinking直接继承普通8K/32K共同配置，Math继承原生4K共同配置。Math每题回复预算为4096减去实际prompt，训练同时为教师prompt留位；仍按既有预算策略缩短教师参考解答并保留题目与角色边界。旧双卡原生实验仍暂停在66步，其显式gain20与恢复状态保留。

OLMo模型文件本来携带YaRN factor8、原始窗口8192。为满足“全部去掉YaRN”，只在TRA_v2的共享policy中显式设置 `rope_parameters: {rope_type: default, rope_theta: 500000.0}`，使Actor与Learner同时关闭该缩放和attention factor；模型文件本身不改写。各模型保留原文件的 `max_position_embeddings`，未新增或增大位置窗口；Math推理窗口4096，其余推理窗口40960，包含32K回复及8K prompt。

本机WSL检查覆盖12份完整继承配置、长度预算、Math逐题教师/学生回复余量，以及真实微型Qwen2/Qwen3/OLMo3在普通RoPE下的LoRA优化、基础参数冻结与adapter重载。OLMo微型模型先保存带YaRN的配置，再通过正式的共享加载入口关闭缩放，验证重载后同样使用default RoPE。

远端对12份配置逐一加载真实模型元数据与tokenizer，检查AMC23/AIME24全部题目预算；Qwen3、Math与OLMo六组额外比较HF/vLLM的实际rotary实现。Math检查至位置4095，其他重点模型至40959，采样cos/sin差均为0，全部有效 `rope_type` 均为default。以下GPU检查重点覆盖去除YaRN后的长度边界、LoRA更新与共卡交接。

六组均完成两步真实训练、初始及step2短题评估、adapter发布与Actor重载，以及训练后adapter的双卡位置边界生成。全程rank64/alpha128、基础参数冻结、CUDA Graph；全部A/B张量相对初始化变化，所有B均非零，完整optimizer/RNG恢复状态校验通过。SwanLab六组均为FINISHED，梯度、推进幅度及评估平均长度逐点经API核对。

| 优先级 | 模型 | 长输入tokens | 生成tokens | 已更新LoRA张量 | 实测记录 |
|---:|---|---:|---:|---:|---|
| 1 | Qwen3-1.7B Thinking | 32880 | 32 / 32 | 392/392 | SwanLab（历史run `fbwvuiym`，云端已删除） |
| 2 | Qwen3-4B Thinking | 32880 | 32 / 32 | 504/504 | SwanLab（历史run `j32dyhe9`，云端已删除） |
| 3 | Qwen3-8B Thinking | 32880 | 32 / 32 | 504/504 | SwanLab（历史run `uq42ls9s`，云端已删除） |
| 4 | Olmo-3-7B-Instruct | 32908 | 32 / 32 | 448/448 | SwanLab（历史run `bd0j1xl3`，云端已删除） |
| 11 | Qwen2.5-Math-7B-Instruct | 3968 | 128 / 128 | 392/392 | SwanLab（历史run `tl71hp4e`，云端已删除） |
| 12 | Qwen2.5-Math-1.5B-Instruct | 3968 | 128 / 128 | 392/392 | SwanLab（历史run `6xvv2fu4`，云端已删除） |

Math边界为3968-token输入加128-token回复，总计4096；四条回复均截断并计错。其他模型用超过32K的输入再生成最多32 tokens，截断同样计错。该探针验证位置、KV缓存和LoRA加载路径，没有强制生成完整32K回复，也不是AMC/AIME准确率测评。

双卡每步2题×2回复、训练回复上限128；Math、Qwen3 1.7B/4B使用两Actor/两Learner逐卡共卡。Qwen3-8B在4096推理窗口、512评估回复预算下完成两步训练，再在两张卡上各以40960推理窗口加载该adapter完成32K以上输入测试。OLMo为适配24GB显存，在GPU0上单Actor/单Learner分时共卡并完整CPU换出，每步2题×1回复、回复上限64；随后在两张卡上分别加载训练后的adapter完成长位置测试。正式八卡仍为八Actor/八Learner逐卡共卡，训练回复上限按实验表执行。

本次环境为PyTorch2.10.0+cu129、Transformers5.9.0、vLLM0.19.1、DeepSpeed0.19.7。0.5秒采样观察到峰值22.95 GiB；结束后双卡各1 MiB、无GPU计算进程。测试仅保留各组最新完整恢复状态，adapter与日志保留远端；原生双卡旧实验仍暂停在66步。原模型配置文件SHA256保持不变，12份正式配置及两份共同配置与双卡测试版本逐一匹配。原始轨迹、模型和检查点不回传本机，测试文件不提交GitHub。

八卡H800尚未运行，完整8K训练回复下的峰值显存、通信和吞吐需在目标环境确认。仅修改gain的DeepSeek及Qwen3 No thinking配置没有重复GPU训练；本次验证重点是停用YaRN后的预算、位置编码和执行链路。

## 2026-12-05配置：OLMo原生YaRN、Phi LongRoPE及15组八卡清单

本节的位置编码设置继续沿用，gain以2026-12-06更新为准。完整15组表格和每组命令见[八卡启动清单](tra_v2.md)。三组Qwen3 Thinking（配置4、5、6）、Qwen3-4B-Instruct-2507（配置10）、DeepSeek两组（配置11、12）、OLMo Think（配置14）及Phi Reasoning（配置16）的gain均为1；三组Qwen3 No thinking基座（配置1、2、3）与OLMo Instruct（配置13）的gain为20；Phi Instruct与Math两组保持5。清单第9、10项此前已由5降为1，各次修改均同步更新运行名称和Redis前缀；OLMo两组逐层修正后使用新的 `full_only_yarn_gain20` / `full_only_yarn_gain1` run。

优先级为：Qwen3三组Thinking → 2507 → Qwen3三组No thinking → Phi Instruct → Phi Reasoning → OLMo Think → OLMo Instruct → DeepSeek 7B/1.5B → Math 7B/1.5B。配置文件编号保留历史编号，新模型依次为14（OLMo Think）、15（Phi Instruct）、16（Phi Reasoning），与优先级编号分开。

### OLMo两组：保留官方原生YaRN

| 字段 | Instruct与Think当前设置 |
|---|---:|
| 原始上下文 | 8192 |
| YaRN factor | 8.0 |
| 模型位置上限 | 65536 |
| RoPE theta | 500000 |
| Sliding window | 4096 |
| attention_factor | 1.2079441541679836 |
| beta_fast / beta_slow | 32 / 1 |
| 训练回复上限 | 8192 |
| 评估回复上限 | 32768 |
| Actor执行窗口（含prompt） | 40960 |
| Learner序列上限（含教师prompt） | 16384 |

来源为[Instruct官方配置](https://huggingface.co/allenai/Olmo-3-7B-Instruct/blob/main/config.json)与[Think官方配置](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/config.json)。`configs/common/olmo3_native_yarn.yaml`显式写入这些官方参数，由共享 `run.policy.hf_overrides`同时传给Actor和Learner；不改写模型文件。另通过 `run.policy.olmo3_full_attention_yarn: true` 指定HF逐层应用：第4、8、12、16、20、24、28、32层使用YaRN，其余24个Sliding层使用theta500000的普通RoPE，attention scaling为1。40K是本实验执行上限，模型本身仍保留65536位置上限和factor8参数。

两个模型分别使用自己下载目录中的tokenizer和chat template。Think不能借用Instruct的system；检查以实际发布的 `chat_template.jinja` 为准，而非手写模型卡里的示例。训练/评估问题提示词仍用项目现有 `KL_OPSD_STUDENT_PROMPT`。OLMo没有Qwen式可切换的Thinking模板参数，其推理由Think检查点和原生模板决定。

### Phi两组：官方LongRoPE长分支与融合LoRA

[Phi-4-mini-instruct配置](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/config.json)与[Phi-4-mini-reasoning配置](https://huggingface.co/microsoft/Phi-4-mini-reasoning/blob/main/config.json)均为Phi3架构，原始位置窗口4096、模型上限131072、theta10000、partial_rotary_factor=0.75，每组48个LongRoPE频率因子；不是YaRN。本实验训练回复8192、评估回复32768、Actor总窗口40960、Learner序列上限16384；保留模型的128K归一化，不用40K执行上限重新计算缩放。

需显式处理两个库的分支选择差异：[vLLM 0.19.1](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/layers/rotary_embedding/phi3_long_rope_scaled_rope.py)在运行窗口超过4096时从首token起固定使用long_factor；[Transformers 5.9](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/modeling_rope_utils.py)会按当前输入长度选择short/long。Instruct官方short_factor为全1，与long_factor不同；Reasoning的两组因子本来就相同。因此，仅同时读取原模型配置，并不能保证Instruct短训练样本与长窗口Actor的编码一致。

`configs/common/phi4_mini_longrope.yaml`保留官方long_factor，并在共享配置中令short_factor引用同一组官方长频率，明确让HF也固定采用长分支。**这是对Instruct短分支选择的对齐，不是声称原始short_factor未改动。** Actor和Learner都读取该共享配置，原始模型文件不改写。保留factor32、original_max_position_embeddings4096及128K位置上限；不添加YaRN或自拟频率。Reasoning原始两组因子已相同，数值保持一致。

Phi的HF权重使用融合投影，LoRA目标为 `qkv_proj、o_proj、gate_up_proj、down_proj`，不是Qwen的七个拆分层名。两个正式Phi profile均设置该列表；使用Transformers/vLLM内置Phi3实现，保持trust_remote_code=false。两组使用各自原生模板，Reasoning模板自动提供其数学专家system；评估采样继续沿用项目temperature0.6、top_p0.95与Avg@16。

### 本轮检查与停止状态

- 本机WSL解析全部15份完整继承配置，核对gain、模式、训练/评估预算、8卡共卡、单batch同步、200步、每10步评估、LoRA64/128、学习率2e-5、SwanLab项目、唯一run名称/Redis前缀/分布式端口，以及15组命令与优先级一一对应。
- 仅下载配置、模板及权重索引等小型元数据，没有下载模型权重到笔记本。用真实架构在meta设备构造模型，逐项核对目标投影在官方权重索引中存在、LoRA形状及基础参数冻结。
- OLMo Instruct/Think各224组投影，rank64参数159,907,840；Phi Instruct/Reasoning各128组投影，rank64参数92,274,688。真实微型Phi完成两步LoRA更新，基础参数逐项保持不变，adapter保存/重载后的logits精确一致。
- 在服务器CPU上比较独立的HF/vLLM rotary模块，OLMo两组YaRN、Phi两组LongRoPE在采样位置上的cos/sin最大绝对差均为 **0**。该项旧检查没有追踪OLMo每层实际选用的模块，不能证明其逐层一致；后续发现的24个Sliding层分歧及修复见下节。Phi的短输入不会再切回另一组频率。

CPU记录位于本机 `tests/outputs/tra_v2_native_profiles_20261205/cpu.json`，位置编码对照位于双卡服务器 `tests/outputs/tra_v2_native_profiles_20261205/rotary.json`。测试代码、元数据与原始日志不提交GitHub。

用户改变要求前，OLMo恢复原生YaRN的短训练已完成两步：448/448个LoRA张量变化、224个B非零，Actor成功加载step2，优化器/RNG及SwanLab标量核对通过。这是执行链路验证。随后启动的完整AIME24 Avg@16已按用户要求中止，双卡显存回落至各1 MiB；没有新的完整480条AIME结果，也没有继续运行长位置GPU探针。

本轮不再进行GPU训练或评估。新增三组配置尚未在真实GPU上验证adapter加载、完整8K训练或H800八卡峰值、通信与吞吐；元数据和CPU通过不等同于这些验证完成。旧Qwen2.5-Math双卡实验仍暂停在66步，未恢复训练。

### OLMo逐层YaRN修复：仅Full Attention启用

逐层审计发现：[Transformers5.9.0原生OLMo3](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/olmo3/modeling_olmo3.py)把同一组YaRN位置编码传给全部32层，而[vLLM0.19.1](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/models/olmo2.py)只在8个Full层使用YaRN、24个Sliding层使用普通RoPE。旧的独立rotary模块数值检查没有覆盖这一分歧，不能作为完整训推一致的证据。

当前共享profile通过 `olmo3_full_attention_yarn: true` 选择 `utils/olmo3_layerwise_rope.py` 的HF兼容加载类。HF原有层结构、权重名及前向计算保留：每次模型前向计算一组Full YaRN和一组Sliding普通RoPE，在每个attention调用前按 `attention_type` 选择。普通RoPE使用theta500000、attention scaling=1；YaRN保留官方factor8和attention_factor约1.207944。只有按1起算的第4、8、12、16、20、24、28、32层使用YaRN。

Learner与独立Teacher本来就通过 `policy_model_factory` 加载模型；LoRA学生、关闭adapter后的固定初始学生及特权教师均使用这一修复。没有修改已安装的Transformers/vLLM包，没有全参数训练或基础权重变更。每次前向的两套位置编码独立保留，梯度检查点重算不依赖可被其他teacher前向覆盖的缓存。

验证已在本机WSL和服务器CPU完成：

- 按真实模型的32层排列、128维head和官方YaRN参数构造微型OLMo3，通过正式factory加载，附加LoRA64/128；逐层观察确认8个Full层用YaRN、24个Sliding层用普通RoPE。
- 正式BF16加载路径的32层真实CPU前向同样通过，Full/Sliding两套inv_freq均保留float32，位置编码按实际隐藏状态转为BF16。
- 与“原生HF模型在Sliding层独立计算普通RoPE”的参考前向比较，logits精确一致；载入原始base无权重缺失，参数名称不变。
- 关闭梯度检查点、非重入检查点、重入检查点三种模式各训练两步；梯度及更新相互一致，224个LoRA B均非零，基础参数逐项保持不变。穿插不同位置的冻结teacher前向后再反向重算，也保持一致。
- 三种模式的adapter保存/重载后logits精确一致；关闭adapter后的冻结初始学生输出保持初始值。检查点仍是原始基座路径加原有LoRA张量格式。
- 对照服务器实际安装的vLLM逐层Attention构造器，CPU替身仅替换GPU权重分配、attention后端和TP接口，保留真实RoPE选择和频率实现。全部32层在float32及bfloat16下的采样cos/sin最大绝对差均为 **0**，采样位置覆盖0、1、4095、8191、8192、16384、32768、40959。

本机记录在 `tests/outputs/olmo_layerwise_fix_20261205/cpu.json`，服务器记录在同名路径。本轮未启动GPU引擎或GPU训练，没有重新评估AIME准确率；逐层位置编码一致不表示不同推理后端的完整模型logits必然逐位相同。H800八卡峰值、吞吐及完整8K训练仍未由本轮测试覆盖。

OLMo Instruct保持gain20、Think保持gain1；均继续训练回复8K、评估回复32K。运行名称及Redis前缀改为 `full_only_yarn_gain20` / `full_only_yarn_gain1`，以区分旧的全层YaRN Learner结果。部署时须同时更新源码和配置，再用启动清单中的相应命令从头启动；原有进程不会自动载入修复，也不将旧的优化器状态作为本次修复后的精确续训状态。

### 2026-12-06：OLMo-3-7B-Think独立复核

本次单独使用Think的官方config、权重索引及chat_template.jinja元数据快照作为输入，重新执行验证，没有把Instruct的测试结果直接视为Think已通过。Think的32层排列为三层Sliding加一层Full，完整模型LoRA目标为224组投影、rank64参数159,907,840；正式配置为gain1、Thinking=true、训练回复8K、评估回复32K，逐层修复开关已启用。

模板核对确认Think原生会在生成前缀末尾预填 `<|im_start|>assistant\n<think>`，使用自己的system；项目保留该前缀，没有借用Instruct的裸assistant前缀，也没有添加Qwen式空think关闭段。

本机WSL及服务器CPU检查均通过：从Think元数据缩小通道构造32层微型模型，保留实际128维head、原生YaRN参数和完整层类型，经正式factory加载，确认8个Full层使用YaRN、24个Sliding层使用普通RoPE。服务器已安装的vLLM逐层构造器（仅GPU权重分配、attention后端和TP接口使用CPU替身）与修复后的HF在32层、FP32/BF16采样位置上的cos/sin最大差为0。正式BF16加载前向、独立参考logits、三种梯度检查点模式、两步LoRA更新、基础权重冻结、固定初始学生输出和adapter重载均通过；各模式224个LoRA B均非零。

Think复核未发现需要追加修改的生产代码或配置。原始CPU记录保留各执行机器的 `tests/outputs/olmo_think_layerwise_audit_20261206/cpu.json`，验证脚本位于tests中，不提交GitHub。本轮未加载真实7B权重做GPU训练或完整评测；旧进程仍需要更新源码和配置后重启，才会采用full_only_yarn修复。

SwanLab API复核：旧Think八卡run i62bybez（名称含native_yarn_gain5）已为ABORTED；截至本次核对，未发现新的Think full_only_yarn运行记录。本轮没有启动新的GPU任务。
