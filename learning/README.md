# MiniMind 源码学习导航

## 你最终要能做到什么

这个工程实现了一个 Decoder-only 语言模型，以及围绕它的数据处理、训练、推理、微调、偏好优化和工具调用流程。它与调用远程大模型 API 的应用项目不同：你会直接看到神经网络参数如何被训练。

本教程按“能读 Python，但未必做过大模型训练”组织。若张量切片、矩阵乘法或反向传播还不熟悉，先完成第 02、03 章的小例子；若已经熟悉，直接用实验验证理解。没有预设学习时长，按产物过关。

这里把“掌握”定义为：

- 能从一行 JSONL 追踪到某个目标 token 的 loss，写出中间张量形状。
- 能解释模型为什么看不到未来、生成为什么可以缓存 K/V。
- 能用小数据训练、保存、恢复，并分清记住训练集与泛化。
- 能说明 SFT、LoRA、DPO、PPO、GRPO 和 Agent RL 的数据及目标差别。
- 能改一个明确行为，提出可证伪的预期，再用实验判断是否正确。

## 工程总图

```mermaid
flowchart TD
    A[JSONL 文本或对话] --> B[Tokenizer 与 Dataset]
    B --> C[input_ids / labels / masks]
    C --> D[MiniMindForCausalLM]
    D --> E[Embedding → 多层 Block → Norm → lm_head]
    E --> F[logits]
    F --> G[CE / 偏好目标 / RL 目标]
    G --> H[backward → clip → optimizer.step]
    H --> I[模型权重与续训断点]
    I --> J[generate / eval_llm / API]
    J --> K[生成样本 → 奖励]
    K --> G
```

模型从训练中得到参数。推理时把 token 序列输入这些参数，计算下一个 token 的分布。训练脚本和推理服务围绕同一个模型工作；区别主要在输入、监督信号、是否计算梯度。

## 学习顺序与验收

先看 [00 学习目标与打卡表](00-学习目标.md)：它把下面各章串成 M0–M8 九个里程碑，每个都有验收清单。本机的实战过程和结论见 [实战记录与总结](../实战记录与总结.md)。

![MiniMind 源码学习流程图：先完成 01 至 05 章，再按兴趣探索 06、07 两章，最后在 08 章完成问答对照实验。第 09 章是此后的 GPU 实战。](学习流程图.png)

| 阶段 | 读什么 | 做什么 | 通过标准 |
|---|---|---|---|
| 1. 最小闭环 | [01](01-环境与最小闭环.md) | 运行环境检查和小模型前向 | 说清随机模型能运行与会回答的区别 |
| 2. 数据契约 | [02](02-文本与训练数据.md) | 打印 token、标签和 assistant 掩码 | 找到右移发生的位置，避免右移两次 |
| 3. 模型机制 | [03](03-模型源码.md) | 形状、因果性、MoE 实验 | 独立画出一个 Block 并标注形状 |
| 4. 训练闭环 | [04](04-训练与断点.md) | 过拟合一句话、保存和恢复 | loss 下降、权重改变、恢复结果可比 |
| 5. 推理闭环 | [05](05-推理与服务.md) | 比较有无缓存的输出 | 说明训练并行与生成串行的原因 |
| 6. 进阶训练 | [06](06-进阶训练.md) | LoRA 参数更新、DPO 梯度方向 | 用数据与目标解释方法选择 |
| 7. RL / Agent | [07](07-强化学习与工具调用.md) | 跟踪一次 rollout 和工具观察 | 分清环境返回与模型动作，解释掩码 |
| 8. 独立交付 | [08](08-独立实战与排错.md) | 完成小型问答模型与对照实验 | 留存配置、指标、失败例和修改证据 |
| 9. GPU 实战 | [09](09-GPU实战.md) | 官方权重对话、真实数据训练、LoRA、API 部署 | 每步都有日志和前后对照 |

## 源码导航

| 文件 | 优先阅读的符号 | 它承担的责任 |
|---|---|---|
| [lm_dataset.py](../dataset/lm_dataset.py) | `PretrainDataset`、`SFTDataset.generate_labels`、`DPODataset` | 文本转换为训练张量 |
| [model_minimind.py](../model/model_minimind.py) | `MiniMindConfig`、`MiniMindForCausalLM.forward`、`MiniMindBlock`、`Attention`、`generate` | 模型计算与原生生成 |
| [train_pretrain.py](../trainer/train_pretrain.py) | 主程序、`train_epoch` | 从随机参数学习续写 |
| [train_full_sft.py](../trainer/train_full_sft.py) | 主程序、`train_epoch` | 基于 assistant 标签训练 |
| [trainer_utils.py](../trainer/trainer_utils.py) | `init_model`、`get_lr`、`lm_checkpoint`、`SkipBatchSampler` | 初始化、调度、续训 |
| [model_lora.py](../model/model_lora.py) | `LoRA`、`apply_lora`、`merge_lora` | 低秩增量与合并 |
| [train_distillation.py](../trainer/train_distillation.py) | `distillation_loss`、`train_epoch` | 学生拟合教师分布 |
| [train_dpo.py](../trainer/train_dpo.py) | `logits_to_log_probs`、`dpo_loss` | chosen / rejected 相对偏好 |
| [train_ppo.py](../trainer/train_ppo.py) | `CriticModel`、`ppo_train_epoch` | Actor/Critic 与逐 token 优势 |
| [train_grpo.py](../trainer/train_grpo.py) | `calculate_rewards`、`grpo_train_epoch` | 同题多答的组内相对优势 |
| [rollout_engine.py](../trainer/rollout_engine.py) | `RolloutResult`、`TorchRolloutEngine`、`SGLangRolloutEngine` | 采样与旧策略 logprob |
| [train_agent.py](../trainer/train_agent.py) | `rollout_single`、`calculate_rewards`、`rl_train_epoch` | 多轮工具轨迹学习 |
| [eval_llm.py](../eval_llm.py) | `init_model`、`main` | CLI 加载、模板和解码 |
| [scripts](../scripts) | `serve_openai_api.py`、`web_demo.py`、`eval_toolcall.py`、`convert_model.py` | 服务、界面、工具测试和格式转换 |
| [train_tokenizer.py](../trainer/train_tokenizer.py) | `get_texts`、`train_tokenizer` | Byte-level BPE 词表训练，后学 |

先读调用关系，再读细节。比如先在 `train_epoch` 找到 `model(input_ids, labels=labels)`，再跳进 `forward`，沿返回的 `loss` 回到 `backward`。

## 教程与原项目的边界

教学新增内容只在本目录和根目录教程入口中；原项目只改了根目录 `.gitignore`（忽略 `dataset/*.jsonl` 和 `checkpoints/`，防止误提交 GB 级数据）。`lab.py` 默认运行 CPU、使用 64 维/2 层的小模型，保留项目模型逻辑；它不是正式训练配置。训练数据是人为写的极小样本，不代表质量评测集。

源代码事实以本地 `96de892` 为准；公式解释是对这些实现的推导；练习是建议你完成的工作。已运行的检查统一记录在 [验证记录](验证记录.md)，第 09 章的子集训练、LoRA 和 API 部署已在本机 GPU 上实测；完整数据集训练和 RL 未执行，不记作通过。

现在打开 [00 学习目标](00-学习目标.md)，从 M0 开始。
