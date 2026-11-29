# 09：在 RTX 5060 Ti 上实战

前面各章用 64 维小模型讲机制，本章用**正式配置**（768 维、8 层、约 64M 参数）和**真实数据**动手。四个任务对应 [学习目标](00-学习目标.md) 的 M1、M4、M5、M6：

| § | 任务 | 本机实测耗时 | 产物 |
|---|---|---|---|
| 1 | 用官方权重对话 | 下载约 8 分钟，推理即时 | `out/full_sft_768.pth` |
| 2 | 用真实数据子集从零训练 pretrain → SFT | 预训练 10 分钟 + SFT 7 分钟 | `out/my_pretrain_768.pth`、`out/my_sft_768.pth` |
| 3 | LoRA 改模型“身份” | 训练 72 秒 | `out/lora_pomelo_768.pth`（0.8MB） |
| 4 | 部署 OpenAI 兼容 API | 启动约 10 秒 | 能被任何 OpenAI SDK 调用的服务 |

本章所有命令都在本机（Windows 11、RTX 5060 Ti 16GB、`learning/.venv-gpu`，代码 `96de892`）实际跑过，输出摘录来自 `learning/artifacts/gpu/` 下的日志。生成内容带随机采样，你的输出措辞会不同，但现象应当一致。

先按 [01 章 §2](01-环境与最小闭环.md) 建好 `.venv-gpu`。下文 `$py` 指代该解释器，在 PowerShell 里先执行一次：

```powershell
# 从仓库根目录执行
$py = (Resolve-Path learning\.venv-gpu\Scripts\python.exe).Path
```

## 1. 用官方权重对话（M1）

### 下载

```powershell
& $py -X utf8 -B learning/download_data.py full_sft_768.pth
```

[download_data.py](download_data.py) 从 ModelScope 下载：文件名以 `.pth` 结尾的存到 `out/`，其他存到 `dataset/`。官方权重 `full_sft_768.pth` 大小为 137,683,346 字节，下载后核对一下。

### 对话

```powershell
& $py -X utf8 -B eval_llm.py --weight full_sft --max_new_tokens 200
```

启动后输入 `0` 自动测试 8 个内置问题，输入 `1` 自己提问（直接回车退出）。实测输出摘录：

```text
Model Params: 63.91M
💬: 请用Python写一个计算斐波那契数列的函数
🧠: 以下是一个使用递归方法计算斐波那契数列的函数：
    def fibonacci(n): ... fib_seq.append(next_value) ...
[Speed]: 100.95 tokens/s
```

观察要点：

- 64M 参数的模型能写出可运行的代码，但事实性问题经常出错。例如解释“天空为什么是蓝色”时，它说“大气中的水蒸气是蓝色的”。小模型学到的是语言形式，知识储备很有限。
- 速度约 100 tokens/s。`eval_llm.py` 在 CUDA 上会把模型转为 half。
- 想看预训练模型（只会续写、不会对话）是什么样，可以下载 `pretrain_768.pth` 并加 `--weight pretrain`。`eval_llm.py` 看到权重名里有 `pretrain` 时不套聊天模板，只在 prompt 前面加 BOS。

## 2. 用真实数据从零训练（M4）

完整的 `pretrain_t2t_mini.jsonl`（1.2GB）+ `sft_t2t_mini.jsonl`（1.7GB）一个 epoch 要数小时。先用前 50MB 的子集跑通整条链路，确认没问题再放大。

### 下载子集

```powershell
& $py -X utf8 -B learning/download_data.py pretrain_t2t_mini.jsonl --mb 50 --name pretrain_50mb.jsonl
& $py -X utf8 -B learning/download_data.py sft_t2t_mini.jsonl --mb 50 --name sft_50mb.jsonl
```

`--mb 50` 用 HTTP Range 只下载前 50MB，并丢掉末尾被截断的半行。实测得到 70,903 条预训练文本和 18,333 条 SFT 对话。想要完整数据集，去掉 `--mb` 和 `--name` 即可。

### 预训练：从随机参数学续写

训练脚本的默认路径都相对 `trainer/` 目录，必须先进入这个目录：

```powershell
Push-Location trainer
& $py -X utf8 -B train_pretrain.py --data_path ../dataset/pretrain_50mb.jsonl --save_weight my_pretrain --epochs 1 --log_interval 100 --save_interval 500
Pop-Location
```

其余参数都用默认值：`hidden_size=768`、8 层、`max_seq_len=340`、`batch_size=32`、`accumulation_steps=8`（有效 batch 256）、`lr=5e-4`、bf16。

实测：2216 步，596 秒（约 10 分钟），GPU 利用率约 98%，整机显存约 9.2GB / 16GB。

```text
Epoch:[1/1](100/2216),  loss: 7.2084
Epoch:[1/1](1000/2216), loss: 4.7909
Epoch:[1/1](2000/2216), loss: 3.5676
Epoch:[1/1](2216/2216), loss: 4.1025
```

单个 batch 的 loss 会上下波动，看趋势，别看某一步的值。随机初始化时 loss 约为 `ln(6400) ≈ 8.76`，即在 6400 个 token 里瞎猜。降到 4 左右，说明模型已经掌握了不少常见的词语搭配。

### SFT：学会对话格式

```powershell
Push-Location trainer
& $py -X utf8 -B train_full_sft.py --data_path ../dataset/sft_50mb.jsonl --from_weight my_pretrain --save_weight my_sft --epochs 1 --log_interval 100 --save_interval 500
Pop-Location
```

`--from_weight my_pretrain` 让 `init_model` 加载 `out/my_pretrain_768.pth`。默认 `max_seq_len=768`、`batch_size=16`、`lr=1e-5`。

实测：1146 步，397 秒（约 7 分钟），loss 第 100 步 3.78 → 末步 2.61。SFT 的 loss 只统计 assistant 回复部分，不能和预训练 loss 直接比较（见 [08 章 §2](08-独立实战与排错.md)）。

### 对比两个阶段

```powershell
& $py -X utf8 -B eval_llm.py --weight my_pretrain --max_new_tokens 100
& $py -X utf8 -B eval_llm.py --weight my_sft --max_new_tokens 100
```

实测对比（第一个是预训练模型，第二个是 SFT 后的模型，输入 `1` 后手动提问）：

```text
my_pretrain  为什么天空是蓝色的 → ？
my_pretrain  秋天来了，        → 秋天的秋天，是一道小季节的季节。今天的天气预报为：冬天，明天下雨……
my_sft       为什么天空是蓝色的 → 金属的边界是蓝色的，其下雨是蓝色的，其中绿色则是红色……
my_sft       你是谁？           → 我是由jingyaogong赠送一杯热咖啡的口感。
```

观察要点：

- 预训练模型只会**续写**：问句后面补一个“？”就算写完了，因为它根本不知道“回答”是什么。
- SFT 后，模型学会了**对话格式**：它会接着问题作答，还从 SFT 数据里学到了“我是由 jingyaogong……”这个身份。但内容几乎全错，因为 7 万条文本、17 分钟训练远远不够积累知识。
- 和 §1 的官方权重对比：同样的结构和参数量，差别全在数据量和训练时长。官方模型用了完整数据集和多个 epoch。要提升效果，就扩大数据、增加 epoch，并保持 `--from_resume 1`。

### 断点续训

训练过程中按 `Ctrl+C` 中断，再在原命令后面加 `--from_resume 1` 重新运行。日志会出现 `跳过前N个step，从step N+1开始`。

实测（`--save_interval 50`，跑到第 75 步时中断，然后续训）：

```text
第一次：  (50/2216) loss 7.3392   (75/2216) loss 7.2426   ← 在这里中断
续训：    Epoch [1/1]: 跳过前50个step，从step 51开始
          (75/2216) loss 7.2463
```

续训从最后一次保存的第 50 步接上，第 51–75 步重新训练了一遍。两次在第 75 步的 loss 很接近但不完全相同，因为 GPU 上 bf16 和部分 CUDA 算子本身不是严格确定的。所以 `save_interval` 越小，中断时损失的进度越少，但保存越频繁，耗时也越多。续训读取的是 `checkpoints/my_pretrain_768_resume.pth`，里面有模型、优化器、epoch 和 step。`out/my_pretrain_768.pth` 只有 half 精度的权重，只能用来推理或作为下一阶段的起点。

### 放大规模的建议

- 用完整 mini 数据集时，提高 `--save_interval`，并始终带上 `--from_resume 1`，中断了也不怕。
- 显存不够就先减 `--batch_size`，同时增大 `--accumulation_steps`，保持有效 batch 不变。
- `--use_compile 1` 能加速，但 Windows 上 `torch.compile` 需要额外的编译工具链，先不开。

## 3. LoRA：改出自己的模型（M5）

目标：只训练不到 1% 的参数，让官方模型自称 “Pomelo”。

### 准备数据

```powershell
& $py -X utf8 -B learning/download_data.py lora_identity.jsonl
& $py -X utf8 -B learning/make_identity_data.py --name Pomelo --author "a MiniMind learner" --author_zh "一位 MiniMind 学习者"
```

[make_identity_data.py](make_identity_data.py) 把官方 91 条英文身份问答里的 `MiniMind` / `Jingyao Gong` 换成你给的名字，再加 10 条中文问答（重复 3 遍），输出 121 条到 `dataset/lora_my_identity.jsonl`。名字可以换成你自己的。

### 训练前先记录基线

```powershell
& $py -X utf8 -B eval_llm.py --weight full_sft --max_new_tokens 80
```

输入 `1`，依次问“你是谁？”“Who are you?”“介绍一下你自己”“请问你的开发者是谁？”。实测基线中，官方模型的身份认知很混乱：

```text
你是谁？        → 我是由jingyaogong创建的高效小参数AI模型……
Who are you?   → As a language model, I am Qwen, a large language model created by Alibaba Cloud.
介绍一下你自己  → 我是一个通义千问，是阿里巴巴集团旗下的通义实验室研发的超大规模语言模型。
```

小模型的 SFT 数据里混有其他模型的自我介绍，它就跟着“认错人”。这正是 LoRA 身份微调要解决的问题。

### 第一次训练：默认超参数（欠拟合）

```powershell
Push-Location trainer
& $py -X utf8 -B train_lora.py --data_path ../dataset/lora_my_identity.jsonl --lora_name lora_pomelo --epochs 10 --batch_size 16
Pop-Location
```

日志开头：

```text
Trainable Params: 63.912M      ← init_model 打印的，此时还没冻结
LoRA 参数量: 0.393 M            ← 真正训练的参数
LoRA 参数占比: 0.61%
```

实测 24 秒，loss 2.65 → 1.40。测试时“你是谁？”已经答“我是 Pomelo”，但 “Who are you?” 答成了一段胡言乱语。默认 `lr=1e-4` 加 80 步，不足以稳定改写行为。

### 第二次训练：调大学习率和轮数

```powershell
Push-Location trainer
& $py -X utf8 -B train_lora.py --data_path ../dataset/lora_my_identity.jsonl --lora_name lora_pomelo --epochs 20 --batch_size 16 --learning_rate 5e-4
Pop-Location
```

实测 72 秒，loss 1.74 → 0.18。同名 `--lora_name` 会覆盖上一次的 adapter。

除了 `out/lora_pomelo_768.pth`，脚本还会通过 `lm_checkpoint` 在 `checkpoints/` 下写一份完整模型（138MB）和续训文件（280MB）。预训练的续训文件更大，约 790MB，因为含 AdamW 状态。多做几次实验后记得清理这个目录。

### 加载 LoRA 测试

```powershell
& $py -X utf8 -B eval_llm.py --weight full_sft --lora_weight lora_pomelo --max_new_tokens 80
```

实测：

```text
你是谁？            → 我是Pomelo，一个由一位 MiniMind 学习者训练的小模型。
介绍一下你自己       → 您好，我是 Pomelo，一个由 a MiniMind learner 开发的人工智能助手……
请问你的开发者是谁？  → 您好，我是 Pomelo，一个由 a MiniMind learner 开发的人工智能助手……   ← 训练集里没有这个问法
```

### 代价：通用能力下降

用同一个 LoRA 问“为什么天空是蓝色的”，回答变成“人类眼睛需要光线才能进行光合作用”这类胡话；写斐波那契函数仍然正常。121 条同质数据加上较高的学习率，会把模型往“自我介绍”方向推。缓解办法：

- 在 LoRA 数据里混入几百条通用 SFT 对话（可以从 `sft_50mb.jsonl` 里抽），让模型别忘了别的本领；
- 降低学习率或 rank，用更少的步数达到目标；
- 固定一组“通用能力测试题”，每次训练前后都跑一遍，用对比说话。

这就是 [08 章](08-独立实战与排错.md) 要求的“一次只改一个变量、用对照实验判断”的实际样子。

### 理解检查

- adapter 文件只有 0.8MB：它只保存每个方阵 Linear 上的 A、B 两个小矩阵和 `scaling`。默认配置下 `q_proj`（768→768）和 `o_proj`（768→768）被注入；`k_proj`、`v_proj` 是 768→384（GQA），不是方阵，所以不注入。
- 加载时必须同时有 `full_sft_768.pth`：LoRA 是加在基础权重上的增量，`forward = 原 Linear(x) + B(A(x)) × scaling`。

## 4. 部署 OpenAI 兼容 API（M6）

### 启动服务

服务脚本用 `../model`、`../out` 这样的相对路径，必须在 `scripts/` 目录里启动：

```powershell
Push-Location scripts
& $py -X utf8 -B serve_openai_api.py --weight full_sft --lora_weight lora_pomelo
```

看到 `Uvicorn running on http://0.0.0.0:8998` 就是启动成功了。日志里的参数量是 64.31M，即 63.91M 基础模型加 0.39M LoRA。端口 8998 写死在脚本里。停止服务按 `Ctrl+C`，再执行 `Pop-Location`。

### 调用

另开一个终端，从仓库根目录执行：

```powershell
& $py -X utf8 -B learning/api_client.py "你是谁？" "Who are you?"
& $py -X utf8 -B learning/api_client.py "一加一等于几？" --no_stream
```

实测：

```text
💬: Who are you?
🧠: I am Pomelo, an AI assistant developed by a MiniMind learner. How can I assist you today?
```

### 本机踩到的三个坑

[api_client.py](api_client.py) 已经处理了下面这些问题，自己写客户端时要注意：

| 现象 | 原因 | 解决 |
|---|---|---|
| openai SDK 报 `InternalServerError: Error code: 502`，服务端日志里没有这次请求 | 本机开着系统代理 `127.0.0.1:7897`，httpx 会读取 Windows 注册表里的代理设置，把发往 localhost 的请求也转给代理 | 设置环境变量 `NO_PROXY=127.0.0.1,localhost`（客户端脚本里已默认设置） |
| 非流式调用时，SDK 返回字符串，报 `'str' object has no attribute 'choices'` | 服务端 `ChatRequest` 默认 `stream=True`；SDK 不流式时不发送 `stream` 字段，结果服务端返回了 SSE 流 | 调用时显式传 `stream=False` |
| 命令行 `curl` 发中文提问返回 400 `There was an error parsing the body` | Windows 命令行传参时，中文被转成本地代码页，JSON 损坏 | 用 Python 客户端，或者把请求体写进 UTF-8 文件，用 `curl --data-binary "@body.json"` 发送 |

英文提问用 curl 测试是没问题的：

```powershell
curl.exe -s http://127.0.0.1:8998/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"minimind\",\"messages\":[{\"role\":\"user\",\"content\":\"Who are you?\"}],\"max_tokens\":60,\"stream\":false}'
```

### 理解检查

在 [serve_openai_api.py](../scripts/serve_openai_api.py) 里找到：

- 流式分支怎么把 `model.generate` 放进后台线程，再通过 `Queue` 把一个个 token 交给 `StreamingResponse`；
- 非流式分支什么时候 `do_sample=False`（`temperature=0` 时）；
- `parse_response` 怎么把 `<think>` 推理内容和 `<tool_call>` 工具调用从回答里拆出来。

## 常见问题

| 现象 | 先查什么 |
|---|---|
| `FileNotFoundError: ../dataset/...` 或 `../out/...` | 当前目录对不对：训练脚本在 `trainer/` 里运行，服务在 `scripts/` 里运行，`eval_llm.py` 在仓库根目录运行 |
| `size mismatch` 加载权重失败 | `--hidden_size`、`--num_hidden_layers`、`--use_moe` 与训练时是否一致；权重文件名里不记录层数 |
| LoRA 加载后没有效果 | `--lora_rank` 是否与训练时一致（默认 16）；`--weight` 是否是训练 LoRA 时用的那个基础权重 |
| `torch.cuda.is_available()` 是 False | 是否用了 `.venv-gpu` 里的 Python；torch 版本号是否带 `+cu128` |
| `CUDA out of memory` | 先减 `--batch_size`，再减 `--max_seq_len`；关掉其他占显存的程序 |
| 读 JSONL 报 `_batch_setitems` | 用了 Python 3.14，换成 `.venv-gpu`（3.13） |
