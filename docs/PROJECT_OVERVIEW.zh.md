# GuppyLM 项目详解

> 一个约 870 万参数（8.7M）的微型语言模型，从零训练，扮演一条名叫 Guppy 的小鱼。
> 它的目标是**证明"训练自己的语言模型"并不神秘**：无需博士学历、无需 GPU 集群，一个 Colab Notebook、几分钟即可完成数据生成 → 分词器 → 模型 → 训练 → 推理的全流程。

本文档面向希望读懂、改造或复用该项目的开发者，逐层讲解架构、数据、训练、推理与浏览器部署。

---

## 1. 项目概览

| 项 | 值 |
|---|---|
| 参数量 | 8,726,016（约 8.7M） |
| 模型类型 | 从零实现的 Vanilla Transformer（仅解码器，因果 LM） |
| 层数 | 6 |
| 隐藏维度 d_model | 384 |
| 注意力头数 | 6（head_dim = 64） |
| FFN 隐藏维度 | 768，激活为 ReLU |
| 词表 | 4,096（ByteLevel BPE） |
| 最大序列长度 | 128 tokens |
| 归一化 | LayerNorm（Post-Norm 结构：先 norm 再子层） |
| 位置编码 | 可学习的位置 Embedding |
| 输出头 | lm_head 与 token embedding 权重共享（weight tying） |
| 训练数据 | 60K 单轮合成对话，60 个主题 |
| 训练步数 | 10,000 步，AdamW + 余弦 LR |
| 推理方式 | PyTorch 本地 chat / Colab / 浏览器（ONNX + WASM） |
| 许可证 | MIT |

**能力边界**：Guppy 只会用简短、全小写、贴近身体感受的句子谈论水、温度、光、食物、鱼缸生活等。它不理解"钱、手机、政治"等人类抽象概念——这是刻意的角色设定，不是缺陷。

---

## 2. 设计哲学（为什么这么简单）

README 中明确列出四条关键取舍，理解它们才能读懂整个代码库：

- **无 system prompt**：训练样本全部使用同一个人设，9M 的模型无法做条件化指令遵循，人设直接"烧进"权重里。推理时省去约 60 个 token 的开销。
- **仅单轮对话**：上下文窗口只有 128 token，多轮对话在第 3–4 轮就会崩坏。单轮最稳定，"会健忘的鱼"也符合人设。
- **朴素 Transformer**：GQA、SwiGLU、RoPE、early-exit 在这个规模上带来的收益极小，却显著增加复杂度。标准注意力 + ReLU FFN + LayerNorm 效果相同、代码更易读。
- **合成数据**：要保证角色人设一致，就需要训练数据一致。模板组合 + 随机化组件（约 30 种缸内物件、17 种食物、25 种活动等）用约 60 个模板生成了上万条唯一输出。

---

## 3. 项目结构

```
guppylm/
├── config.py            # GuppyConfig（模型）+ TrainConfig（训练）超参
├── model.py             # Vanilla Transformer：Attention / FFN / Block / GuppyLM
├── dataset.py           # 数据加载 + 动态 padding 的 batching
├── train.py             # 训练循环：余弦 LR、AMP、评估、存档
├── generate_data.py     # 对话数据生成器（60 个主题模板）
├── eval_cases.py        # 手写评测用例（关键词 + 风格）
├── prepare_data.py      # 数据准备 + BPE 分词器训练
├── inference.py         # 聊天接口（GuppyInference）
└── __main__.py          # CLI 入口：python -m guppylm {prepare,train,chat,download}

tools/
├── make_colab.py        # 由源码生成两个 Colab Notebook
├── export_onnx.py       # 导出 ONNX（默认 uint8 量化，约 9MB）
├── export_model.py      # 导出 HuggingFace 标准格式（pytorch_model.bin 等）
├── export_dataset.py    # 将数据集推送到 HuggingFace Hub
├── model_card.md        # HF 模型卡
└── dataset_card.md      # HF 数据集卡

docs/
├── index.html           # 浏览器 Demo（onnxruntime-web + WASM，单文件）
├── download.sh          # 从 HF 下载 model.onnx + tokenizer.json
├── model.onnx           # 量化后的 uint8 ONNX 模型（约 10MB）
├── tokenizer.json       # BPE 分词器
└── guppy.png            # Logo（透明）
```

此外，仓库根目录的 `train_guppylm.ipynb` / `use_guppylm.ipynb` 是由 `tools/make_colab.py` **生成**的产物，改动源码后执行 `make notebook` 重新生成，不要手工编辑这两个 notebook。

> 说明：本地仓库由 `pyproject.toml` + `uv.lock` 管理虚拟环境（Python 3.13），并使用了清华 PyPI 镜像。`main.py` 只是模板占位文件，实际入口是 `python -m guppylm`。

---

## 4. 模型架构详解

全部代码在 `guppylm/model.py`，不到 130 行。

### 4.1 超参：`GuppyConfig` (`config.py`)

```python
vocab_size=4096, max_seq_len=128, d_model=384,
n_layers=6, n_heads=6, ffn_hidden=768, dropout=0.1
pad_id=0, bos_id=1, eos_id=2
```

特殊 token 复用 ChatML 风格：`<pad>`=0、`<|im_start|>`=1（BOS）、`<|im_end|>`=2（EOS）。

### 4.2 Attention (`model.py:15`)

- 用一个 `nn.Linear(d_model, 3*d_model)` 一次性投影出 Q、K、V，再 reshape 成多头。
- 缩放点积注意力 `(q @ kᵀ) / sqrt(head_dim)`。
- 通过下三角 mask（`float("-inf"` 填充）实现因果遮蔽。
- 训练时对注意力权重施加 dropout，最后 `out` 投影。

### 4.3 FFN (`model.py:37`)

两层线性 + ReLU：`d_model → ffn_hidden → d_model`，中间带 dropout。

### 4.4 Block (`model.py:48`)

标准的 Pre-Norm 残差块（子层内部先 norm）：

```python
x = x + self.attn(self.norm1(x), mask)
x = x + self.ffn(self.norm2(x))
```

### 4.5 GuppyLM 主体 (`model.py:62`)

- `tok_emb` + `pos_emb` 相加，过 dropout。
- 前向时**动态构造因果 mask**（`torch.tril`），因此无需缓存。
- 6 个 Block 堆叠，末端 `norm`，接 `lm_head`。
- **权重绑定**：`self.lm_head.weight = self.tok_emb.weight`，节省 1.57M 参数。
- 初始化：所有 Linear / Embedding 用 `N(0, 0.02)`。
- 损失：`cross_entropy(..., ignore_index=0)`，即 padding 位置不参与计算。

### 4.6 生成 `generate()` (`model.py:106`)

朴素的逐 token 自回归采样（**无 KV Cache**，每步整段重算）：

1. 取序列最后 `max_seq_len` 个 token；
2. 取最后一个位置 logits，除以 `temperature`；
3. `top_k` 截断（默认 50）；
4. softmax + `multinomial` 采样；
5. 遇到 `eos_id` 停止。

这在小模型/短序列下可接受，是"够用就好"的又一体现。

**参数量拆解**（为什么是 8.7M）：

| 组件 | 参数 |
|---|---|
| token embedding | 4096 × 384 = 1,572,864 |
| position embedding | 128 × 384 = 49,152 |
| 单个 Block | 1,183,872 |
| 6 个 Block | 7,103,232 |
| 末尾 LayerNorm | 768 |
| lm_head | 0（与 embedding 绑定）|
| **合计** | **8,726,016** |

---

## 5. 数据管线

### 5.1 数据生成 `generate_data.py`

整个文件是一个**模板合成引擎**，核心构件：

- 词表池：`TANK_OBJECTS`、`TANK_SPOTS`、`FOOD_TYPES`、`WATER_DESCRIPTIONS`、`ACTIVITIES`、`FEELINGS`、`BODY_PARTS`、`SOUNDS`、`HUMAN_THINGS` 等。
- 工具函数：`pick`（随机取一）、`pick_n`（随机取 n）、`maybe`（以概率拼接）、`join_sentences`（拼接非空句）。
- 每个主题由一对函数组成：`_user_xxx()` 生成用户消息，`_guppy_xxx()` 生成 Guppy 回复（由 opener / middle / extra 三段随机组合）。
- `_topic(user_msgs, guppy_templates, category)` 是快速定义新主题的辅助工厂。

`generate_dataset(n_samples=60000, eval_ratio=0.05)` (`generate_data.py:1643`)：

1. 列出 **61 个** topic 生成器并**等权**分配样本数；
2. 随机打乱后按 5% 划出 eval 集；
3. 输出 4 个文件：`data/train.jsonl`、`data/eval.jsonl`（字段 `text`+`category`），以及 `train_openai.jsonl` / `eval_openai.jsonl`（OpenAI messages 格式）；
4. 打印类别分布与"唯一输出占比"统计。

固定 `random.seed(42)`，因此数据可复现。

### 5.2 样本格式（ChatML）

`format_sample()` (`generate_data.py:1625`)：

```
<|im_start|>user
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>
```

注意**没有 system 段**——见"设计哲学"。

### 5.3 分词器 `prepare_data.py`

- 类型：ByteLevel BPE（`tokenizers` 库），`add_prefix_space=False`。
- 训练：`BpeTrainer(vocab_size=4096, special_tokens=["<pad>","<|im_start|>","<|im_end|>"], min_frequency=2)`。
- 在 train + eval 全部文本上训练，保存为 `data/tokenizer.json`，并进行一次编码/解码自检。

`prepare()` (`prepare_data.py:43`) 把"生成数据 → 收集文本 → 训练分词器 → 自检"串成一条流水线。

### 5.4 数据加载 `dataset.py`

- `GuppyDataset.__getitem__` 返回 `x = ids[:-1]`、`y = ids[1:]`（标准的 next-token 预测错位）。
- `collate_fn` 做**动态 padding**（按 batch 内最长序列对齐，pad 填 0）。
- 超长样本按 `max_len`（训练时取 `max_seq_len=128`）截断。

---

## 6. 训练 `train.py`

### 6.1 设备与优化器

- `get_device()` (`train.py:15`)：`auto` 依次尝试 CUDA → MPS（Apple）→ CPU。
- 优化器：`AdamW(lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95))`。

### 6.2 学习率调度 `get_lr()` (`train.py:25`)

- 前 200 步线性 warmup（0 → 3e-4）；
- 之后余弦退火到 `min_lr=3e-5`。

### 6.3 混合精度与梯度裁剪

- 仅在 CUDA 上启用 AMP（`GradScaler` + `autocast`）；
- `clip_grad_norm_(..., 1.0)` 防梯度爆炸。

### 6.4 训练循环 (`train.py:91`)

- 外层 `while step < max_steps`，内层遍历 DataLoader（可复用 epochs 直到跑满步数）。
- 每 100 步打印一次平均训练损失；
- 每 `eval_interval=200` 步在 eval 集评估（最多 50 个 batch），**若 eval loss 创新低则保存 `checkpoints/best_model.pt`**；
- 每 `save_interval=500` 步保存 `step_{n}.pt`；
- 结束时保存 `final_model.pt`（含 `train_losses`）。

checkpoint 内含 `model_state_dict`、`config`、`step`（best 还含 `eval_loss`）；同时把超参写入 `checkpoints/config.json`。T4 上约 5 分钟跑完 10,000 步。

### 6.5 评测用例 `eval_cases.py`

16 条手写用例，每条包含 `prompt`、`expect_keywords`（期望出现的关键词）与 `expect_style`（期望风格），用于人工/半自动判断角色一致性（问候、情绪、食物、冷热、抽象概念困惑、噪音受惊、晚安等）。注意它不在 `train.py` 中自动运行，是供人工核对的评测包。

---

## 7. 推理 `inference.py`

### 7.1 `GuppyInference` 加载逻辑

- 用 `tokenizers` 读 tokenizer；
- 支持多种 checkpoint 形态：`{"model_state_dict": ...}` 或直接 state_dict；
- 配置来源优先级：同目录 `config.json` → checkpoint 内嵌 `config` → 默认值；
- **兼容 HuggingFace 标准字段名**（`hidden_size` / `num_hidden_layers` / `max_position_embeddings` 等），因此既读本地训练的 pt，也能读 HF 上的 `pytorch_model.bin`；
- 加载时对 state_dict 做键过滤，容忍多余/缺失键。

### 7.2 `chat_completion()` (`inference.py:64`)

- `_format_prompt()` 把 messages 拼成 ChatML，并追加 `<|im_start|>assistant\n` 作为生成起点；
- 只把**提示之后的 token** 解码为回复；
- 主动在第一个 `<|im_end|>` 或 `<|im_start|>` 处截断，避免模型"续写下一轮"；
- 返回 OpenAI 风格的 `{"choices":[{"message":{...}}]}`。

### 7.3 CLI

```bash
python -m guppylm chat                                   # 交互式
python -m guppylm chat --prompt "tell me a joke"         # 单次提问
# 可指定 --checkpoint / --tokenizer / --device
```

---

## 8. 导出与浏览器 Demo

### 8.1 导出 ONNX `tools/export_onnx.py`

- 只导出前向 logits，输入名 `input_ids`、输出名 `logits`，动态轴为 `batch` / `seq_len`，opset 17；
- 默认用 `quantize_dynamic(..., QuantType.QUInt8)` 做动态量化：约 35MB（fp32）→ 约 9MB（uint8），质量损失可忽略；
- 同时把 `tokenizer.json` 拷到输出目录；
- `--push` 可将 `model.onnx` 上传到 HF（读取 `.env` 的 `HF_TOKEN` / `HF_REPO`）。

### 8.2 导出 HF 标准模型 `tools/export_model.py`

输出标准四件套：`pytorch_model.bin`、`config.json`（HF 字段名）、`tokenizer.json`、`README.md`（来自 `model_card.md`），外加 `assets/guppy.png`，并可推送、清理旧版文件。

### 8.3 导出数据集 `tools/export_dataset.py`

重新生成数据（等权 61 主题），本地保存 JSONL，或 `push_to_hub` 推送 `DatasetDict{"train","test"}` 并上传数据集卡。

### 8.4 浏览器 Demo `docs/index.html`

单文件实现，完全本地推理：

- 从 CDN 动态 `import` `onnxruntime-web@1.21.0`（WASM 后端）；
- `fetch` 同目录的 `tokenizer.json` 与量化的 `model.onnx`；
- JS 端**移植了 ByteLevel BPE 分词器**，保证与 Python 侧一致；
- `generate()` 在 JS 中实现 temperature + top_k + 自回归循环（默认 `temperature=0.7, top_k=50, max_tokens=32`）；
- 支持明暗主题、示例问题药丸、移动端适配。

因为 `docs/` 被 `docs/*.onnx`、`docs/*.json` 的 `.gitignore` 例外规则保留，可直接用 GitHub Pages 托管（对应 README 的 "Try in Browser"）。

---

## 9. 快速使用

### 9.1 环境

```bash
# 方式一：requirements
pip install torch tokenizers tqdm numpy datasets

# 方式二：uv（本仓库默认）
uv sync
```

### 9.2 从零训练

```bash
python -m guppylm prepare     # 生成 60K 数据 + 训练 BPE 分词器
python -m guppylm train       # 训练，产物在 checkpoints/
python -m guppylm chat        # 与 Guppy 对话
```

### 9.3 直接使用预训练模型

```bash
python -m guppylm download    # 从 HF (arman-bd/guppylm-9M) 拉取模型/分词器/配置
python -m guppylm chat
```

### 9.4 生成 Colab Notebook

```bash
make notebook                 # 等价于 python tools/make_colab.py
# 生成 train_guppylm.ipynb 与 use_guppylm.ipynb
```

### 9.5 代码内调用

```python
from guppylm.inference import GuppyInference

engine = GuppyInference("checkpoints/best_model.pt", "data/tokenizer.json", device="cpu")
out = engine.chat_completion([{"role": "user", "content": "hi guppy"}])
print(out["choices"][0]["message"]["content"])
```

---

## 10. 配置参数速查

**GuppyConfig（模型）**

| 参数 | 默认 | 说明 |
|---|---|---|
| vocab_size | 4096 | BPE 词表大小 |
| max_seq_len | 128 | 最大上下文长度 |
| d_model | 384 | 隐藏维度 |
| n_layers | 6 | Transformer 层数 |
| n_heads | 6 | 注意力头数 |
| ffn_hidden | 768 | FFN 中间维度 |
| dropout | 0.1 | dropout 比例 |
| pad_id / bos_id / eos_id | 0 / 1 / 2 | 特殊 token 编号 |

**TrainConfig（训练）**

| 参数 | 默认 | 说明 |
|---|---|---|
| batch_size | 32 | 批大小 |
| learning_rate / min_lr | 3e-4 / 3e-5 | 峰值 / 最低学习率 |
| weight_decay | 0.1 | AdamW 权重衰减 |
| warmup_steps | 200 | 线性 warmup 步数 |
| max_steps | 10000 | 总训练步数 |
| eval_interval | 200 | 评估间隔（步） |
| save_interval | 500 | 存档间隔（步） |
| grad_clip | 1.0 | 梯度范数裁剪 |
| device | auto | cuda / mps / cpu |
| seed | 42 | 随机种子 |
| data_dir / output_dir | data / checkpoints | 数据 / 产物目录 |

---

## 11. 扩展与改造建议

- **加主题**：在 `generate_data.py` 里用 `_topic(...)` 快速定义新的 `(user_msgs, guppy_templates, category)`，或写一对 `_user_xxx`/`_guppy_xxx` 再接一个 `gen_xxx`，最后加入 `generate_dataset` 的 `topics` 列表（同时更新 `tools/export_dataset.py` 的同一列表）。
- **改人设/语言**：修改词表池与模板文本即可；若要换语言，注意 tokenizer 需要重新训练（`prepare`）。
- **多轮对话**：需先扩大 `max_seq_len` 并重新训练，或改用滑动窗口/KV Cache；当前权重是单轮训练的，多轮会退化。
- **提速推理**：为 `generate()` 增加 KV Cache，可将逐 token 生成从 O(T²) 降到近似 O(T)。
- **更强架构**：在更大规模上再考虑 RoPE/GQA/SwiGLU/并行残差；在 9M 规模收益有限。
- **真评测**：`eval_cases.py` 目前只提供期望特征，可接入脚本自动计算关键词命中率，形成回归测试。

---

## 12. 已知限制

- 序列长度仅 128，多轮对话质量会快速下降。
- 无 KV Cache，生成为朴素自回归，速度非最优。
- 合成数据导致输出分布高度贴近模板，泛化到全新话题能力弱。
- 无法处理人类抽象概念（角色设计使然）。
- 推理依赖本地 checkpoint 与 tokenizer 路径（`checkpoints/`、`data/` 默认被 `.gitignore` 忽略，需自行下载或训练）。

---

## 13. 相关链接

- 仓库：https://github.com/arman-bd/guppylm
- 数据集：https://huggingface.co/datasets/arman-bd/guppylm-60k-generic
- 模型：https://huggingface.co/arman-bd/guppylm-9M
- 浏览器 Demo：https://arman-bd.github.io/guppylm/
