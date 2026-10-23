# 如何加入自己的训练数据（无需改动代码）

本文档说明在**不修改仓库任何源码**的前提下，如何把自己的数据接入 GuppyLM 的训练流程。
所有操作都是"准备数据文件 + 运行现成命令"，不涉及对 `guppylm/` 下代码的改动。

---

## 0. 结论速览（TL;DR）

| 场景 | 你的数据 | 需要做什么 | 旧权重能否复用 |
|---|---|---|---|
| **A. 追加同风格英文数据**（推荐首选） | 简短的"用户说 / Guppy 答"英文对话，词汇与现有数据接近 | 只需产出一份 jsonl，追加到 `data/train.jsonl`（可选加 `data/eval.jsonl`），然后照常训练 | 复用现有分词器即可，但训练会从头开始（本项目没有断点续训功能） |
| **B. 数据分布差异较大 / 想提高分词压缩率** | 新词汇很多，或换语言/换文体 | 先合并全部数据，**重新训练分词器**，再训练模型 | ❌ 分词器的 token ID 会变，旧 checkpoint 失效，必须从零训练 |
| **C. 用自己数据完全替换原数据** | 只想用自己的数据 | 备份并替换 `data/train.jsonl` / `data/eval.jsonl`，视情况重训分词器 | 同 B |

**一句话**：训练程序只认两个东西——`data/train.jsonl`、`data/eval.jsonl` 里的 `text` 字段，以及 `data/tokenizer.json`。把这两样准备好，`python -m guppylm train` 就能用你的数据训练。

---

## 1. 训练到底读取了什么（现状）

这是准备数据前必须搞清楚的三个事实，全部来自现有代码：

### 1.1 数据文件路径固定

训练循环 `train()`（`guppylm/train.py:48`）固定读取：

- 训练集：`data/train.jsonl`
- 验证集：`data/eval.jsonl`
- 分词器：`data/tokenizer.json`

路径来自 `TrainConfig.data_dir`（默认 `"data"`）。**不修改代码就无法换目录**，因此你的数据必须放进 `data/` 并命名成上面这两个文件。

### 1.2 每一行只用到 `text` 字段

数据加载器 `GuppyDataset`（`guppylm/dataset.py:11`）对每行只做一件事：

```python
data = json.loads(line)
ids = self.tokenizer.encode(data["text"]).ids
```

要点：

- **只读 `text` 字段**，其它字段（如 `category`）会被忽略，可留可不留；
- 若某行 `text` 编码后 token 数 `< 2`，该行会被**静默丢弃**（不报错）；
- token 数超过 `max_len`（训练时 = `max_seq_len` = **128**）时，会**从尾部截断**（`ids[:max_len]`）。

### 1.3 哪些文件**不**参与训练

- `data/train_openai.jsonl` / `data/eval_openai.jsonl`（OpenAI messages 格式）**不参与训练**，它们只用于推送到 HuggingFace 数据集。
- `data/tokenizer.json` 需要与你 jsonl 的内容匹配（下一节说明为什么）。

---

## 2. 数据格式规范（必须严格遵守）

训练样本的 `text` 必须是 **ChatML 字符串**，与 `generate_data.py` 里的 `format_sample()` 完全一致：

```
<|im_start|>user
{用户消息}<|im_end|>
<|im_start|>assistant
{Guppy 回复}<|im_end|>
```

等价模板（注意 `\n` 与 `<|im_end|>` 的位置，不要加多余空格）：

```python
text = (
    f"<|im_start|>user\n{input}<|im_end|>\n"
    f"<|im_start|>assistant\n{output}<|im_end|>"
)
```

一行 JSON 长这样（`text` 内是真实换行符或转义后的 `\n`）：

```json
{"text": "<|im_start|>user\nhi guppy<|im_end|>\n<|im_start|>assistant\nhello. the water is nice today.<|im_end|>", "category": "greeting"}
```

**硬性要求：**

1. 每行是一个**合法 JSON 对象**（JSONL 格式），字段名必须是 `text`；
2. `text` 中必须**包含** `<|im_start|>`、`<|im_end|>` 这三个特殊标记（`user` / `assistant` 段落）；
3. **不要**加 `system` 段（本项目刻意不使用 system prompt，人设已烧进权重）；
4. **只写单轮**（一问一答），不要把多轮对话塞进一条样本；
5. 整条样本编码后**尽量控制在 128 个 token 以内**。超过 128 会被从尾部截断——而 assistant 回复恰好在尾部，容易被整个切掉，导致这条样本学不到有效输出；
6. 用小写、口语化、简短风格更容易与现有模型行为一致。

---

## 3. 方式一：复用现有分词器，纯数据追加（推荐）

适用：新增英文短对话，词汇与现有数据接近。**这是零风险、最省事的做法。**

### 为什么可以复用现有分词器？

现有分词器是 **ByteLevel BPE**（`prepare_data.py:23`），它对全部 256 个字节都有覆盖。也就是说：

> 任何 UTF-8 文本都能被编码，**不存在"未知词 / OOV"问题**。遇到没见过的新词，它只会被拆成更多个小 token，而不会报错。

因此只要你的数据风格相近，直接追加即可，无需重训分词器。

### 操作步骤

**第 1 步：生成你的 jsonl。**
用一个**独立的小脚本**（不要放进仓库、不要改仓库代码）把你的 `(input, output)` 对转成上面的 ChatML 格式。例如：

```python
import json

pairs = [
    ("hi guppy",        "hello. the water is nice today."),
    ("are you hungry",  "yes. always yes. i will swim to the top right now."),
    # ... 你的数据
]

def fmt(inp, out):
    return (f"<|im_start|>user\n{inp}<|im_end|>\n"
            f"<|im_start|>assistant\n{out}<|im_end|>")

with open("data/train_custom.jsonl", "w") as f:
    for inp, out in pairs:
        f.write(json.dumps({"text": fmt(inp, out), "category": "custom"}) + "\n")
```

**第 2 步：追加到训练文件（保留原数据）。**

```bash
# 训练集：原数据 + 你的数据
cat data/train_custom.jsonl >> data/train.jsonl

# 可选：把一小部分（约 5%）放进验证集
head -n 50 data/train_custom.jsonl >> data/eval.jsonl
```

> 若想**完全替换**原数据，跳过 `>>`，直接用 `mv data/train_custom.jsonl data/train.jsonl` 等，并同步处理 `eval.jsonl`。

**第 3 步：照常训练。**

```bash
python -m guppylm train
python -m guppylm chat
```

> 训练产物 `checkpoints/best_model.pt` 与 `data/tokenizer.json` 配套使用，`chat` 会自动读取。

### 关键警告

⚠️ **不要运行 `python -m guppylm prepare`。**
`prepare()`（`prepare_data.py:43`）会调用 `generate_dataset()` **重新生成并覆盖** `data/train.jsonl`、`data/eval.jsonl`，你的数据会被清掉。要加自己的数据，就走本节的手工合并流程。

---

## 4. 方式二：重新训练分词器（数据差异大时）

适用：新数据词汇/语言/文体与原有数据差异很大，希望减少 token 数、提高压缩率。

### 代价（务必先读）

重新训练分词器后，**每个词的 token ID 映射会变化**。模型 embedding 是按 token ID 索引的，因此：

> `checkpoints/best_model.pt` 等**所有旧权重全部失效**，必须执行 `python -m guppylm train` **从头训练**。

这是不可绕过的，除非你改代码（本需求要求不改代码）。

### 操作步骤

**第 1 步：先把所有数据合并好**（原数据 + 你的数据），写入 `data/train.jsonl` 与 `data/eval.jsonl`（沿用第 2 节的 ChatML 格式）。

**第 2 步：用现有函数训练分词器**（调用而非修改仓库代码）。写一个独立脚本：

```python
import json, sys
sys.path.insert(0, ".")                          # 让脚本能 import 包
from guppylm.prepare_data import train_tokenizer

texts = []
for name in ["data/train.jsonl", "data/eval.jsonl"]:
    with open(name) as f:
        for line in f:
            texts.append(json.loads(line)["text"])

# 覆盖 data/tokenizer.json（vocab_size 保持 4096）
train_tokenizer(texts, "data/tokenizer.json", vocab_size=4096)
```

也可用 `tokenizers` 库自行等价实现，但**必须**：

- 使用 `models.BPE` + `pre_tokenizers.ByteLevel(add_prefix_space=False)` + `decoders.ByteLevel`；
- 特殊 token 列表保持 `["<pad>", "<|im_start|>", "<|im_end|>"]`；
- `vocab_size` **不要超过 4096**（模型 embedding 是 4096 维；超过就得改 `GuppyConfig`，属于改代码）。

**第 3 步：从头训练模型。**

```bash
python -m guppylm train
```

> 若分词器实际词表小于 4096（数据太少时可能发生），训练仍可进行（多余 embedding 行不被使用）；但**绝不能大于 4096**。

---

## 5. 数据量、划分与均衡建议

- **数量**：建议每个主题至少几十条、总量从数百到数万条。本项目官方数据是 60K 条、61 个主题等权。数据太少，小模型容易过拟合或只会复读模板。
- **训练/验证划分**：保持约 **5%** 作验证集（官方 `eval_ratio=0.05`），验证集不要与训练集重复。
- **类别均衡**：Q&A 主题尽量均匀分布，避免某一主题样本过多主导输出风格。
- **风格一致**：保持"小写、短句、以水/食物/光/身体感受为中心"的风格，能让新数据与原模型行为融合得更好。
- **长度**：整条样本（含两个特殊段落）编码后 **≤128 token** 最稳妥。

---

## 6. 训练前校验清单（Checklist）

在做完整训练前，逐项确认：

1. [ ] `data/train.jsonl`、`data/eval.jsonl` 存在，且每行都是合法 JSON；
2. [ ] 每行都有 `text` 字段，且包含 `<|im_start|>` / `<|im_end|>`；
3. [ ] 没有 `system` 段、没有多轮内容；
4. [ ] 抽样编码后 token 数 ≥ 2 且 ≤ 128；
5. [ ] 分词器与数据匹配（复用现有分词器，或已在全部数据上重训）；
6. [ ] 若重训了分词器，确认愿意**放弃旧权重、从头训练**；
7. [ ] 没有误运行 `python -m guppylm prepare` 覆盖数据。

一个快速的 jsonl 自检脚本（独立运行，不改仓库）：

```python
import json
from tokenizers import Tokenizer

tok = Tokenizer.from_file("data/tokenizer.json")
bad = 0
for i, line in enumerate(open("data/train.jsonl")):
    row = json.loads(line)
    ids = tok.encode(row["text"]).ids
    if len(ids) < 2 or len(ids) > 128 or "<|im_start|>" not in row["text"]:
        bad += 1
        print(f"第 {i} 行异常: tokens={len(ids)}")
print("检查完成，异常行数:", bad)
```

---

## 7. 常见坑

- **`prepare` 会覆盖数据**：想保留自定义数据，就别再跑 `prepare`（见 3.4 节警告）。
- **超长样本被截尾**：超过 128 token 的部分（往往是 assistant 回复）会被丢弃，等于无效样本。
- **只读 `text`**：字段名写成 `input`/`output` 而不包成 `text` 的 ChatML，训练器读不到内容（只有 `*_openai.jsonl` 用那种格式，且不参与训练）。
- **单轮而非多轮**：模型在 128 上下文上单轮训练，塞多轮会干扰。
- **重训分词器 ≠ 可续训**：token ID 变了，旧 checkpoint 作废，必须从头训练。
- **vocab_size 上限**：不要超过 4096，否则要改 `config.py`（超出"不改代码"范围）。
- **非英文/中文数据**：ByteLevel 字节级编码可以处理，但本项目是小模型 + 128 超短上下文，中文等表现会明显受限；若重度使用中文，建议专门评测效果后再决定。
- **无断点续训**：`train()` 总是从随机初始化开始，没有"加载旧权重继续训练"的入口；想基于旧模型微调需要改代码，不在本文范围。

---

## 8. 端到端最简示例（方式一，复用分词器）

```bash
# 0) 备份原数据（可选，强烈建议）
cp -r data data_backup

# 1) 准备你的 jsonl（用第 3 节的独立脚本产出 data/train_custom.jsonl）

# 2) 合并进训练/验证集
cat data/train_custom.jsonl >> data/train.jsonl
head -n 50 data/train_custom.jsonl >> data/eval.jsonl

# 3) 训练
python -m guppylm train

# 4) 对话验证
python -m guppylm chat --prompt "hi guppy"
```

训练脚本会把最优模型存到 `checkpoints/best_model.pt`，并把超参写入 `checkpoints/config.json`；`chat` 默认读取这两个文件，无需额外配置。

---

## 9. 回滚

如果效果不理想，恢复备份即可回到原始状态：

```bash
rm -rf data && mv data_backup data
```

（`checkpoints/` 也可一并备份；重训前建议重命名旧目录，如 `mv checkpoints checkpoints_synthetic`。）
