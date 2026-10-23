# GuppyLM 模型结构与流程图

本文档根据 `guppylm/model.py` 绘制模型结构，使用 Mermaid 呈现。
图中形状均为 PyTorch 张量，符号约定：

- `B` = batch size，`T` = 序列长度（token 数）
- 默认超参：`d_model = 384`，`n_heads = 6`，`head_dim = 64`，`n_layers = 6`，
  `ffn_hidden = 768`，`vocab_size = 4096`，`max_seq_len = 128`

> 在支持 Mermaid 的 Markdown 渲染器中（GitHub、VS Code 等）可直接看到图形；
> 部分平台若不渲染 Mermaid，代码块中的文本仍可作为结构说明阅读。

---

## 0. 初学者导读：四个类各做什么、为什么这样写

这一节面向不熟悉 LLM 的读者，先讲"为什么需要这些零件"，再讲"代码为什么这么写"。
如果只想要图，可以直接跳到第 1 节。

### 0.1 先建立大图景：语言模型到底在干什么

一句话：**语言模型的任务就是"给定前面的文本，预测下一个 token"**。

- **token**：文本被分词器切成的小块。本项目词表有 4096 个 token（`vocab_size=4096`）。
- 模型把一段 token 序列（比如 `<|im_start|>user\n你好小鱼<|im_end|>`）读进去，
  对**每一个位置**都输出一个长度为 4096 的分数向量，叫 **logits**。
- 对 logits 做 **softmax** 就得到"下一个 token 的概率分布"；再按这个分布**采样**（或取最大），
  就得到下一个 token。把新 token 接到末尾、再预测下一个，如此循环，就叫**自回归生成**。
- **训练**时我们已知"真实的下一个 token"（就是序列里实际的下一个），
  用一个叫**交叉熵（Cross Entropy）**的损失函数，让模型预测的概率分布尽量贴近真实答案。

所以整个 `model.py` 的目标可以概括为：

```
token 索引  →  向量表示  →  6 层加工  →  每个位置输出“下一个 token 的概率分布”
```

几个反复出现的名词，先有个印象即可：

| 名词 | 一句话解释 |
|---|---|
| embedding（嵌入） | 把"第几个 token"这种离散编号，查表变成一个 384 维的向量 |
| logits | 模型对每个 token 打的原始分数（还没变成概率） |
| softmax | 把一堆分数变成总和为 1 的概率 |
| 交叉熵 | 衡量"预测分布"和"真实答案"差多少，越小越好 |
| 自回归 | 一次生成一个 token，生成的新 token 又作为下一次的输入 |
| 残差（residual） | `x = x + f(x)`，保留原信息、让梯度更容易回传 |
| LayerNorm | 把每个位置的数值归一化到稳定范围，训练更稳 |
| 注意力（attention） | 让每个位置能"参考"前面的位置来理解当前内容 |
| 前馈网络（FFN） | 对每个位置独立地再做一次非线性加工 |

### 0.2 四个类的关系：谁包含谁

`GuppyLM` 是**整条鱼**（骨架）；它由 **6 个 `Block`** 堆叠而成；
每个 `Block` 内部又由 **`Attention`**（负责"位置之间交换信息"）和
**`FFN`**（负责"每个位置各自加工"）拼成，外面套上 LayerNorm 和残差。

```mermaid
flowchart TD
    G["GuppyLM（整条鱼/骨架）"] --> EMB["tok_emb + pos_emb（把 token 变成向量）"]
    G --> STACK["Block × 6（一层层加工）"]
    G --> HEAD["LayerNorm + lm_head（输出下一个 token 的概率）"]
    STACK --> B["Block（一层积木）"]
    B --> A["Attention（跨位置交流）"]
    B --> F["FFN（单位置加工）"]
    B --> NR["LayerNorm + 残差（稳定训练）"]
```

用一个"开会"的比喻贯穿全篇：

- **Attention** = 大家开会，彼此交换意见（每个位置看到所有前面的位置）。
- **FFN** = 开完会各自回工位，独立消化思考（逐位置处理，不互相交流）。
- **Block** = "开会 + 消化"组成的一轮，叫一层。
- **GuppyLM** = 把"入场、开 6 轮会、散会做总结"组织起来的整个流程。

---

### 0.3 `Attention` 类：让每个位置"参考前面的内容"

**它解决什么问题？**
如果只把每个 token 单独变成向量，模型就不知道"这个词前面出现过什么"。
`Attention` 让序列里**第 t 个位置**能去查看**它前面所有位置**（0…t），
并按相关程度加权，把有用的信息汇总到自己身上。这样模型才能理解上下文。

**怎么做的？—— 用"查字典"来理解 Q / K / V**

对每个位置，模型会生成三个向量：

- **Query（Q，我要找什么）**：我这个位置现在想找什么信息。
- **Key（K，我的标签）**：我这个位置能提供什么样的信息（用来被匹配）。
- **Value（V，我的内容）**：如果匹配上了，我实际要交出去的内容。

然后：

1. 用 `Q · K`（点积）算出"我和每个前面位置的匹配分数"——越相似分数越高。
2. 分数除以 `√head_dim`（这里是 `√64`）做缩放。
3. 用 **softmax** 把分数变成权重（总和为 1）。
4. 用这些权重对各个位置的 **V** 加权求和，得到这个位置的新表示。

一句话：**"我该关注前面哪些词、并从中拿走什么信息"**。

**为什么要除以 `√head_dim`？**
点积会随向量维度增大而变大，分数太大会让 softmax 变得极端尖锐、梯度变小。
除以维度的平方根是标准做法，能让数值更稳定、训练更顺。

**为什么要"多头"？**
把 384 维拆成 **6 个头、每头 64 维**，相当于用 6 种不同"视角"同时观察，
每个头可以关注不同类型的关系（谁离得近、谁更重要、什么语法关系等），
最后把 6 个头的结果拼回 384 维。比只用一个大头表达能力更强。

**因果掩码（causal mask）是干什么的？**
预测下一个 token 时，**不能偷看未来**。所以代码把注意力矩阵的"上三角"
（未来位置）分数设为 `-inf`，softmax 之后它们的权重就变成 0：

```python
mask = torch.tril(torch.ones(T, T)).unsqueeze(0).unsqueeze(0)  # 下三角为 1
attn = attn.masked_fill(mask == 0, float("-inf"))              # 未来位置被屏蔽
```

**dropout**：训练时随机丢弃一部分权重，起到正则化、防止过拟合的作用。

**为什么这样实现（代码上的取舍）？**

- 用一个 `nn.Linear(d_model, 3 * d_model)` **一次性算出 Q、K、V**（`model.py:21`），
  三次投影可以合并成一次矩阵乘法，效率更高、代码更短。
- 用 `reshape + permute` 把 `(B, T, 3, 6, 64)` 拆成 6 个头并行计算，再拼回 `(B, T, 384)`。
- 用的是最标准的"多头缩放点积注意力"，**没有 GQA、没有 RoPE**——因为模型只有 9M 参数，
  这些进阶技巧带来的收益极小，保持简单更利于阅读和教学。

对应代码：`guppylm/model.py:15`。

---

### 0.4 `FFN` 类：对每个位置"各自加工"

**它解决什么问题？**
`Attention` 负责**在位置之间交换信息**；但交换完之后，还需要**对每个位置的内容做更深的非线性变换**。
这个任务交给 `FFN`（Feed-Forward Network，前馈网络）。

**结构（很简单）：**

```
384 维  →（线性放大）→ 768 维 →（ReLU 非线性）→ 768 维 →（线性缩回）→ 384 维
```

```python
return self.dropout(self.down(F.relu(self.up(x))))
```

**关键点：**

- **逐位置独立**：`FFN` 对序列里每个 token **分别**处理，token 之间不交流
  （交流已经在 `Attention` 里做完了）。另一个比喻：Attention 是"开会交换意见"，
  FFN 是"回工位独自思考"。
- **先放大再缩小**：中间维度更大（768 > 384），给模型更多"容量"去做特征变换。
- **ReLU 是必须的**：如果没有非线性激活，多层线性变换叠起来还是等价于一层线性，
  模型就学不到复杂关系。ReLU 提供了这种非线性。

**为什么是 ReLU，而不是 SwiGLU / GELU？**
同样是为了简单。在 9M 规模下，更花哨的激活函数不会带来明显提升，
标准 ReLU 已经够用（这也是项目一贯的"朴素优先"原则）。

对应代码：`guppylm/model.py:37`。

---

### 0.5 `Block` 类：把 Attention 和 FFN 组装成"一层"

**它解决什么问题？**
单个 `Attention` 或单个 `FFN` 都太简单，需要把它们组合成一个可重复堆叠的"基本积木"，
这就是 `Block`。`GuppyLM` 就是把这块积木叠 6 次。

**结构：**

```python
x = x + self.attn(self.norm1(x), mask)   # 先归一化 → 注意力 → 加回原输入
x = x + self.ffn(self.norm2(x))          # 先归一化 → FFN → 加回原输入
```

**两个关键设计：**

1. **残差连接（`x = x + ...`）**
   把子层的输出"加回"原始输入。好处：
   - 原始信息不会在层层变换中丢失；
   - 梯度可以沿"加号"这条直路顺畅回传，网络更深也能稳定训练。
   可以把它想成"既保留原样，又叠加新理解"。

2. **LayerNorm（归一化）放在子层之前**
   代码写成 `self.attn(self.norm1(x))`，即"先归一化，再进子层"，这叫 **Pre-Norm**。
   它把每个位置 384 维的数值稳定到合理范围，避免训练发散，
   是目前主流且更稳的做法（相对的 Post-Norm 放在子层之后，训练更难）。

**为什么这样实现？**
`Block` 是一个"纯净、可堆叠"的单元：输入输出形状都是 `(B, T, 384)`，
所以可以简单地 `for _ in range(n_layers)` 叠 6 次，代码清晰、便于调参。

对应代码：`guppylm/model.py:48`。

---

### 0.6 `GuppyLM` 类：把所有零件串成"整条鱼"

**它解决什么问题？**
上面三个类都是零件，`GuppyLM` 负责把它们**组装并组织成完整流程**：
从输入 token 索引，到最终输出"下一个 token 的概率分布"，再到训练损失和文本生成。

**它的组成（见第 1 节流程图）：**

1. **词嵌入 `tok_emb`**：把 token 编号变成 384 维向量。
2. **位置嵌入 `pos_emb`**：给每个位置一个**可学习**的向量，让模型知道"这是第几个词"。
   两者相加后过 dropout，得到输入表示。
3. **`Block × 6`**：反复加工。
4. **最终 `LayerNorm`**：稳定输出。
5. **输出头 `lm_head`**：把 384 维变成 4096 维（对每个 token 的分数）。
6. **损失函数**：训练时用交叉熵计算预测误差，`ignore_index=0` 忽略 padding。
7. **`generate()`**：推理时逐 token 采样，直到遇到结束符 `<|im_end|>`。

**两个值得记住的设计细节：**

- **权重共享（weight tying）**：`lm_head` 和 `tok_emb` 用同一套权重
  （`model.py:73`：`self.lm_head.weight = self.tok_emb.weight`）。
  因为"输入把 token 变成向量"和"输出把向量变回 token 分数"本质是相反方向的同一件事，
  共享参数既省参数（省下约 157 万参数），对小模型通常还能提升效果。
- **损失中的 `ignore_index=0`**：`pad_id=0`（`<pad>`）是补齐用的占位符，
  不是真实内容，所以计算损失时忽略它们，只对真实 token 计算误差。

**为什么这样实现？**
它就是一个"教科书版的解码器 Transformer"：没有花哨的并行残差、没有复杂的位置编码，
每一部分都能对应到标准的 Transformer 组件，适合用来学习和改造。

对应代码：`guppylm/model.py:62`。

---

### 0.7 一句话总结

| 类 | 一句话作用 | 是否会跨 token 交流 | 关键设计 | 为什么这么写 |
|---|---|---|---|---|
| `Attention` | 让每个位置参考前面所有位置，按相关性汇总信息 | ✅ 会（位置之间） | 多头缩放点积 + 因果掩码 | 标准做法，无需 GQA/RoPE |
| `FFN` | 对每个位置独立做非线性加工 | ❌ 不会（逐位置） | 384→768→ReLU→384 | 简单够用，ReLU 提供非线性 |
| `Block` | 把"Attention + FFN"组装成可堆叠的一层 | — | 残差 + Pre-Norm LayerNorm | 训练稳定、便于堆叠 6 层 |
| `GuppyLM` | 把嵌入、6 层 Block、输出头、损失、生成串成完整模型 | — | 位置嵌入 + 权重共享 + `generate` | 教科书版 Transformer，易读易改 |

---

## 1. 整体前向流程 `GuppyLM.forward`

对应 `guppylm/model.py:85`。

```mermaid
flowchart TD
    IDX["idx (B, T)<br/>token ids"] --> TOK["tok_emb<br/>Embedding(4096, 384)"]
    POS["pos = arange(T)"] --> PEMB["pos_emb<br/>Embedding(128, 384)"]
    IDX -. 同一 token 索引 .-> PEMB
    TOK --> ADD(("+"))
    PEMB --> ADD
    ADD --> DROP["Dropout p=0.1"]
    DROP --> BLOCKS["Block × 6 层"]
    BLOCKS --> FNORM["LayerNorm"]
    FNORM --> LMHEAD["lm_head<br/>Linear(384, 4096)<br/>weight tied with tok_emb"]
    LMHEAD --> LOGITS["logits (B, T, 4096)"]

    LOGITS --> SAMPLE["采样路径<br/>÷ temperature → top-k → softmax → multinomial"]
    LOGITS --> LOSS["loss 路径<br/>CrossEntropy(ignore_index=0)"]
    TGT["targets (B, T)"] --> LOSS
```

说明：

- `tok_emb(idx)` 与 `pos_emb(pos)` **相加**后过 dropout，得到输入表示。
- 依次经过 6 个 `Block`，末端做一次 `LayerNorm`。
- `lm_head` 与 `tok_emb` **权重共享**（`model.py:73`：`self.lm_head.weight = self.tok_emb.weight`），
  因此不额外占参数。
- 训练时计算 `CrossEntropy`，并用 `ignore_index=0` 忽略 padding（`pad_id=0`）；
  推理时对最后一个位置做采样。

---

## 2. 单个 `Block`（Pre-Norm 残差）

对应 `guppylm/model.py:48`。结构是「先归一化，再进子层，最后加残差」：

```mermaid
flowchart TD
    X["输入 x (B, T, 384)"] --> N1["LayerNorm"]
    X --> A1(("+"))
    MASK["因果 mask<br/>tril(ones(T,T))"] --> ATT
    N1 --> ATT["MultiHead Attention"]
    ATT --> A1
    A1 --> N2["LayerNorm"]
    A1 --> A2(("+"))
    N2 --> FFN["FFN<br/>Linear 384→768<br/>ReLU<br/>Linear 768→384<br/>Dropout"]
    FFN --> A2
    A2 --> OUT["输出 (B, T, 384)"]
```

对应代码：

```python
x = x + self.attn(self.norm1(x), mask)
x = x + self.ffn(self.norm2(x))
```

因果掩码在 `forward` 中**每次动态构造**（`model.py:89`）：

```python
mask = torch.tril(torch.ones(T, T, device=idx.device)).unsqueeze(0).unsqueeze(0)
```

---

## 3. `Attention` 内部

对应 `guppylm/model.py:15`。标准多头缩放点积注意力：

```mermaid
flowchart LR
    X["x (B,T,384)"] --> QKV["Linear(384, 3×384=1152)"]
    QKV --> RS["reshape (B,T,3,6,64)<br/>permute(2,0,3,1,4)"]
    RS --> Q["q (B,6,T,64)"]
    RS --> K["k (B,6,T,64)"]
    RS --> V["v (B,6,T,64)"]
    Q --> MUL["q @ kᵀ"]
    K --> MUL
    MUL --> SC["÷ √head_dim (√64)"]
    SC --> MASKF["masked_fill<br/>未来位置 → -inf"]
    MASKF --> SM["softmax(dim=-1)"]
    SM --> DP["Dropout"]
    DP --> AV["@ v"]
    V --> AV
    AV --> CAT["transpose → view<br/>拼接多头 (B,T,384)"]
    CAT --> O["Linear(384, 384)"]
    O --> Y["输出 (B,T,384)"]
```

说明：

- 一个 `nn.Linear(d_model, 3 * d_model)` 一次投影出 Q、K、V。
- 按 `n_heads=6`、`head_dim=64` 拆头后计算缩放点积，缩放因子为 `√64`。
- 用下三角掩码把未来位置填 `-inf`，实现因果（自回归）注意力。
- 多头结果拼接后经输出投影得到 `(B, T, 384)`。
- **无 KV Cache**：每次前向都重新计算整段注意力。

---

## 4. `FFN`

对应 `guppylm/model.py:37`，两层线性 + ReLU：

```mermaid
flowchart LR
    X["x (B,T,384)"] --> UP["Linear 384→768"]
    UP --> RELU["ReLU"]
    RELU --> DOWN["Linear 768→384"]
    DOWN --> DP["Dropout"]
    DP --> Y["输出 (B,T,384)"]
```

```python
return self.dropout(self.down(F.relu(self.up(x))))
```

---

## 5. 自回归生成 `generate()`（逐 token，无 KV Cache）

对应 `guppylm/model.py:106`。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant G as generate()
    participant M as GuppyLM.forward
    U->>G: idx, max_new_tokens=64, temperature=0.7, top_k=50
    loop 每一步（最多 max_new_tokens 次）
        G->>G: idx_cond = idx[:, -max_seq_len:]，即最近 128 个 token
        G->>M: forward(idx_cond)
        M-->>G: logits (B, T, 4096)
        G->>G: 取 logits[:, -1, :] ÷ temperature
        G->>G: top-k 截断 → softmax → multinomial 采样
        G->>G: cat 到序列末尾
        alt 采样到 <|im_end|>（eos_id=2）
            G-->>U: 提前结束
        end
    end
    G-->>U: 完整序列 idx
```

关键行为：

- 每一步只保留最近 `max_seq_len=128` 个 token 作为条件输入。
- 温度缩放 + top-k（默认 50）+ 多项分布采样，得到下一个 token。
- 采样到 `eos_id=2`（`<|im_end|>`）即提前停止。
- 每生成一个 token 都要**整段重算一次前向**（无 KV Cache），因此长序列下会明显变慢。

---

## 6. 参数量拆解

| 组件 | 计算公式 | 参数量 |
|---|---|---|
| token embedding | 4096 × 384 | 1,572,864 |
| position embedding | 128 × 384 | 49,152 |
| 单个 Block | 见下 | 1,183,872 |
| └ norm1 / norm2 | 2 × (384 × 2) | 1,536 |
| └ Attention (qkv + out) | 384×1152+1152 + 384×384+384 | 591,360 |
| └ FFN (up + down) | 384×768+768 + 768×384+384 | 590,976 |
| 6 个 Block | 1,183,872 × 6 | 7,103,232 |
| 末尾 LayerNorm | 384 × 2 | 768 |
| lm_head | 与 token embedding 共享 | 0 |
| **合计** | | **8,726,016（≈8.7M）** |

---

## 7. 相关源码位置

| 结构 | 位置 |
|---|---|
| `GuppyConfig`（超参） | `guppylm/config.py` |
| `Attention` | `guppylm/model.py:15` |
| `FFN` | `guppylm/model.py:37` |
| `Block` | `guppylm/model.py:48` |
| `GuppyLM`（含 forward） | `guppylm/model.py:62` |
| `generate`（采样） | `guppylm/model.py:106` |
