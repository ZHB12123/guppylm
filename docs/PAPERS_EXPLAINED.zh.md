# GuppyLM 论文精读：每个组件的论文出处、公式与代码对应

本文以 `guppylm/` 的源码为线索，逐篇讲解构建这个语言模型所依赖的经典论文。
每一节的结构都是：**论文背景 → 论文核心思想与公式 → 本项目代码如何实现（含 `文件:行号`）→ 与原论文的差异**。

GuppyLM 是一个约 9M 参数的「小鱼」聊天模型，刻意只保留了 Transformer 的本质组件
（README 第 194-198 行解释了这个取舍），因此它非常适合当作「哪些是本质、哪些是优化」的教学样本。

---

## 论文清单（按引入顺序）

| # | 论文 | 年份 | 在本项目中的作用 |
|---|---|---|---|
| 1 | Attention Is All You Need | 2017 | Transformer 骨架：注意力、多头、FFN、位置编码、残差+Norm、权重共享 |
| 2 | Layer Normalization | 2016 | `nn.LayerNorm` |
| 3 | Deep Residual Learning (ResNet) | 2015 | 残差连接 `x = x + f(x)` |
| 4 | Dropout | 2014 | 正则化 `nn.Dropout` |
| 5 | Gaussian Error Linear Units (GELU) | 2016 | FFN 激活函数 |
| 6 | GPT-2（及 GPT-1/GPT-3） | 2019 | Pre-LN、权重共享、Byte-Level BPE、自回归目标 |
| 7 | Adam / AdamW | 2014 / 2019 | 优化器与解耦权重衰减 |
| 8 | Warmup + Cosine 退火 | 2017 / 2017 | 学习率调度 |
| 9 | Mixed Precision Training | 2017 | AMP 混合精度 |
| 10 | On the difficulty of training RNNs | 2013 | 梯度裁剪 |
| 11 | Neural Machine Translation with Subword Units (BPE) | 2015 | 分词器 |
| 12 | Hierarchical Neural Story Generation | 2018 | Top-k 采样 |
| 13 | Training Compute-Optimal LLMs (Chinchilla) | 2022 | 规模与数据配比 |
| 14 | 未采用的现代组件 | — | GQA / RoPE / SwiGLU / FlashAttention / MoE |

---

## 1. Attention Is All You Need (Vaswani et al., 2017)

- 论文: *Attention Is All You Need*, NeurIPS 2017
- arXiv: https://arxiv.org/abs/1706.03762

### 1.0 论文背景与要解决的问题

2017 年之前，机器翻译主流是 RNN/LSTM + 注意力。RNN 的问题是**必须逐时刻串行计算**，
无法并行，长序列还容易遗忘。这篇论文提出：**完全抛弃循环和卷积，只用注意力机制**
（标题 "Attention is all you need" 即此意），带来两个好处：

1. 所有位置可以并行计算（训练大幅加速）；
2. 任意两个位置之间的路径长度是 O(1)，长距离依赖更容易学到。

论文提出的是 **Encoder-Decoder** 结构（用于翻译）。GuppyLM 只保留 **Decoder**（下一节说明）。

### 1.1 缩放点积注意力 (Scaled Dot-Product Attention)

**论文公式（第 3.2.1 节）**：

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

三个矩阵的含义：

- **Q (Query，查询)**：当前位置「我想找什么信息」；
- **K (Key，键)**：每个位置「我提供什么信息的标签」；
- **V (Value，值)**：每个位置「我实际携带的信息内容」。

`Q·Kᵀ` 得到每个位置对每个位置的相关性分数；softmax 归一化为权重；加权求和 V 得到输出。
这就是「注意力」——当前 token 有选择地「看」其他 token。

**为什么除以 √d_k？** 论文脚注与第 3.2.1 节解释：当 d_k 较大时，Q、K 各分量独立、
点积的方差正比于 d_k，数值会很大，softmax 会被推入饱和区（梯度接近 0，训练不动）。
除以 √d_k 把方差拉回 ~1。

**本项目代码** `guppylm/model.py:34`：

```python
attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # model.py:34
```

- `q @ k.transpose(-2, -1)` 即 `Q·Kᵀ`（最后两维是 `[T, head_dim]` 和 `[head_dim, T]`）；
- `/ math.sqrt(self.head_dim)` 就是 `/√d_k`，`head_dim = d_model / n_heads = 384/6 = 64`（`model.py:19`）。

### 1.2 因果掩码 (Causal / Masked Attention)

**论文第 3.2.3 节**：Decoder 的 self-attention 必须是「masked」的，因为生成第 t 个词时
不能「偷看」后面还没生成的词。论文的做法是给 softmax 的输入加上 `-∞`（对未来位置）。

**本项目代码** `guppylm/model.py:36, 93`：

```python
# 构造下三角矩阵：位置 (i,j) 当 j<=i 时为 1，否则为 0
mask = torch.tril(torch.ones(T, T, device=idx.device)).unsqueeze(0).unsqueeze(0)  # model.py:93
...
attn = attn.masked_fill(mask == 0, float("-inf"))   # model.py:36
attn = self.dropout(F.softmax(attn, dim=-1))        # model.py:37
```

- `torch.tril` 生成下三角；`masked_fill(..., -inf)` 把未来位置分数变成 `-inf`；
- 经过 `softmax` 后 `exp(-inf)=0`，未来位置的权重精确为 0。

`unsqueeze(0).unsqueeze(0)` 是为了让 mask 广播到 `[B, n_heads, T, T]`。

> 原论文用在 Encoder-Decoder 的 cross-attention 上；GPT 系列（第 6 节）把它用作**唯一的注意力**，
> 从而把整个模型简化成 decoder-only。GuppyLM 走的是 GPT 路线。

### 1.3 多头注意力 (Multi-Head Attention)

**论文公式（第 3.2.2 节）**：

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) · W^O
head_i = Attention(Q·W_i^Q, K·W_i^K, V·W_i^V)
```

论文的理由：单个注意力头只能关注一种关系模式；把表示切分成多个子空间，
让不同的头分别关注句法、语义、位置等不同关系，表达能力更强。
每个头维度 `d_k = d_v = d_model / h`。

**本项目代码** `guppylm/model.py:19-38`：

```python
self.n_heads = config.n_heads                                     # 6
self.head_dim = config.d_model // config.n_heads                  # 384 // 6 = 64
self.qkv = nn.Linear(config.d_model, 3 * config.d_model)          # model.py:21
...
qkv = (self.qkv(x)                                                # model.py:27-31
       .reshape(B, T, 3, self.n_heads, self.head_dim)
       .permute(2, 0, 3, 1, 4))
q, k, v = qkv[0], qkv[1], qkv[2]                                  # model.py:32
...
return self.out((attn @ v).transpose(1, 2).contiguous().view(B, T, C))  # model.py:38
```

逐步解释：

1. `self.qkv(x)`：一个线性层同时算出 Q、K、V（输出 3×384=1152 维），
   等价于原论文三个独立投影，但更快（一次矩阵乘）。这是后来的工程优化。
2. `.reshape(B, T, 3, n_heads, head_dim)`：把最后一维 1152 拆成 `(3, 6, 64)`。
3. `.permute(2, 0, 3, 1, 4)`：调整维度顺序为 `(3, B, n_heads, T, head_dim)`，
   方便对每个头独立做注意力。
4. `qkv[0/1/2]` 分别取出 Q、K、V，形状 `(B, n_heads, T, head_dim)`。
5. `attn @ v`：加权求和后形状 `(B, n_heads, T, head_dim)`；`.transpose(1,2)` 把 heads 维换回，
   `.view(B, T, C)` 把 6 个头拼接回 384 维——即论文的 `Concat(head_i)`。
6. `self.out(...)`（`model.py:22`）就是论文的 `· W^O` 输出投影。

### 1.4 位置编码 (Positional Encoding)

**论文第 3.5 节**：注意力本身是「置换不变」的（打乱输入顺序结果不变），
所以必须显式注入位置信息。原论文用固定正弦函数：

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

选择 sin/cos 的理由：不同频率的波让模型能通过相对位移的线性关系学到「相对位置」，
且能外推到训练时没见过的更长序列。

**本项目代码** `guppylm/model.py:72, 92`：

```python
self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)   # model.py:72
...
x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))              # model.py:92
```

这里改用 **可学习位置嵌入**（GPT 系列做法），而不是固定正弦。
`pos = torch.arange(T)`（`model.py:91`）是位置索引，查表得到 384 维向量，
与 token 嵌入**相加**（对应论文里 "add positional encoding"，是相加不是拼接）。

> 差异：可学习嵌入更灵活，但无法外推超过 `max_seq_len=128`。
> 现代模型（LLaMA 等）改用 RoPE（第 14 节）来解决外推问题。

### 1.5 前馈网络 (Position-wise Feed-Forward Network)

**论文公式（第 3.3 节）**：

```
FFN(x) = max(0, x·W1 + b1)·W2 + b2
```

论文称为 "position-wise"：对序列里**每个位置独立**地做同样的两层 MLP，
中间维度 d_ff 通常是 d_model 的 4 倍。论文用 ReLU。

**本项目代码** `guppylm/model.py:41-49`：

```python
self.up   = nn.Linear(config.d_model, config.ffn_hidden)   # 384 → 768   (W1)
self.down = nn.Linear(config.ffn_hidden, config.d_model)   # 768 → 384   (W2)
...
return self.dropout(self.down(F.gelu(self.up(x))))         # model.py:49
```

- 结构与论文一致：两层线性 + 非线性；
- **差异 1**：本项目 `ffn_hidden=768`（`config.py:13`），是 d_model 的 **2 倍**而非 4 倍。
  小模型里 2 倍足够，且省参数（README 也写 FFN 768）。
- **差异 2**：用 `F.gelu` 而非 ReLU（第 5 节）。
  ⚠️ **注意代码与注释不一致**：`model.py:4` 的注释和 README 都写「ReLU FFN」，
  但实际代码 `model.py:49` 用的是 GELU。

### 1.6 残差连接 + LayerNorm（以及 Post-LN vs Pre-LN）

**论文第 3.1 节**给出每个子层（attention / FFN）外面都套：

```
LayerNorm( x + Sublayer(x) )
```

即 **Post-LN**（先加残差，再归一化）。

**本项目代码** `guppylm/model.py:60-63`：

```python
def forward(self, x, mask=None):
    x = x + self.attn(self.norm1(x), mask)   # model.py:61
    x = x + self.ffn(self.norm2(x))          # model.py:62
    return x
```

这里是 **Pre-LN**（先归一化，再加残差），与原论文**相反**。

> Pre-LN 来自 GPT-2（第 6 节）。区别：
> - Post-LN（原论文）：梯度在深层容易不稳，需要谨慎的学习率 warmup；
> - Pre-LN（本项目）：残差是「恒等主干」，梯度可无损回传，训练更稳、对超参更宽容。
>
> 这解释了为什么 9M 小模型敢用简单的训练配置就收敛。

### 1.7 权重共享 (Weight Tying)

**论文第 3.4 节**提到：输入嵌入、输出嵌入、softmax 前投影三层可以共享同一个权重矩阵。
论文自己也用了这个技巧。

**本项目代码** `guppylm/model.py:76-77`：

```python
self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
self.lm_head.weight = self.tok_emb.weight   # tie weights
```

- `tok_emb`（`model.py:71`）负责「token → 向量」，`lm_head` 负责「向量 → 各 token 分数」，
  两者形状都是 `[vocab_size, d_model]`，共享后省下 4096×384≈1.57M 参数（约占总参数 18%）。
- 直觉：一个词「作为输入时的表示」和「作为输出时的表示」应有对称性，共享相当于强正则。

### 1.8 Encoder-Decoder → Decoder-only

原论文是完整的 Encoder-Decoder（翻译任务：编码源语言，解码目标语言）。
GuppyLM 只用了 **Decoder**：

- 去掉 Encoder 和 cross-attention，只保留 masked self-attention；
- 这样模型就变成一个纯粹的「给定前缀、预测下一个 token」的自回归语言模型
  （第 11 节的损失、`model.py:89-108` 的 `forward`）。

这就是 GPT 系列的核心思想（第 6 节）。

---

## 2. Layer Normalization (Ba, Kiros & Hinton, 2016)

- 论文: *Layer Normalization*, arXiv:1607.06450

**核心思想**：对每个样本、每个位置的**特征维**做归一化（减均值、除标准差），
再用可学习的缩放 γ 和平移 β 恢复表达能力。

```
y = γ · (x - μ) / √(σ² + ε) + β
```

与 BatchNorm 的区别：BatchNorm 在 batch 维统计，依赖 batch size、对变长序列不友好；
LayerNorm 在特征维统计，**与 batch 无关**，因此天然适合 Transformer。

**本项目代码** `guppylm/model.py:55, 57, 75`：

```python
self.norm1 = nn.LayerNorm(config.d_model)   # model.py:55  attention 前
self.norm2 = nn.LayerNorm(config.d_model)   # model.py:57  FFN 前
...
self.norm = nn.LayerNorm(config.d_model)    # model.py:75  所有 block 之后的最终 norm
```

配合第 1.6 节的 Pre-LN 使用。`model.py:75` 的最终 norm 是 Pre-LN 架构的必要收尾
（因为最后一层的输出没有经过归一化就直接送进 `lm_head`）。

---

## 3. Deep Residual Learning (He et al., 2015)

- 论文: *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016, arXiv:1512.03385

**核心思想**：把网络层学「目标映射 H(x)」改为学「残差 F(x) = H(x) - x」，输出 `F(x) + x`。
好处：梯度可以通过恒等旁路直接回传，解决深层网络的退化与梯度消失问题。

**本项目的两处残差** `guppylm/model.py:61-62`：

```python
x = x + self.attn(self.norm1(x), mask)
x = x + self.ffn(self.norm2(x))
```

每个子层（注意力、FFN）都有一条残差旁路。6 层 block（`n_layers=6`, `config.py:11`）
被这个恒等主干串起来，正是 ResNet 思想在 Transformer 中的直接应用。

---

## 4. Dropout (Srivastava et al., 2014)

- 论文: *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014

**核心思想**：训练时以概率 p 随机把一部分神经元的输出置 0（推理时关闭并按比例缩放），
相当于训练大量子网络的集成，抑制过拟合。

**本项目代码**（共 4 处）：

```python
self.dropout = nn.Dropout(config.dropout)   # model.py:23  attention 内部
...
self.dropout = nn.Dropout(config.dropout)   # model.py:46  FFN 内部
...
self.drop = nn.Dropout(config.dropout)      # model.py:73  嵌入之后
```

`config.py:14` 设置 `dropout=0.1`。具体作用位置：

- `model.py:37`：对注意力权重做 dropout（论文本身也这么做）；
- `model.py:49`：对 FFN 输出做 dropout；
- `model.py:92`：对嵌入向量做 dropout。

对 9M 这种小模型，0.1 的 dropout 略偏高，但在合成数据上有助于防止死记硬背。

---

## 5. Gaussian Error Linear Units / GELU (Hendrycks & Gimpel, 2016)

- 论文: *Gaussian Error Linear Units (GELUs)*, arXiv:1606.08415

**核心思想**：ReLU 是 `max(0,x)`，在 0 处不可导、且直接砍掉所有负值。
GELU 改为按输入的大小「平滑地」决定保留多少：

```
GELU(x) = x · Φ(x)
```

其中 Φ(x) 是标准正态分布的累积分布函数。实践中常用近似：

```
GELU(x) ≈ 0.5x · (1 + tanh( √(2/π) · (x + 0.044715x³) ))
```

GELU 是 BERT、GPT 的默认激活函数。

**本项目代码** `guppylm/model.py:49`：

```python
return self.dropout(self.down(F.gelu(self.up(x))))
```

即第 1.5 节 FFN 的激活函数。**⚠️ 注意**：代码用 GELU，但 `model.py:4` 注释和 README
都写成「ReLU」——文档与实现不一致。

---

## 6. GPT 系列 (Radford et al.)

- GPT-1: *Improving Language Understanding by Generative Pre-Training* (2018)
- GPT-2: *Language Models are Unsupervised Multitask Learners* (2019)
- GPT-3: *Language Models are Few-Shot Learners* (2020), arXiv:2005.14165

GPT 系列把原版 Transformer 的 Decoder 单独拎出来，做成**自回归语言模型**。
GuppyLM 大量采用了 GPT-2 的改动：

### 6.1 Pre-LN 与最终 LayerNorm

GPT-2 把原论文的 Post-LN 改成 Pre-LN，并追加一个最终 LayerNorm。
对应本项目 `model.py:61-62`（Pre-LN）和 `model.py:75`（最终 norm）。见第 1.6 节。

### 6.2 权重共享

GPT-2 重新强调输入嵌入与输出投影共享权重。本项目 `model.py:77`。见第 1.7 节。

### 6.3 自回归语言建模目标（下一词预测）

**核心**：模型学习 `P(w_t | w_1, ..., w_{t-1})`，用交叉熵损失训练。
训练样本的构造方式是把序列错位一位：

**本项目代码** `guppylm/dataset.py:30-31`：

```python
x = ids[:-1]   # 输入：第 1..n-1 个 token
y = ids[1:]    # 标签：第 2..n 个 token（每个位置要预测的下一个）
```

损失函数 `guppylm/model.py:100-106`：

```python
loss = F.cross_entropy(
    logits.view(-1, self.config.vocab_size),   # 每个位置对词表的分数
    targets.view(-1),                          # 每个位置的真实 token
    ignore_index=0,                            # 忽略 padding（pad_id=0）
)
```

- `view(-1, vocab_size)` 把 `[B, T, vocab]` 展平成 `[B*T, vocab]`，即对每个位置独立算交叉熵；
- 交叉熵公式 `L = -Σ log P(正确 token)`，衡量预测分布与真实答案的差距；
- `ignore_index=0` 忽略 padding token，否则模型会浪费容量去预测「填充符」。

这是所有 GPT 类模型的核心目标，也是「无监督」的体现——不需要人工标注，
文本本身就是标签。

### 6.4 Byte-Level BPE

GPT-2 提出在**字节层面**做 BPE，词表不含 `<unk>`，能编码任意 Unicode（含中文）。
对应第 11 节的 `prepare_data.py`。

### 6.5 ChatML 风格对话模板

GPT/InstructGPT 之后，指令微调用特殊 token 把多轮对话拼成一条序列。
**本项目代码** `guppylm/inference.py:96-103`：

```python
def _format_prompt(self, messages):
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)
```

特殊 token 定义在 `config.py:16-19`（`<pad>=0`, `<|im_start|>=1`, `<|im_end|>=2`）。
模型学到「看到 `<|im_start|>assistant` 就开始扮演小鱼」。

> README 第 194 行说明本项目**没有 system prompt**：因为所有训练样本都用同一个人格，
> 9M 模型无法条件化地遵循指令，人格被「烧进」权重里了。

---

## 7. Adam (Kingma & Ba, 2014) 与 AdamW (Loshchilov & Hutter, 2019)

- Adam: *Adam: A Method for Stochastic Optimization*, arXiv:1412.6980
- AdamW: *Decoupled Weight Decay Regularization*, arXiv:1711.05101

**Adam 核心**：为每个参数维护一阶动量 m 和二阶动量 v，用它们自适应地缩放每步更新：

```
m_t = β1·m_{t-1} + (1-β1)·g_t
v_t = β2·v_{t-1} + (1-β2)·g_t²
θ_t = θ_{t-1} - lr · m̂_t / (√v̂_t + ε)
```

（m̂、v̂ 是偏差校正后的估计。）

**AdamW 的改动（关键）**：原 Adam 把 L2 正则混进梯度 g 里，与自适应缩放耦合，
导致权重衰减被错误地按梯度大小缩放。AdamW 把权重衰减**解耦**，直接作用于参数：

```
θ_t = θ_{t-1} - lr · ( m̂_t / (√v̂_t + ε)  +  λ·θ_{t-1} )
```

**本项目代码** `guppylm/train.py:70-73`：

```python
optimizer = torch.optim.AdamW(
    model.parameters(), lr=tc.learning_rate,       # 3e-4
    weight_decay=tc.weight_decay,                  # 0.1（config.py:27）
    betas=(0.9, 0.95),                             # 注意 β2=0.95
)
```

- 用 **AdamW**（解耦权重衰减），`weight_decay=0.1`；
- **`betas=(0.9, 0.95)`**：β2 从默认的 0.999 改成 0.95，来自 GPT-3 等大模型的实践。
  Transformer 的梯度二阶矩变化较快，0.95 让估计响应更快、更适配。

---

## 8. 学习率调度：Warmup + Cosine 退火

- Warmup 出处：*Attention Is All You Need* 第 5.3 节
- Cosine 退火出处：*SGDR: Stochastic Gradient Descent with Warm Restarts* (Loshchilov & Hutter, 2017), arXiv:1608.03983

**论文的 warmup 公式（Attention 论文 5.3 节）**：

```
lrate = d_model^(-0.5) · min( step^(-0.5),  step · warmup_steps^(-1.5) )
```

前 `warmup_steps` 步学习率**线性上升**，之后按 step 的 -0.5 次方下降。
原因：训练初期参数随机、梯度方向不可靠，大学习率会导致不稳；先热身再放大。

**本项目代码** `guppylm/train.py:25-30`：

```python
def get_lr(step, config):
    if step < config.warmup_steps:                          # 线性预热
        return config.learning_rate * step / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))        # 余弦退火
    return config.min_lr + (config.learning_rate - config.min_lr) * coeff
```

- **预热**：`config.py:28` 设 `warmup_steps=200`，从 0 线性升到 `learning_rate`;
- **余弦退火**：`coeff` 从 1 平滑降到 0，学习率从 `learning_rate`(3e-4) 平滑降到
  `min_lr`(3e-5, `config.py:26`)。`progress=0` 时 cos(0)=1 → coeff=1；`progress=1` 时 cos(π)=-1 → coeff=0。
- 每个 step 手动写回优化器：`train.py:97-99`。

```python
lr = get_lr(step, tc)
for pg in optimizer.param_groups:
    pg["lr"] = lr
```

---

## 9. Mixed Precision Training (Micikevicius et al., 2017)

- 论文: *Mixed Precision Training*, arXiv:1710.03740

**核心思想**：用 FP16/BF16 存储激活和做矩阵乘（快、省显存），
但**主权重保持 FP32**（保精度）。两个关键技术：

1. **Loss Scaling**：FP16 能表示的最小正数有限，小梯度会下溢为 0。
   把 loss 放大后反向传播，梯度同步放大，更新前再缩回来；
2. **FP32 主权重**：优化器在 FP32 副本上更新，再转回 FP16 前向。

**本项目代码** `guppylm/train.py:75-76, 101-108`：

```python
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda") if use_amp else None   # train.py:76
...
if use_amp:
    with torch.amp.autocast("cuda"):                          # 前向用半精度
        _, loss = model(x, y)
    scaler.scale(loss).backward()                             # 放大 loss 再反向
    scaler.unscale_(optimizer)                                # 缩回梯度
    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
    scaler.step(optimizer)                                    # 更新
    scaler.update()                                           # 调整缩放因子
else:                                                         # CPU/MPS 走纯 FP32
    _, loss = model(x, y)
    loss.backward()
    ...
```

`GradScaler` 自动实现了动态 loss scaling（若出现 inf/nan 则缩小缩放因子）。
注意 `torch.amp.autocast("cuda")` 只在前向启用，`scaler` 只在 CUDA 上启用。

---

## 10. 梯度裁剪 (Pascanu, Mikolov & Bengio, 2013)

- 论文: *On the difficulty of training Recurrent Neural Networks*, arXiv:1211.5063

**核心思想**：当梯度范数过大时（如遇到陡峭的损失面），把它等比例缩到阈值以内，
防止一步更新把参数「踢飞」。公式：若 `‖g‖ > c`，则 `g ← g · c/‖g‖`。

**本项目代码** `guppylm/train.py:106, 112`：

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)   # grad_clip=1.0
```

每步都裁剪到范数 ≤ 1.0（`config.py:32`）。在混合精度分支里放在 `unscale_` 之后、
`scaler.step` 之前，顺序正确（必须先还原真实梯度尺度再裁剪）。

---

## 11. Byte-Level BPE (Sennrich et al., 2015 + GPT-2, 2019)

- BPE 出处: *Neural Machine Translation of Rare Words with Subword Units* (Sennrich et al., 2015), arXiv:1508.07909
- Byte-Level 变体: GPT-2 (2019)

**问题**：字符级分词太碎（序列长）、词级分词词表爆炸且无法处理未登录词。
**BPE 思想**：从字符开始，反复把**最高频的相邻对**合并成一个新符号，直到达到目标词表大小。
这样常见词是整体、罕见词被拆成子词，既压缩长度又无 OOV。

**Byte-Level BPE**：先把文本转成字节序列再跑 BPE，词表覆盖 256 个字节的所有组合，
因此**永远不会出现 `<unk>`**，任意语言（含中文）都能编码。

**本项目代码** `guppylm/prepare_data.py:22-35`：

```python
tokenizer = Tokenizer(models.BPE())                                    # BPE 模型
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # 字节级
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,          # 4096（prepare_data.py:10）
    special_tokens=SPECIAL_TOKENS,  # <pad>, <|im_start|>, <|im_end|>
    show_progress=True,
    min_frequency=2,                # 出现 <2 次的符号不合并
)
tokenizer.train_from_iterator(texts, trainer)
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
```

特殊 token（`prepare_data.py:12-16`）预留 id 0/1/2，与 `config.py` 的
`pad_id/bos_id/eos_id` 对应。分词结果在 `dataset.py:19` 被编码成 id 序列：

```python
ids = self.tokenizer.encode(data["text"]).ids   # dataset.py:19
```

> ⚠️ **注意**：`prepare_data.py:10` 用 `VOCAB_SIZE=4096`，但 `config.py:8` 默认
> `vocab_size=8000`。实际训练依赖 `config.json`/嵌入 config，注意保持一致。

---

## 12. Top-k 采样 (Fan, Lewis & Dauphin, 2018) 与温度采样

- 论文: *Hierarchical Neural Story Generation*, arXiv:1805.04833

**问题**：贪心解码（每次取最大概率）太死板、容易重复；纯采样又可能采到长尾里的荒谬词。
**Top-k 思想**：只保留概率最大的 k 个 token，把其余置为 -∞，再在这 k 个里重新归一化采样。

**温度采样**：把 logits 除以温度 T。T<1 使分布更尖锐（更确定），T>1 更平坦（更随机）。

**本项目代码** `guppylm/model.py:110-125`：

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens=64, temperature=0.7, top_k=50, **kwargs):
    self.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -self.config.max_seq_len :]      # 截断到 128 上下文
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / temperature            # model.py:116  温度
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")    # model.py:119  只留 top-k
        probs = F.softmax(logits, dim=-1)                  # 重新归一化
        next_id = torch.multinomial(probs, num_samples=1)  # model.py:121  按概率采样
        idx = torch.cat([idx, next_id], dim=1)             # 自回归：接到末尾
        if next_id.item() == self.config.eos_id:           # 生成 <|im_end|> 就停
            break
    return idx, []
```

关键点：

- `logits[:, -1, :]`：只取**最后一个位置**的分布（下一个 token）；
- `model.py:114` 的 `idx[:, -max_seq_len:]`：序列超过 128 就切掉最老的（鱼的记忆没超过位置嵌入表）；
- `@torch.no_grad()` + `self.eval()`：推理不建计算图、关掉 dropout；
- `next_id == eos_id`（=2）时提前停止。

推理入口在 `inference.py:74-86`，把生成结果从 prompt 之后截出来，并在 `<|im_end|>` 处截断，
防止模型「泄漏」到下一轮对话。

---

## 13. Chinchilla 缩放律 (Hoffmann et al., 2022)

- 论文: *Training Compute-Optimal Large Language Models*, arXiv:2203.15556

**核心结论**：给定算力预算，模型参数量 N 与训练 token 数 D 应**大致同比例**增长，
最优约为 **每 1 个参数配 20 个 token**。此前的大模型（如 GPT-3）「参数过大、数据不足」。

**本项目的体现** `guppylm/config.py:8-14`：

```python
vocab_size: int = 8000     # （实际训练用 4096）
max_seq_len: int = 128
d_model: int = 384
n_layers: int = 6
n_heads: int = 6
ffn_hidden: int = 768
dropout: float = 0.1
```

- 9M 参数却用 6 万条合成对话（每条约几十 token）→ 数据量相对参数是**充足甚至过剩**的，
  这正是 Chinchilla 精神；
- 因此只需 5 分钟、1 万步（`config.py:30` `max_steps=10000`）就能稳定收敛；
- 小模型 + 相对充足的数据 = 避免过拟合、快速收敛。

这也是 README 反复强调「不需要大 GPU 集群」的理论依据。

---

## 14. 刻意不采用的现代组件（对照阅读）

README 第 194-198 行明确说明：在 9M 规模下，以下组件「增加复杂度却不提升质量」。
理解它们为什么被砍掉，等于理解「哪些是本质、哪些是大模型的优化」。

| 组件 | 论文 | 为什么本项目不用 |
|---|---|---|
| **GQA/MQA**（分组/多查询注意力） | *Fast Transformer Decoding* (Shazeer, 2019), arXiv:1911.02150；GQA: arXiv:2305.13245 | 通过让多个 Q 头共享 K/V 头来缩小 KV cache，仅在**推理显存**成大瓶颈时才划算。9M 模型 KV cache 微不足道。 |
| **RoPE**（旋转位置编码） | *RoFormer* (Su et al., 2021), arXiv:2104.09864 | 用旋转矩阵编码相对位置，利于长序列外推。本项目序列仅 128，可学习位置嵌入足够。 |
| **SwiGLU** | *GLU Variants Improve Transformers* (Shazeer, 2020), arXiv:2002.05202 | 门控 FFN（三矩阵），在深模型中更好；小模型用标准两层 FFN 性价比更高。 |
| **FlashAttention** | *FlashAttention* (Dao et al., 2022), arXiv:2205.14135 | IO 感知的注意力核，解决长序列显存/带宽瓶颈。短序列 + 小模型无需。 |
| **MoE**（混合专家） | *Switch Transformers* (Fedus et al., 2021), arXiv:2101.03961 | 稀疏激活扩大容量。需要大量数据与工程设施，9M 模型毫无必要。 |
| **Parallel Residual** | GPT-J / *Parallel Attention* | 让 attention 与 FFN 并行算（共享同一输入）以加速；代码保持串行，更清晰。 |
| **RMSNorm** | *Root Mean Square Layer Normalization* (Zhang & Sennrich, 2019), arXiv:1910.07467 | 去掉 LayerNorm 的均值中心化，更快。本项目保留标准 LayerNorm 以求清晰。 |

GuppyLM 的哲学：**先把标准 Transformer 跑通、看懂，再按需引入优化**。

---

## 15. 完整数据流串讲（把上面各节串起来）

```
原始文本
  │  BPE 分词（第 11 节）                          prepare_data.py:22-40
  ▼
token id 序列
  │  错位构造 (x, y)（第 6.3 节）                  dataset.py:30-31
  ▼
tok_emb[idx] + pos_emb[pos]（第 1.4 节）           model.py:92
  │  dropout（第 4 节）
  ▼
[Block × 6]
  │   ├─ Pre-LN（第 2 节）→ 多头因果注意力（第 1.1-1.3 节）→ 残差（第 3 节）
  │   └─ Pre-LN → GELU FFN（第 1.5, 5 节）→ 残差
  ▼
最终 LayerNorm（第 2 节）                           model.py:75
  │  lm_head，与 tok_emb 共享权重（第 1.7 节）      model.py:76-77
  ▼
logits → 交叉熵损失（第 6.3 节）                    model.py:100-106
  │
  ▼
AdamW 更新（第 7 节），学习率由 warmup+cosine 控制（第 8 节），
梯度先裁剪（第 10 节）、可选 AMP（第 9 节）
                                                    train.py:70-115
```

推理时改用 Top-k + 温度采样（第 12 节）逐 token 生成（`model.py:110-125`），
对话模板见第 6.5 节（`inference.py:96-103`）。

---

## 16. 代码与文档不一致点备忘

阅读时容易踩坑的几处：

| 位置 | 文档/注释写的 | 代码实际 |
|---|---|---|
| `model.py:4` 注释、README | ReLU FFN | `F.gelu`（`model.py:49`） |
| README 架构表 | vocab 4096 | `config.py:8` 默认 8000，`prepare_data.py:10` 用 4096 |
| README 架构表 | FFN 768（4×通常应为 1536） | 2×384=768，属实 |
| README 参数 | 8.7M | 随 vocab 配置浮动，`param_summary()` 动态计算（`model.py:131-133`） |

---

## 17. 补充问答（FAQ）

以下是把学习中反复出现的疑问单独整理成问答，便于快速查阅。所有结论都指回源码。

### Q1. `qkv` 里调用 `permute(2, 0, 3, 1, 4)` 的作用是什么？

**重排维度顺序**，把「QKV 那一维」提到最前、把 `n_heads` 挪到 batch 之后，
为后续按头做矩阵乘准备布局。

```python
qkv = (self.qkv(x)
       .reshape(B, T, 3, self.n_heads, self.head_dim)   # (B,T,3,H,d)
       .permute(2, 0, 3, 1, 4))                          # (3,B,H,T,d)  model.py:27-31
q, k, v = qkv[0], qkv[1], qkv[2]                         # model.py:32
```

`permute(2,0,3,1,4)` 的含义：新维序 = 旧维 `(2, 0, 3, 1, 4)`。
旧维 `(0,1,2,3,4)=(B,T,3,H,d)` → 新维 `(3,B,H,T,d)`。好处有三：

1. `3` 在最前 → 一行 `qkv[0]/[1]/[2]` 直接取出 Q/K/V；
2. `B, H` 相邻（可当批处理维），`T` 被挪到最后两维之前；
3. 末尾两维正好是 `(T, head_dim)` → `q @ k.transpose(-2,-1)`（`model.py:34`）
   自然得到每头 `(B,H,T,T)` 的注意力分数。

### Q2. `qkv` 为什么是 `(B, T, 3, n_heads, head_dim)` 这个形状？

来自两步，纯粹是「拆最后一维」：

**① 线性层把最后一维定义为 `3*d_model`**

```python
self.qkv = nn.Linear(config.d_model, 3 * config.d_model)   # model.py:21
```

输入 `(B, T, 384)` → 输出 `(B, T, 1152)`；乘 3 是因为一次算出 Q/K/V 三份。

**② reshape 拆成 `(3, n_heads, head_dim)`**

```python
.reshape(B, T, 3, self.n_heads, self.head_dim)   # model.py:27-29
```

能拆是因为 `3*d_model = 3*(n_heads*head_dim)`：

```
1152 = 3 * 384 = 3 * (6 * 64) = 3 * n_heads * head_dim
```

所以 `(B,T,1152)` 被重新解释为 `(B,T,3,6,64)`。`reshape` 不改数据、只改视图。

### Q3. 为什么要这么设计（三合一投影 + reshape 切头）？

核心动机：**把三次 / 多头的运算合并成一次大矩阵乘**，用「形状操作」换取 GPU 效率，
结果与论文里逐个投影等价。

| 设计 | 换来的好处 |
|---|---|
| 单个 `Linear(d_model, 3*d_model)` | 一次 GEMM 代替三次，省 kernel 启动、GPU 利用率更高 |
| `reshape` 切头而非逐头投影 | 一个矩阵乘搞定多头（`n_heads*head_dim = d_model` 保证可切） |
| `(3, H, …, T, d)` 维序 + permute | 索引取 Q/K/V 方便、heads 可并行、末尾两维适配 matmul |

论文概念上是三个独立 `W^Q,W^K,W^V`、每头独立，实现上合成一个大 GEMM + 切片，
数学等价但更贴合 GPU 的批处理模型。这也是 nanoGPT、GPT-2 等几乎所有实现的标准写法。
代价是可读性——需要读者脑内还原维度含义。

### Q4. 代码里的 `B` 和 `T` 是什么含义？

来自 `B, T, C = x.shape`（`model.py:26`）：

- **B = batch size（批大小）**：一次并行处理多少条样本。训练时 `batch_size=32`（`config.py:24`），
  推理单条对话时 B=1。
- **T = sequence length（序列长度 / token 数）**：命名源于序列模型的「时间步」。
  上限 `max_seq_len=128`（`config.py:9`），实际不等长，由 `collate_fn` pad 补齐（`dataset.py:35-43`）。
- **C = channels（特征维）** = `d_model=384`（`config.py:10`）。

所以 `x` 形如 `(32, 128, 384)`：32 段文本 × 每段最多 128 个 token × 每 token 384 维向量。
注意力矩阵 `(B, n_heads, T, T)` 里的 `T×T` 才是「token 两两之间的注意力分数」。

### Q5. 本项目用到论文里的「掩码多头注意力」了吗？

**用到了，而且是它唯一的注意力**——但相比论文有两点差别。

**相同点**：`Attention` 就是多头（`model.py:27-38`），并在 softmax 前加了因果掩码：

```python
attn = attn.masked_fill(mask == 0, float("-inf"))   # model.py:36
mask = torch.tril(torch.ones(T, T, ...))            # model.py:93  下三角
```

未来位置置 `-inf` → softmax 后权重为 0，即论文的 masked multi-head attention。

**差别 1：论文有三种注意力，本项目只有一种。**
论文 Decoder 含 Masked Self-Attention（因果）+ Cross-Attention（无因果），
Encoder 含普通 Self-Attention（无掩码）。GuppyLM 是 **decoder-only**，
去掉了 Encoder 和 cross-attention，只留下 Masked Self-Attention。

**差别 2：掩码只管因果，不管 padding。**
论文的 decoder mask 通常叠加「因果 + padding」；本项目是**纯因果下三角**，
不感知 padding。项目用另一手段规避：损失里 `ignore_index=0` 忽略 pad（`model.py:105`），
`dataset.py:22` 过滤长度 <2 的样本。因此 pad 不影响 loss，但会微弱影响注意力数值
（短序列下影响很小，属小瑕疵）。

### Q6. 论文为什么走 Encoder / Decoder 两条分支？架构为什么这么设计？

论文的 Encoder / Decoder 是为**「输入序列 ≠ 输出序列」的翻译任务**设计的，两者角色不对称：

| | Encoder（左支） | Decoder（右支） |
|---|---|---|
| 处理什么 | **源语言**整句 | **目标语言**（逐步生成） |
| 能看多远 | **双向**（无掩码），看整句 | **单向**（掩码），只看已生成 |
| 自注意力 | 普通 self-attention | Masked self-attention |
| 额外注意力 | 无 | **Cross-Attention**（连到 Encoder） |
| 信息是否已知 | 一次性全部已知 | 逐 token 产生 |

**为什么输入侧双向、输出侧单向？**

- **输入侧**：源句已完整给出，没有「不能看未来」的理由；让每个源词参考整句上下文，
  表示更丰富 → **不加掩码**。
- **输出侧**：正在逐词生成，第 t 步绝不能偷看之后未生成的词（训练时是作弊、推理时拿不到）
  → **必须加因果掩码**。

**两分支如何连接？** 靠 Decoder 的 Cross-Attention：
Decoder 的 **Q 来自目标侧**（我要生成什么），**K,V 来自 Encoder 输出**（源句提供了什么）。
这样每生成一个目标词都能动态「查询」源句的相关部分——把 RNN 时代的固定向量瓶颈
换成了可对齐的注意力，这正是论文的核心贡献。

**所以本质是**：一支负责「读懂已知的输入」，一支负责「生成未知的输出」，再用 cross-attention 桥接。

### Q7. 那 GPT / GuppyLM 为什么又合并成一支（decoder-only）？

因为**语言模型任务里「输入」和「输出」是同一段文本**。GPT 用下一词预测，
把整段文本（用户话 + 助手回复）**拼成一条序列**喂进去，每个位置预测下一个 token。

对话被拼成一条流（`inference.py:100-102`）：

```python
parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
parts.append("<|im_start|>assistant\n")
```

经过 6 个 `Block`（`model.py:52-63`）时，因果掩码（`model.py:93`）保证 assistant 位置
能 attend 到前面 user 位置——**「理解输入」和「生成输出」由同一栈完成**，
无需独立 encoder，也无需 cross-attention。代价是失去双向理解能力（每个位置只能看左边），
但生成场景够用，且结构最简单、参数最少。

**三种架构分工**：

| 架构 | 代表 | 注意力方向 | 擅长 |
|---|---|---|---|
| Encoder-only | BERT | 双向 | 理解 / 分类 / 抽取 |
| **Decoder-only** | **GPT、GuppyLM** | **因果单向** | **生成 / 对话** |
| Encoder-Decoder | 原版 Transformer、T5、BART | 双向 + 因果 + cross | 输入输出不同的 seq2seq（翻译、摘要） |

这也是 2017 之后行业从 encoder-decoder 转向 decoder-only 的根本原因。

### Q8. tokenizer 的 encode 和 decode 原理是什么？

本项目分词器是 **Byte-Level BPE**，定义在 `prepare_data.py:19-40`。encode / decode 是同一套
映射的正反两个方向，中间隔着一层「字节 ↔ 可打印 Unicode 字符」的转换。

**分词器的四个部件**：

| 部件 | 作用 |
|---|---|
| `pre_tokenizers.ByteLevel` | encode：文本 → 字节 → 可打印字符（`prepare_data.py:23`） |
| `models.BPE` | 核心：按学到的 merge 规则把字符序列合并成 token（`prepare_data.py:22`） |
| `decoders.ByteLevel` | decode：字符 → 字节 → 文本（`prepare_data.py:24`） |
| `post_processor` | 偏移/拼接处理（`prepare_data.py:35`） |

**训练阶段建立了什么**（`train_from_iterator`，存进 `tokenizer.json`）：

1. **词表**：token → id。含特殊 token（`<pad>`/`<|im_start|>`/`<|im_end>`，id 0/1/2，
   `prepare_data.py:12-16`）+ 256 个基础字节 token + 高频子词。
   > `prepare_data.py:10` 设 `VOCAB_SIZE=4096`，但仓库里实际的 `data/tokenizer.json`
   > 是 8000（见第 16 节的不一致备忘）。
2. **merge 规则表**：一串有序的「(符号A,符号B) → 合并符号」。
   BPE 训练算法：从 256 个字节符号出发，反复把**出现频率最高**的相邻对合并，直到达到 4096 个符号。

**encode 原理**（文本 → id），用于 `dataset.py:19`（训练数据）和 `inference.py:74`（prompt）：

1. **特殊 token 切分**：`<|im_start|>` 等先被切出、当**原子**处理，不参与 BPE；
2. **ByteLevel 预处理**：每段文本转成 UTF-8 字节 → 每个字节（0–255）经 GPT-2 的
   `bytes_to_unicode` 映射成**可打印 Unicode 字符**（可见 ASCII 映射为自身；控制符/空格等
   映射到 256 号以上区段）。一个中文字符 = 3 个 UTF-8 字节 = 3 个可打印字符；
3. **BPE 合并**：从字符符号序列出发，反复挑选 merge 表里优先级最高的相邻对合并，直到无法再合并；
4. **查表转 id**：每个符号在词表里查到整数 id，输出 `List[int]`。

> 关键性质：字节级 → 词表覆盖全部 256 字节组合，**永不出现 `<unk>`**，任意语言（含中文、emoji）都能编码。

**decode 原理**（id → 文本），用于 `inference.py:79`：

1. **id → 符号字符串**：每个 id 查词表拿到字符串；
2. **拼接**：把符号字符串直接相连（BPE 合并前就是靠拼接还原）；
3. **ByteLevel 解码**：可打印字符**反映射**回原始字节（`decoders.ByteLevel()`）；
4. **字节 → UTF-8 文本**。

**直观例子**（假设词表里有 `"the"`）：

```
encode: "the" → 字节 [0x74,0x68,0x65] → 字符 't''h''e' → BPE 合成 "the" → [the_id]
decode: [the_id] → "the" → 字节 [0x74,0x68,0x65] → "the"
```

### Q9. 词表里 id 72 对应的是啥？为什么经常出现？

**id 72 = `'Ċ'`，真实含义是换行符 `\n`。** 实测：

```
decode(72)                    -> '\n'
encode('\n')                  -> [72]         # 换行就是单个 token
encode('<|im_start|>user\n')  -> [1, 127, 72] # 1=<|im_start|>, 72=换行
```

**为什么长得像 `Ċ`**：Byte-Level 的「字节 → 可打印字符」映射所致。换行字节 `0x0A`=10
不可打印，GPT-2 把不可打印字节挪到 Unicode `256+10=266` 号位置，`chr(266)='Ċ'`（U+010A）。
所以 `tokenizer.json` 里显示的是「伪装字符」，解码时才还原成 `\n`。

**为什么频繁出现**：对话模板每轮都带换行（`inference.py:100-102`）：

```python
parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
```

每条样本至少 1–2 个 `\n`，所以 72 常是序列里出现最多的 token 之一。又因为它是 **256 个基础字节 token
之一**（不参与 BPE 合并），永远以单个 id 原子出现——这也是它总「单独出现」的原因。

---

## 参考文献

1. Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. arXiv:1706.03762
2. Ba, Kiros & Hinton. *Layer Normalization*. 2016. arXiv:1607.06450
3. He et al. *Deep Residual Learning for Image Recognition*. CVPR 2016. arXiv:1512.03385
4. Srivastava et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014
5. Hendrycks & Gimpel. *Gaussian Error Linear Units (GELUs)*. 2016. arXiv:1606.08415
6. Radford et al. *Language Models are Unsupervised Multitask Learners* (GPT-2). 2019
7. Kingma & Ba. *Adam: A Method for Stochastic Optimization*. ICLR 2015. arXiv:1412.6980
8. Loshchilov & Hutter. *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019. arXiv:1711.05101
9. Loshchilov & Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017. arXiv:1608.03983
10. Micikevicius et al. *Mixed Precision Training*. ICLR 2018. arXiv:1710.03740
11. Pascanu, Mikolov & Bengio. *On the difficulty of training Recurrent Neural Networks*. ICML 2013. arXiv:1211.5063
12. Sennrich et al. *Neural Machine Translation of Rare Words with Subword Units* (BPE). ACL 2016. arXiv:1508.07909
13. Fan, Lewis & Dauphin. *Hierarchical Neural Story Generation*. ACL 2018. arXiv:1805.04833
14. Hoffmann et al. *Training Compute-Optimal Large Language Models* (Chinchilla). 2022. arXiv:2203.15556
15. Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need* (MQA). arXiv:1911.02150
16. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding* (RoPE). arXiv:2104.09864
17. Shazeer. *GLU Variants Improve Transformer* (SwiGLU). arXiv:2002.05202
18. Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. arXiv:2205.14135
19. Zhang & Sennrich. *Root Mean Square Layer Normalization* (RMSNorm). arXiv:1910.07467
