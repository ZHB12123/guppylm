# GuppyLM 量化策略全解

本文档从“为什么量化”讲到“每一种策略具体在量化什么”，再把概念映射到本项目
`guppylm/qat.py` 的 eager QAT 策略语法和实现。它偏概念与选型；具体实验命令和评测流程见
README 的 QAT / Evaluation 部分。

## 目录

1. [量化的基本问题](#1-量化的基本问题)
2. [五个正交维度](#2-五个正交维度)
3. [粒度：谁和谁共享 scale](#3-粒度谁和谁共享-scale)
4. [数据类型](#4-数据类型)
5. [激活量化：static vs dynamic](#5-激活量化static-vs-dynamic)
6. [PTQ 与 QAT](#6-ptq-与-qat)
7. [本项目的策略语法](#7-本项目的策略语法)
8. [逐策略讲解](#8-逐策略讲解)
9. [怎么选](#9-怎么选)
10. [怎么评测](#10-怎么评测)
11. [常见坑与 FAQ](#11-常见坑与-faq)
12. [术语表](#12-术语表)
13. [与项目代码的对应](#13-与项目代码的对应)

---

## 1. 量化的基本问题

### 1.1 量化在省什么

量化把高精度浮点（fp32/fp16/bf16）换成低精度表示，主要省四件事：

1. **存储**：权重从 4 字节变成 1 字节（int8/FP8）或 0.5 字节（int4）。
2. **带宽**：推理时读权重、读激活的字节数变少，通常比算力更容易成为瓶颈。
3. **算力**：int8 / FP8 张量核心的吞吐通常高于 fp16/bf16。
4. **缓存**：小模型和端侧场景里，权重能放进更小的 cache / 内存。

代价是**量化误差**。误差来自舍入、截断、scale 粒度不够细、激活分布随输入变化等。

### 1.2 仿射量化公式

对一个张量 \(x\)，最常见的仿射（affine）量化是：

```text
q = clamp(round(x / s) + z, qmin, qmax)
x_hat = s * (q - z)
```

- `s`：scale，浮点数。
- `z`：zero point，整数，表示浮点 0 对应的量化值。
- `[qmin, qmax]`：量化范围，例如 int8 的 `[-128, 127]` 或 uint8 的 `[0, 255]`。
- `x_hat`：反量化后的近似值。

权重通常用**对称**量化（`z = 0`）：

```text
s = max(|W|) / qmax
q = clamp(round(W / s), -qmax, qmax)
```

激活常用**非对称**量化，因为激活分布往往不是以 0 为中心：

```text
s = (max(x) - min(x)) / (qmax - qmin)
z = round(qmin - min(x) / s)
```

### 1.3 对称 vs 非对称

| | 对称 | 非对称 |
|---|---|---|
| zero point | 0 | 非 0 |
| 典型用途 | 权重 int8 | 激活 uint8 |
| 优点 | 实现简单、kernel 友好 | 能更好覆盖非对称分布 |
| 缺点 | 对偏移分布浪费范围 | 多一个 zero point，转换稍复杂 |

权重 signed int8 对称 + 激活非对称是常见组合；本项目 eager 的 int8 激活也走非对称 fake quant。

### 1.4 误差从哪里来

1. **舍入误差**：`round` 到最近的量化格点。
2. **截断误差**：超出 `[qmin, qmax]` 的值被 clamp。
3. **scale 粒度**：一个 scale 覆盖的元素越多，离群值越容易拖累其他元素。
4. **激活分布漂移**：校准集和真实输入分布不一致时，静态 scale 会失配。
5. **低比特**：int4/int2 的格点非常稀疏，误差显著大于 int8。

---

## 2. 五个正交维度

看一个量化策略，先拆成五个问题：

| 维度 | 常见取值 | 回答的问题 |
|---|---|---|
| 量化对象 | weight-only、W8A8、KV cache | 量化权重、激活，还是缓存？ |
| 数据类型 | int8、uint8、int4、FP8、MXFP8 | 每个数用什么格式表示？ |
| 粒度 | per-tensor、per-row、per-group、per-token、per-block | 多少个元素共享一个 scale？ |
| 激活时机 | static、dynamic | scale 是校准一次，还是每次前向重算？ |
| 训练方式 | PTQ、QAT | 量化后是否继续训练？ |

“W8A8”“weight-only”只描述了第一维；“int8/rowwise”“fp8-dyn”还描述了第二、三、四维。

---

## 3. 粒度：谁和谁共享 scale

### 3.1 权重的形状

线性层权重 \(W \in \mathbb{R}^{out \times in}\)。常见粒度：

| 粒度 | scale 数量 | 说明 |
|---|---:|---|
| per-tensor | 1 | 整个权重一个 scale |
| per-row / per-channel | `out` | 每个输出通道一个 scale，沿 `in` 维共享 |
| per-group | `out * ceil(in / G)` | 每 `G` 个输入元素一个 scale |
| per-block | 类似 per-group | MX 格式常见 block=32 |

`rowwise` 在权重上就是 per-output-channel：`W[o, :]` 共享一个 scale。它比 per-tensor 细，
能缓解“某个输出通道有大离群值，拖累整张权重”的问题。

### 3.2 激活的形状

Transformer 线性层激活通常是 \(X \in \mathbb{R}^{B \times T \times C}\)：

| 粒度 | scale 数量 | 说明 |
|---|---:|---|
| per-tensor | 1 | 整个 batch 一个 scale |
| per-token | `B * T` | 每个 token 的 `C` 维向量一个 scale |
| per-token-block | `B * T * ceil(C / 32)` | 每个 token 内每 32 个通道一个 scale（MXFP8） |

“per-token”不是“每个元素一个 scale”，而是“每个 token 向量一个 scale”。它比 per-tensor 细，
能适应不同 token 的幅度差异。

### 3.3 scale 开销

以 int8 权重、fp32 scale 为例：

| 策略 | 权重 bits | scale 开销 | 合计约 |
|---|---:|---:|---:|
| per-tensor int8 | 8 | 32 bit / 整个张量 | ≈ 8 |
| per-row int8（in=512） | 8 | 32 / 512 bit per weight | ≈ 8.06 |
| group32 int8 | 8 | 32 / 32 = 1 bit per weight | ≈ 9 |
| group32 uint8（含 zero point） | 8 | 40 / 32 = 1.25 bit | ≈ 9.25 |
| MXFP8（E8M0） | 8 | 8 / 32 = 0.25 bit | ≈ 8.25 |
| group32 int4 | 4 | 1 bit | ≈ 5 |
| MXFP4（E8M0） | 4 | 0.25 bit | ≈ 4.25 |

粒度越细，精度通常越好，但 scale 开销和 kernel 复杂度也越高。

---

## 4. 数据类型

### 4.1 整数：int8 / uint8 / int4 / int2

- **int8**：范围 `[-128, 127]`，对称，权重最常用。
- **uint8**：范围 `[0, 255]`，非对称，激活常用；zero point 吸收偏移。
- **int4 / int2**：范围更小，通常必须配 group（如 group32/64/128），否则误差很大。
- **uint4 等**：非对称低比特，较少见。

低比特的关键不是“位数”，而是**格点密度**。int4 只有 16 个格点，离群值稍大就会明显失真。

### 4.2 FP8：E4M3 与 E5M2

| | E4M3 | E5M2 |
|---|---|---|
| 位布局 | 1 sign + 4 exponent + 3 mantissa | 1 sign + 5 exponent + 2 mantissa |
| 最大有限值 | 448 | 57344 |
| 最小正 normal | \(2^{-6}\) | \(2^{-14}\) |
| 特点 | 精度高、范围窄 | 范围大、精度低 |
| 典型用途 | 权重、激活 | 梯度、大范围数据 |

FP8 的舍入发生在“浮点格点”上，不是均匀整数格点；越靠近 0 格点越密，越远离 0 越稀。
所以 FP8 对离群值比 int8 更宽容，但尾数少，近零精度不如 int8。

### 4.3 MXFP8：block-scaled FP8

MXFP8 不是“再加一个 torch dtype”，而是 OCP MX 的 block 格式：

- 每 **32 个元素**共享一个 **E8M0 scale**（8-bit 指数，值 \(2^{e-127}\)）。
- 元素本身是 E4M3 或 E5M2。
- 常见 scale 计算是 RCEIL：\(2^{\lceil \log_2(\max|x| / max\_pos) \rceil}\)。
- 存储开销：8 bit 元素 + 8 bit / 32 = **8.25 bit/元素**。

它和普通 FP8 + per-group affine scale 的区别：

| | 普通 FP8 + group32 | MXFP8 |
|---|---|---|
| 元素 | E4M3/E5M2 | E4M3/E5M2 |
| scale | fp32 affine scale（可含 zero point） | E8M0 幂次 scale |
| scale 数量 | 每 32 个元素一个 | 每 32 个元素一个 |
| 存储 | 4 字节 / 32 元素 | 1 字节 / 32 元素 |
| 硬件 | 取决于后端 | 需要 MX 格式 kernel |

一句话：**MXFP8 是“E8M0 共享指数 + FP8 元素 + 固定 block 布局”，不是简单的 FP8 低比特版。**

### 4.4 其他格式

- **FP16/BF16**：通常作为“不量化”的参考精度；BF16 范围大、尾数少。
- **NF4**：4-bit 非均匀格点，常见于 QLoRA。
- **HiFloat8**：厂商自定义 8-bit 浮点，需要平台规格与 kernel。
- **MXFP4/MXINT4**：MX 系列的低比特变体，block scale 规则类似。

本项目当前支持：int2–int8/uint2–uint8、FP8（eager QAT）。MXFP8 作为格式概念保留在本文，
但项目当前只提供 eager QAT。

---

## 5. 激活量化：static vs dynamic

### 5.1 Static

在校准集上跑一遍，统计激活的 min/max，固定 scale，推理时不再变。

- 优点：推理时没有动态 qparams 计算，kernel 更简单、更快。
- 缺点：校准集分布和真实输入不一致时，误差会放大；对长尾/开放输入更敏感。
- 需要：校准数据、observer、足够的 batch。

### 5.2 Dynamic

每次前向根据当前激活计算 scale。

- 优点：不需要校准；对分布漂移更稳。
- 缺点：运行时多一次 reduction，kernel 更复杂；某些后端不支持。
- 项目里 `int8-dyn`、`fp8-dyn` 都是 dynamic。

### 5.3 per-tensor vs per-token

- per-tensor：一个 batch 一个 scale。实现最简单，但不同 token 幅度差异大时误差大。
- per-token：每个 token 一个 scale。对 Transformer 激活更自然，尤其适合长尾 token。
- per-token-block：每个 token 内再按 32 分块，MXFP8 的做法。

---

## 6. PTQ 与 QAT

### 6.1 PTQ

Post-Training Quantization：拿训练好的 fp32 模型，校准 scale，直接量化，不更新权重。

- 快、便宜。
- int8 weight-only / per-row 通常已经很好。
- 低比特、静态激活、分布敏感场景容易掉点。

### 6.2 QAT

Quantization-Aware Training：训练时在 forward 里模拟量化，让权重学会“适应量化误差”。

核心是 **fake quant + STE**：

```text
x_hat = Q(x)                  # 量化再反量化
y = x + (x_hat - x).detach()  # forward 用 x_hat，backward 梯度直接传给 x
```

- forward 看到的是量化后的值。
- backward 用 straight-through estimator，把梯度近似为恒等。
- 权重更新会主动补偿量化误差。

### 6.3 常见 QAT 技巧

- **Observer**：统计 min/max，更新 scale。
- **Range learning / LSQ**：把 scale 也作为可学习参数。
- **PACT**：学习激活的 clip 阈值。
- **EMA observer**：用滑动平均稳定 scale。

项目通过 `--qat-range-learning` 支持把权重 scale/zero-point 作为可训练参数。

### 6.4 PTQ 与 QAT 的取舍

| | PTQ | QAT |
|---|---|---|
| 成本 | 低 | 高 |
| 掉点 | int8 通常很小 | 可恢复大部分 PTQ 损失 |
| 低比特 | 容易崩 | 更可行 |
| 静态激活 | 校准敏感 | 可适应 |
| 部署 | 直接 convert | 需要保存 fake-quant 状态并重放 |

QAT 恢复率的常用口径：

```text
recovery = (metric_QAT - metric_PTQ) / (metric_fp32 - metric_PTQ)
```

`1` 表示完全恢复，`0` 表示没恢复，负值表示 QAT 后更差。

---

## 7. 本项目的策略语法

### 7.1 语法

```text
[<activation>[-<activation_granularity>]+]<weight_dtype>[/<weight_granularity>]
```

- `activation`：`int8-dyn`、`fp8-dyn`，可省略。
- `weight_dtype`：`int2..int8`、`uint2..uint8`、`fp8`。
- `weight_granularity`：`tensorwise`、`rowwise`（别名 `channel`）、`group<N>`。
- 激活的 `rowwise` 表示 per-token。

例子：

| spec | 含义 |
|---|---|
| `int8/rowwise` | int8 权重，每输出行一个 scale；激活 fp32 |
| `int8/tensorwise` | int8 权重，整个张量一个 scale；激活 fp32 |
| `int8-dyn+int8/rowwise` | 动态 int8 激活（未指定粒度时默认 per-token） |
| `int4/group32` | int4 权重，每 32 个输入一个 scale（weight-only） |
| `int8-dyn+int4/group32` | W4A8，动态 int8 激活 + int4 group 权重 |
| `fp8-dyn-rowwise+fp8/rowwise` | FP8 W8A8，per-token 动态激活 |

### 7.2 预设

| 预设 | 展开 |
|---|---|
| `int8-weight-only` | `int8/rowwise` |
| `int4-weight-only` | `int4/group32` |
| `int8-dynamic-int8-weight` | `int8-dyn-rowwise+int8/rowwise` |
| `int8-dynamic-int4-weight` | `int8-dyn-rowwise+int4/group32` |
| `int8-tensorwise-dynamic-int8-weight` | `int8-dyn-tensorwise+int8/tensorwise` |
| `fp8-weight-only` | `fp8/rowwise` |
| `fp8-dynamic-fp8-weight` | `fp8-dyn-rowwise+fp8/rowwise` |

未显式写激活粒度时，eager 模式会把激活解析成权重粒度（`tensorwise`/`rowwise`），
group 权重则默认 per-token。`resolved()` 会把最终 spec 写入 checkpoint 的 `config.json`。

### 7.3 本项目的 eager 实现

| | eager |
|---|---|
| 实现 | torchao `quantize_` 替换 `nn.Linear` / `nn.Embedding` |
| 支持 dtype | int2–8/uint2–8、FP8 |
| 粒度 | per-tensor/row/group；激活 per-tensor/per-token |
| 激活时机 | 动态 |
| 部署 | fake quant，推理时重放；不生成真实量化图 |
| 平台 | CPU、CUDA、MPS、Ascend（`--device npu`） |

eager 的目标是**训练期数值模拟**：它能让权重适应量化误差，但不负责把模型转换成
int8/FP8 kernel。需要真实低精度推理时，要在模型导出后接目标平台的量化工具链。

## 8. 逐策略讲解

### 8.1 `int8/rowwise`（weight-only）

- 权重量化：int8，每输出行一个 scale。
- 激活：不量化。
- 优点：几乎无损，适合质量优先；实现简单；CPU/GPU/NPU 都容易支持。
- 缺点：只省权重存储/带宽，不省激活带宽，也不一定能用 int8 计算。
- 项目：eager 支持；适合质量基线和部署前的保守选择。

### 8.2 `int8/tensorwise`（weight-only）

- 权重量化：int8，整个张量一个 scale。
- 激活：不量化。
- 优点：scale 最少，元数据最小。
- 缺点：离群值会拖累整张权重，通常比 per-row 差。
- 项目：eager 支持；适合做粒度对照。

### 8.3 `int8-dyn+int8/rowwise`（W8A8 动态）

- 权重：int8 per-row。
- 激活：动态 int8 per-token。
- 优点：比 weight-only 省激活带宽，动态激活不需要校准。
- 缺点：激活量化误差；per-token 动态 qparams 有额外开销。
- 项目：eager 支持；是默认的 int8 W8A8 实验起点。

### 8.4 `int8-dyn-tensorwise+int8/tensorwise`

- 权重 per-tensor + 激活 per-tensor。
- 最激进的 int8 组合，元数据最少，精度通常最差。
- 适合做“粒度下限”对照；项目 eager 支持。

### 8.5 `fp8/rowwise`（FP8 weight-only）

- 权重：FP8 E4M3/E5M2，每输出行一个 scale。
- 激活：fp32。
- 优点：权重存储小，FP8 范围比 int8 宽；对离群值更宽容。
- 缺点：仍然只省权重；真实加速需要 FP8 kernel。
- 项目：eager 支持；也可选 `fp8_e5m2`。

### 8.6 `fp8-dyn-rowwise+fp8/rowwise`（FP8 W8A8）

- 权重 FP8 per-row；激活 FP8 动态 per-token。
- 优点：权重和激活都低精度，潜在 FP8 张量核心加速；per-token 适应 token 幅度。
- 缺点：激活量化误差；动态 qparams；eager 只模拟，不生成 FP8 kernel。
- 项目：eager 支持；适合做 FP8 质量实验。

### 8.7 `int8-dyn-rowwise+int8/group32`

- 权重 int8 per-group32；激活动态 per-token。
- 优点：group 比 row 更细，适合权重离群值；per-token 适应激活。
- 缺点：scale 开销 1 bit/weight。
- 项目：eager 支持；是 int8 精度和开销的折中。

### 8.8 `int4/group32`（weight-only / W4A8）

- `int4/group32` 是 weight-only（激活 fp32）；`int8-dyn+int4/group32` 才是 W4A8。
- 优点：约 5 bit/weight，压缩率最高。
- 缺点：格点稀疏，掉点明显；需要 group。
- 项目：eager 支持；适合压缩率实验。

### 8.9 `uint8` 权重

- 非对称 8-bit 权重，scale + zero point。
- 通常用于激活；权重一般用 signed int8 对称。
- 项目：eager 支持，适合做权重对称/非对称对照。

> MXFP8 作为 block-scaled FP8 格式仍在第 4.3 节介绍，但本项目当前只提供 eager QAT，
> 不包含 MXFP8 的训练/转换实现。

## 9. 怎么选

### 9.1 按目标

| 目标 | 建议 |
|---|---|
| 质量优先、只省权重 | `int8/rowwise` 或 `fp8/rowwise` |
| 质量 + 激活带宽 | `int8-dyn+int8/rowwise` 或 `fp8-dyn-rowwise+fp8/rowwise` |
| 最大压缩 | `int4/group32`；W4A8 用 `int8-dyn+int4/group32` |
| 权重离群值多 | per-row 或 group，不要 per-tensor |
| 激活离群值多 | per-token；FP8 E5M2 可作对照 |
| 低比特基线 | `int8-dyn-tensorwise+int8/tensorwise` |
| Ascend 训练 | `--device npu` + eager QAT |
| 真实低精度推理 | eager QAT 之后接目标平台的导出/量化工具链 |

### 9.2 简单决策树

```text
只是比较生成质量吗？
├─ 是：用 eager QAT
│  ├─ 质量优先 → int8/rowwise / fp8/rowwise
│  ├─ 质量+带宽 → int8-dyn+int8/rowwise / fp8-dyn-rowwise+fp8/rowwise
│  ├─ 压缩优先 → int4/group32（或 W4A8）
│  └─ 粒度对照 → int8/tensorwise、group32、per-token 组合
└─ 否：需要真实低精度部署？
   └─ eager QAT 只做数值模拟；导出模型后接目标平台的量化/编译工具链
```

---

## 10. 怎么评测

光看 loss 不够。建议至少看四层：

1. **语言质量**：loss / PPL、top-1、KL、cosine、SQNR。
2. **生成行为**：终止率、空回复、循环重复、可读性、角色关键词。
3. **与基线一致性**：exact match、ROUGE-L（对 fp32 回复）。
4. **人工/LLM 评审**：盲评胜/平/负、1–5 分。

原因：teacher-forced loss 好看，不代表自由解码不循环；per-tensor 量化可能 PPL 只涨一点，
但生成开始复读。文章里应把“生成行为”作为一级指标。

实验设计、命令和报告字段见 README 的 QAT / Evaluation 部分。

---

## 11. 常见坑与 FAQ

### 为什么权重常用 per-row，而不是 per-tensor？

线性层不同输出通道的权重幅度差异很大，per-tensor 会被最大通道拖累；per-row 每个输出通道
独立 scale，通常明显更稳。

### 为什么激活常用 per-token？

不同 token 的激活幅度差异大；per-tensor 一个 scale 覆盖整个 batch，容易被少数大值主导。
per-token 每个 token 独立 scale，更贴合 Transformer 激活。

### 为什么权重常用对称，激活常用非对称？

权重通常以 0 为中心，对称 int8 合适；激活分布往往偏斜，非对称量化（zero point）能更好
利用量化范围。unsigned 只是一个常见容器选择，关键在是否对称。

### FP8 E4M3 和 E5M2 怎么选？

E4M3 尾数多、精度高、范围窄；E5M2 范围大、精度低。权重/激活优先 E4M3；有明显大范围离群值
时用 E5M2 对照。

### MXFP8 和 FP8 + group32 一样吗？

不一样。普通 FP8 group32 是“每 32 个元素一个 affine fp32 scale”；MXFP8 是“每 32 个元素
一个 E8M0 幂次 scale + 固定 block 布局”。MXFP8 的 scale 开销更低（1 字节/32），但需要
block-aware kernel。

### 为什么 int4 目前只在 eager 里？

torchao 的 eager fake-quant 模块直接支持 int4 group；把低比特权重变成真实打包格式需要
后端 kernel/工具链。本项目只做 eager 质量实验，不提供低比特图转换。

### 为什么 `lm_head` 默认不量化？

它与 `tok_emb` 共享权重，直接决定 logits；量化它通常对 top-1 和生成一致性影响很大。
项目默认 `--qat-exclude lm_head`，把它作为单独消融变量。

### fake quant 和真实部署有什么区别？

fake quant 只是在 forward 里模拟量化/反量化，权重仍是 PyTorch 张量；真实部署需要把模型
导出、打包成低精度格式，并接目标平台的量化 kernel。eager QAT 只负责前者，后者由平台的
导出/编译工具链负责。

---

## 12. 术语表

| 术语 | 含义 |
|---|---|
| PTQ | Post-Training Quantization，训练后量化 |
| QAT | Quantization-Aware Training，量化感知训练 |
| fake quant | 训练时模拟量化/反量化 |
| STE | Straight-Through Estimator，直通梯度 |
| per-tensor | 整个张量共享一个 scale |
| per-channel / per-row | 每个输出通道/行共享一个 scale |
| per-group | 每 G 个元素共享一个 scale |
| per-token | 每个 token 向量共享一个 scale |
| per-block | 固定 block（如 32）共享一个 scale |
| W8A8 | 8-bit 权重 + 8-bit 激活 |
| weight-only | 只量化权重，激活保持高精度 |
| E4M3 / E5M2 | FP8 的两种位布局 |
| E8M0 | 只有指数位的 8-bit scale 格式 |
| MXFP8 | block-scaled FP8（E8M0 + FP8 元素） |
| observer | 统计 min/max 以计算 scale 的模块 |
| calibration | 用数据跑一遍 observer |
| convert | 把 fake-quant 图转成真实量化图 |
| SQNR | 信号量化噪声比 |
| PPL | 困惑度 |

---

## 13. 与项目代码的对应

| 概念 | 代码 |
|---|---|
| 策略解析/预设 | `guppylm/qat.py` 的 `_SPEC_RE`、`PRESETS`、`resolve_strategy` |
| eager QAT | `build_qat_config`、`_prepare_eager_qat` |
| 模块选择 | `selected_modules` |
| float8 设备回退 | `_use_cpu_float8_where_unsupported` |
| 推理重放 | `guppylm/inference.py` |
| 评测指标 | `guppylm/evaluate.py` |

一句话总结：**先确定量化对象（weight-only / W8A8），再选数据类型（int8/FP8），再选粒度
（per-tensor/row/group/token/block），再决定 PTQ/QAT，最后把真实低精度推理交给目标平台的
导出/量化工具链。** 这些选择共同决定精度、体积和训练成本。
