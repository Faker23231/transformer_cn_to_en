# Transformer 完整顺序图（数据流 + 维度 + 公式 + 代码映射）

> 基于论文 *Attention Is All You Need* (Vaswani et al., 2017) + 你 `D:\study\python\transformer\` 工程实现整理。
> 配置与代码以 `config.py` / `model.py` 为准：`d_model=512, h=8, d_k=64, d_ff=2048, N=6, batch_first=True`。

---

## 0. 维度约定与超参一览

| 符号 | 含义 | base 值 |
|------|------|---------|
| B | batch size | 128 |
| L | 源（中文）序列长度 | ≤ 30 |
| Lt | 目标（英文）序列长度 | ≤ 30 |
| d_model | 词向量 / 隐层维度 | 512 |
| h | 多头注意力的头数 | 8 |
| d_k = d_v | 单头 key / value 维度（= d_model/h） | 64 |
| d_ff | FFN 隐藏层维度（通常 4 × d_model） | 2048 |
| N | Encoder / Decoder 子层堆叠数 | 6 |
| V | 目标语言词表大小 | 由 tokenizer 决定 |
| P_drop | dropout 概率 | 0.1（PyTorch 默认） |

---

## 1. 总览（从输入到输出的 6 大阶段）

| # | 阶段 | 输入 | 输出 | 关键操作 |
|---|------|------|------|----------|
| 0 | 原始输入 | 字符串 | (B, L) int | 分词 / tokenize |
| 1 | Token Embedding + 位置编码 | (B, L) | (B, L, 512) | 查 Embedding 表 + 加 PE |
| 2 | Encoder × N | (B, L, 512) | memory (B, L, 512) | Self-Attn + Add&Norm + FFN + Add&Norm，重复 6 次 |
| 3 | Decoder × N（teacher forcing） | (B, Lt, 512) + memory | (B, Lt, 512) | Masked Self-Attn + Cross-Attn + FFN，每子层接 Add&Norm |
| 4 | Linear | (B, Lt, 512) | (B, Lt, V) | 投影到目标词表 |
| 5 | Softmax | (B, Lt, V) logits | (B, Lt, V) 概率 | 每行归一化 |
| 6 | Loss / Inference | 概率 | 标量 / token | 交叉熵 / argmax / beam search |

> 训练时 Decoder 输入 = 目标序列右移一位（前缀补 `<sos>`），让位置 t 的输入对应 t−1 的真实 token，并用 mask 保持只看历史。

---

## 1.1 顺序编号对照（对应架构图圆圈数字 ①~⑯）

一次前向传播的执行顺序（架构图上每个方块左上角的紫色编号）：

| 编号 | 模块 | 作用 | 张量形状 |
|------|------|------|----------|
| ① | Input Embedding + PE | 源 token 转向量并加位置信息 | (B, L) → (B, L, 512) |
| ② | Multi-Head Self-Attention | 源序列内部互相"看"（无 mask） | (B, L, 512) → (B, L, 512) |
| ③ | Add & Norm | 残差 + 层归一化 | (B, L, 512) |
| ④ | Feed Forward | 逐位置 MLP 升维再降维 | (B, L, 512) → (B, L, 2048) → (B, L, 512) |
| ⑤ | Add & Norm | 残差 + 层归一化 | (B, L, 512) |
| — | **①~⑤ 重复 N=6 次** | Encoder 堆叠 | — |
| ⑥ | memory 传递 | encoder 最终输出给 decoder 当 K、V | (B, L, 512) |
| ⑦ | Output Embedding + PE | 目标 token 转向量（右移一位） | (B, Lt) → (B, Lt, 512) |
| ⑧ | Masked Self-Attention | 目标序列只看历史（因果 mask） | (B, Lt, 512) → (B, Lt, 512) |
| ⑨ | Add & Norm | 残差 + 层归一化 | (B, Lt, 512) |
| ⑩ | Cross-Attention | Q ← Decoder，K、V ← Encoder memory | (B, Lt, 512) |
| ⑪ | Add & Norm | 残差 + 层归一化 | (B, Lt, 512) |
| ⑫ | Feed Forward | 逐位置 MLP | (B, Lt, 512) → (B, Lt, 2048) → (B, Lt, 512) |
| ⑬ | Add & Norm | 残差 + 层归一化 | (B, Lt, 512) |
| — | **⑦~⑬ 重复 N=6 次** | Decoder 堆叠 | — |
| ⑭ | Linear | 隐向量投影到词表 | (B, Lt, 512) → (B, Lt, V) |
| ⑮ | Softmax | 转概率分布 | (B, Lt, V) |
| ⑯ | Output Probabilities | 每个位置的目标词概率 | (B, Lt, V)，每行和 = 1 |

> 记忆口诀：**1 嵌入 → 2 自注意力 → 3 残差 → 4 前馈 → 5 残差**（Encoder 单层）；**7 嵌入 → 8 掩码自注意力 → 10 交叉注意力**（Decoder 单层核心），中间 6 是 encoder→decoder 的 memory 桥；最后 **14 线性 → 15 归一 → 16 概率**。

---

## 2. 输入与位置编码（Embedding + Positional Encoding）

### 2.1 Token Embedding
```python
src_embed = nn.Embedding(zh_vocab_size, d_model, padding_idx=zh_pad)  # (B, L) → (B, L, 512)
```
对应你 `model.py`:
```python
self.src_embedding = nn.Embedding(num_embeddings=zh_vocab_size,
                                  embedding_dim=config.DIM_MODEL,
                                  padding_idx=zh_padding_index)
```

### 2.2 Positional Encoding（论文 Section 3.5）
```
PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )
```
其中 `pos ∈ [0, L)`，`i ∈ [0, d_model/2)`，`PE ∈ R^(L × d_model)`。

为什么这样设计：
1. **sin / cos 各负责一维**，保证相邻位置编码可区分。
2. **频率递减** `10000^(2i/d_model)`：低维（i 小）sin 频率高、变化快，适合捕捉短程位置；高维 sin 几乎不变，适合编码长程相对位置。
3. **相对位置可由线性函数表达**：`PE(pos+k)` 是 `PE(pos)` 的线性组合，便于模型学习相对距离。
4. **零额外参数**：固定不学习，能外推到比训练更长的序列。
5. 与 token embedding **形状相同**，逐元素相加广播即可。

对应你 `model.py`:
```python
pe[:, 0::2] = sins   # 偶数维 = sin
pe[:, 1::2] = coss   # 奇数维 = cos
self.register_buffer('pe', pe)  # 不参与训练，随模型保存
return x + self.pe[:seq_len]
```

### 2.3 缩放（论文 Section 3.4）
部分实现会把 embedding 乘 `√d_model`，避免 embedding 量级压过 PE。你的代码里没显式乘——会在使用 `nn.Transformer` 时被 `batch_first=True` 自动处理。

---

## 3. Encoder × N（每个子层两次 Add & Norm）

每个 Encoder 块严格按以下顺序：

```
x' = LayerNorm( x + Dropout( MultiHeadSelfAttn(x) ) )    # 子层 1
x'' = LayerNorm( x' + Dropout( FFN(x') ) )              # 子层 2
out = x''
```

### 3.1 Multi-Head Self-Attention

数据流（一次 attention）：

| 步 | 动作 | 形状 |
|----|------|------|
| a | 输入 x | (B, L, 512) |
| b | Q = x W_Q, K = x W_K, V = x W_V（三个 Linear） | 各自 (B, L, 512) |
| c | reshape + 转置 → h 个 head | (B, 8, L, 64) × 3 |
| d | `scores = Q K^T / √d_k` | (B, 8, L, L) |
| e | `softmax(scores)` 得到注意力权重 | (B, 8, L, L) |
| f | 加权求和：`head_o = attn @ V` | (B, 8, L, 64) |
| g | Concat h 个 head | (B, L, 512) |
| h | 输出投影 `W_O` | (B, L, 512) |

#### 3.1.1 Scaled Dot-Product Attention（核心公式）

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

- **为什么除 √d_k**：当 d_k 大时，Q K^T 方差变大，softmax 进入饱和区（接近 one-hot），梯度极小；缩放后让 softmax 输入方差≈1，梯度稳定。
- **Mask 处理**：`scores = scores.masked_fill(mask == 0, -1e9)`，未来位置概率为 0。

#### 3.1.2 Multi-Head 公式

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O
$$
$$
\text{head}_i = \text{Attention}(Q W^Q_i,\, K W^K_i,\, V W^V_i)
$$

其中 $W^Q_i, W^K_i, W^V_i \in \mathbb{R}^{512 \times 64}$。

**为什么要多头**：
- 不同 head 学习不同子空间的相关性（句法依赖、长程指代、词性组合…），增加模型容量。
- 单 head 也可学，但拆成多个低维 head 参数量几乎相同（512 → 8×64），并行更友好，正则化隐式增强。

### 3.2 Add & Norm（子层 1）
$$
\text{output}_1 = \text{LayerNorm}\big(x + \text{Dropout}(\text{Sublayer}(x))\big)
$$
- **残差（Add）**：保留原始信号，梯度直通，缓解深层网络退化。
- **LayerNorm**：对每个 token 的 d_model 维做归一化，让激活分布稳定，便于训练深层模型。
- **Dropout**：训练时随机丢弃，防过拟合。

### 3.3 Feed Forward Network (FFN)
$$
\text{FFN}(x) = \max(0,\, x W_1 + b_1)\, W_2 + b_2
$$

| 步 | 形状 |
|----|------|
| 输入 x | (B, L, 512) |
| 第一层 Linear + ReLU | (B, L, 2048) |
| 第二层 Linear | (B, L, 512) |

**为什么升维 → 降维**：
- 升到 d_ff 制造"特征提炼"通道，给模型足够的非线性容量（ReLU 拒绝一半激活）。
- 再降回 d_model 与残差对齐。
- 等价于给每个 token 做一次**位置独立**的 MLP，"thinking"主要发生在这一步。

### 3.4 Add & Norm（子层 2）
与 3.2 相同。

### 3.5 重复 N 次
N=6 个独立子层堆叠，参数不共享。
最终输出即 **encoder memory**，形状 `(B, L, 512)`，作为后续 Decoder Cross-Attention 的 K 和 V。

---

## 4. Decoder × N（三次 Add & Norm）

每个 Decoder 块严格按以下顺序：

```
y' = LayerNorm( y + Dropout( MaskedMultiHeadSelfAttn(y) ) )           # 子层 1
z = MultiHeadCrossAttn(y', memory)                                     # Cross-Attn
z = LayerNorm( y' + Dropout(z) )                                       # 子层 2
out = LayerNorm( z + Dropout(FFN(z)) )                                 # 子层 3
```

### 4.1 Masked Multi-Head Self-Attention（自回归的关键）

公式与 3.1 相同，多一个 **causal mask**：

```
mask = [[1, 0, 0, 0],     # 位置 0 只能看到自己
        [1, 1, 0, 0],     # 位置 1 看到 0,1
        [1, 1, 1, 0],     # 位置 2 看到 0,1,2
        [1, 1, 1, 1]]     # 位置 3 看到全部
scores = scores.masked_fill(mask == 0, -1e9)  # 上三角填 -∞
attn = softmax(scores)
```

为什么必须 mask：训练时如果允许看到未来，模型会"作弊"，推理时无法逐步生成。

### 4.2 Add & Norm（子层 1）
与 Encoder 相同。

### 4.3 Multi-Head Cross-Attention（让 decoder 看见源序列）

唯一与 Encoder 不同点：**Q 来自 decoder 自注意力的输出，K、V 来自 encoder memory**。

| 张量 | 来源 | 形状 |
|------|------|------|
| Q | decoder 子层 1 输出 y' | (B, Lt, 512) |
| K | encoder memory | (B, L, 512) |
| V | encoder memory | (B, L, 512) |

**为什么能让 decoder 学会翻译**：生成目标 token 时需要"对齐"到源序列某位置；Cross-Attention 把这种对齐关系学成注意力权重。
**形状变化细节**：
- Q 经 W_Q 投影 → (B, Lt, 512) → reshape (B, 8, Lt, 64)
- K 经 W_K 投影 → (B, L, 512) → reshape (B, 8, L, 64)
- V 经 W_V 投影 → (B, L, 512) → reshape (B, 8, L, 64)
- scores = Q K^T → **(B, 8, Lt, L)**  ← 注意这里是方阵的"长宽"对应 Lt 与 L
- 加权 V → (B, 8, Lt, 64) → concat → (B, Lt, 512)

### 4.4 Add & Norm（子层 2）
与前面相同。

### 4.5 Feed Forward
与 Encoder 的 FFN 完全一样（结构上是 position-wise MLP）。

### 4.6 Add & Norm（子层 3）
最后一个归一化。

### 4.7 重复 N 次
N=6 个 Decoder 块堆叠。

---

## 5. 输出层

### 5.1 Linear
```python
self.linear = nn.Linear(config.DIM_MODEL, en_vocab_size)  # 512 → V
```
- 输入：(B, Lt, 512)
- 输出：(B, Lt, V) logits
- 权重形状：(512, V)，对每个位置独立做词表打分。

### 5.2 Softmax
$$
p_{t,i} = \frac{\exp(y_{t,i})}{\sum_{j=1}^{V} \exp(y_{t,j})}
$$
- 形状：(B, Lt, V)，每行和为 1。

### 5.3 Loss 与推理
- 训练：`CrossEntropyLoss(logits, target)`（logits 形状 (B, Lt, V)、target 形状 (B, Lt)，内部做 softmax）。
- 推理：自回归 — 把上一步预测 token 当下步输入，逐位生成，常用 `argmax` / beam search / top-k sampling。
- 与 teacher forcing 的区别：训练一次性喂完整目标序列（错位），推理必须逐步生成（速度慢但保证自回归）。

---

## 6. 关键公式汇总（速查表）

| 编号 | 公式 | 用途 |
|------|------|------|
| F1 | `PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))` | 偶数维位置编码 |
| F2 | `PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))` | 奇数维位置编码 |
| F3 | `Attention(Q, K, V) = softmax(QK^T / √d_k) V` | Scaled Dot-Product |
| F4 | `MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O` | 多头融合 |
| F5 | `FFN(x) = max(0, x W_1 + b_1) W_2 + b_2` | 位置前馈网络 |
| F6 | `y = LayerNorm(x + Dropout(Sublayer(x)))` | 残差 + LN |
| F7 | `P = softmax(x W + b)` | 输出概率 |
| F8 | `scores = scores.masked_fill(mask == 0, -1e9)` | 因果 mask 实现 |

---

## 7. 与你 `model.py` 的逐行对照

| 论文模块 | 你代码位置 | 备注 |
|---------|-----------|------|
| Token Embedding | `self.src_embedding` / `self.tgt_embedding` (`nn.Embedding`) | `padding_idx` 让 pad 不更新梯度 |
| Positional Encoding | `class PositionEncoding` | 手写 sin/cos，`register_buffer` |
| Encoder × N | `self.transformer.encoder(src=src_embed, src_key_padding_mask=src_pad_mask)` | `batch_first=True` 形状 (B, L, 512) |
| Decoder × N | `self.transformer.decoder(tgt=..., memory=..., tgt_mask=...)` | `tgt_mask` 是因果 mask，由 `generate_square_subsequent_mask` 生成 |
| Cross-Attention | nn.Transformer 内部自动接入 | 在 decoder 内部使用 memory 作 K,V |
| FFN | nn.Transformer 内部 | 不会暴露出来，d_ff=2048 由 PyTorch 默认 |
| Add & Norm | nn.Transformer 内部 | PyTorch 默认有 layer norm |
| Linear 输出 | `self.linear(...)` | (B, Lt, 512) → (B, Lt, V) |
| Softmax | 训练时由 `CrossEntropyLoss` 自动做，推理时显式 `F.log_softmax` | — |

你的代码注释里把 `Transformer` 内部的 6 层全部交给 PyTorch，所以维度变化由框架完成，但**计算逻辑与本笔记一模一样**。

---

## 8. 时序视角（Mermaid sequence diagram）

```mermaid
sequenceDiagram
    participant Src as Inputs (B, L)
    participant E as Embedding+PE
    participant ENC as Encoder × N
    participant MEM as memory (B, L, 512)
    participant DEC as Decoder × N
    participant OUT as Linear+Softmax
    participant P as Output Probs

    Src->>E: token ids
    E->>ENC: x_enc (B, L, 512)
    loop 每个 encoder 层（共 N=6 次）
        ENC->>ENC: Multi-Head Self-Attn (Q,K,V 同源)
        ENC->>ENC: Add & Norm
        ENC->>ENC: FFN (512→2048→512)
        ENC->>ENC: Add & Norm
    end
    ENC-->>MEM: encoder final (B, L, 512)

    Note over DEC: 输入 = 目标序列右移一位（teacher forcing）
    DEC->>DEC: Masked Self-Attn (Q,K,V 同源，+ causal mask)
    DEC->>DEC: Add & Norm
    DEC->>MEM: 取 K, V
    MEM-->>DEC: K, V (B, L, 512)
    DEC->>DEC: Cross-Attn (Q ← DEC, K,V ← ENC)
    DEC->>DEC: Add & Norm
    DEC->>DEC: FFN + Add & Norm
    DEC->>OUT: x_dec (B, Lt, 512)
    OUT->>P: probs (B, Lt, V)
```

---

## 9. 完整维度流转表（一步一步可追踪）

| 序 | 张量 / 运算 | 形状 |
|----|-------------|------|
| 0  | input ids（src / tgt） | (B, L) / (B, Lt) |
| 1  | token embedding | (B, L, 512) / (B, Lt, 512) |
| 2  | + PE | (B, L, 512) / (B, Lt, 512) |
| 3  | Q/K/V 线性投影（×3） | 各自 (B, L, 512) |
| 4  | reshape 到多头 | (B, h=8, L, d_k=64) × 3 |
| 5  | `scores = Q K^T / √d_k` | (B, 8, L, L) |
| 6  | `softmax(scores)` | (B, 8, L, L) |
| 7  | `attn @ V` | (B, 8, L, 64) |
| 8  | concat 8 个 head | (B, L, 512) |
| 9  | 输出投影 W_O | (B, L, 512) |
| 10 | **Add & Norm #1** | (B, L, 512) |
| 11 | FFN 第一层 + ReLU | (B, L, 2048) |
| 12 | FFN 第二层 | (B, L, 512) |
| 13 | **Add & Norm #2** | (B, L, 512) |
| 14 | encoder final → memory | (B, L, 512) |
| 15 | decoder input（target shifted right） | (B, Lt, 512) |
| 16 | Masked Self-Attn 内：scores | (B, 8, Lt, Lt) |
| 17 | Masked Self-Attn 输出 | (B, Lt, 512) |
| 18 | **Add & Norm #1（D）** | (B, Lt, 512) |
| 19 | Cross-Attn：scores | **(B, 8, Lt, L)** |
| 20 | Cross-Attn 输出 | (B, Lt, 512) |
| 21 | **Add & Norm #2（D）** | (B, Lt, 512) |
| 22 | FFN | (B, Lt, 2048) → (B, Lt, 512) |
| 23 | **Add & Norm #3（D）** | (B, Lt, 512) |
| 24 | decoder final | (B, Lt, 512) |
| 25 | Linear | (B, Lt, V) |
| 26 | Softmax | (B, Lt, V) |
| 27 | Loss / argmax | scalar / tokens |

---

## 10. 常见追问（FAQ）

### Q1：Encoder 和 Decoder 的 Self-Attention 区别？
Encoder 的 Self-Attention 没有 mask，token 间全连接，双向看。
Decoder 的 Self-Attention 加 causal mask，位置 t 只看 ≤ t，自回归因果。

### Q2：为什么要 Cross-Attention？
让 Decoder 在生成每个目标 token 时都能"读"到完整源序列。通过把 Encoder 的 memory 作为 K、V 实现。

### Q3：为什么用 LayerNorm 不用 BatchNorm？
- BN 在序列模型里对 batch 长度敏感、推理时需要统计 running mean/var；
- LN 对单个样本的所有特征维度做归一化，与 batch 无关，对变长序列友好；
- 实测：Transformer 类模型 LN 训练更稳定。

### Q4：Q/K/V 三个矩阵学到了什么？
- **W_Q** 学"我在找什么"——把当前 token 编码成查询向量；
- **W_K** 学"我能提供什么"——把上下文 token 编码成键向量；
- **W_V** 学"我能贡献什么信息"——值向量。

### Q5：position-wise FFN 的 position-wise 什么意思？
FFN 对每个 token 独立做相同的 MLP 变换（权重共享），只是不同 token 走相同计算路径，但输入不同。即 `FFN(x_t) = max(0, x_t W_1 + b_1) W_2 + b_2`，与 t 无关。

### Q6：你的 batch_first=True 改变了什么？
原论文数学公式按 (L, B, d)，PyTorch `batch_first=True` 把它改成 (B, L, d)。计算流程不变，只是数据排布不同——所以画图/学习时按 (B, L, d) 看就行。

### Q7：训练 / 推理时 Decoder 行为差异？
- 训练：teacher forcing，输入是真实目标右移，Q/K/V 形状 `(B, Lt, 512)`，一次性并行算所有位置；
- 推理：自回归，只喂 `<sos>` 让模型自生成 `tok_1`，再把 `tok_1` 拼回去生成 `tok_2`…速度慢、串行。

---

## 11. 一句话总结

> Transformer = **Embedding+PE** 把离散 token 变成带位置信息的向量 →
> **Encoder × N**（Self-Attn + FFN，配残差 & LN）把源序列压缩成 memory →
> **Decoder × N**（Masked Self-Attn + Cross-Attn(memory) + FFN）逐步生成目标 →
> **Linear + Softmax** 把隐向量映射成词概率；核心是 `Attention(Q,K,V) = softmax(QK^T/√d_k) V`。
