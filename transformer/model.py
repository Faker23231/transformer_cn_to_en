"""
@Author: zzk
@Date: 2026/8/28
"""
import torch  # PyTorch 深度学习框架
from torch import nn  # PyTorch 神经网络模块
import config  # 项目配置

class PositionEncoding(nn.Module):
    # 正弦/余弦位置编码，为 Transformer 提供位置信息
    def __init__(self, d_model, max_len=500):
        super().__init__()  # 调用父类 nn.Module 初始化
        self.d_model = d_model  # 模型维度
        self.max_len = max_len  # 支持的最大序列长度

        pos = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)  # 位置编号，形状 (max_len, 1)
        _2i = torch.arange(0, self.d_model, step=2, dtype=torch.float)  # 偶数维度下标，形状 (d_model/2,)
        div_term = torch.pow(10000, _2i / self.d_model)  # 频率缩放因子 10000^(2i/d) (d_model/2,)

        sins = torch.sin(pos / div_term)  # 偶数维 sin 值，形状 (max_len, d_model/2)
        coss = torch.cos(pos / div_term)  # 奇数维 cos 值，形状 (max_len, d_model/2)

        pe = torch.zeros(self.max_len, self.d_model, dtype=torch.float)  # 位置编码矩阵，形状 (max_len, d_model)

        pe[:, 0::2] = sins  # 偶数维填 sin
        pe[:, 1::2] = coss  # 奇数维填 cos

        self.register_buffer('pe', pe)  # 注册为缓冲区（不可训练、随模型保存、自动搬 GPU） (max_len, d_model)

    def forward(self, x):
        seq_len = x.size(1)  # 取实际序列长度
        return x + self.pe[:seq_len]  # 取前 seq_len 行位置编码，加到词向量上

class TranslationModel(nn.Module):
    # 中→英 翻译模型（中文是源语言，英文是目标语言）
    def __init__(self, zh_vocab_size, en_vocab_size, zh_padding_index, en_padding_index):
        super().__init__()  # 调用父类初始化
        # 源语言（中文）嵌入层：词索引 → 稠密向量，指定 pad 索引不更新梯度
        self.src_embedding = nn.Embedding(num_embeddings=zh_vocab_size, embedding_dim=config.DIM_MODEL,
                                          padding_idx=zh_padding_index)
        # 目标语言（英文）嵌入层
        self.tgt_embedding = nn.Embedding(num_embeddings=en_vocab_size, embedding_dim=config.DIM_MODEL,
                                          padding_idx=en_padding_index)
        # 位置编码
        self.position_encoding = PositionEncoding(d_model=config.DIM_MODEL)

        # PyTorch 内置 Transformer（编码器+解码器），batch_first=True 表示形状为 (batch, seq, dim)
        self.transformer = nn.Transformer(d_model=config.DIM_MODEL,
                                          nhead=config.NUM_HEADS,
                                          num_encoder_layers=config.NUM_ENCODER_LAYERS,
                                          num_decoder_layers=config.NUM_DECODER_LAYERS,
                                          batch_first=True)

        # 输出投影层：把 DIM_MODEL 维映射到英文词表大小，得到每个位置的英文词得分
        self.linear = nn.Linear(config.DIM_MODEL, en_vocab_size)

    def encode(self, src, src_pad_mask):
        # ===== 步骤 1：输入嵌入 + 位置编码（Input Embedding + Positional Encoding）=====
        # 源序列（中文）查词表 → 稠密向量，再叠加正弦/余弦位置编码注入顺序信息
        src_embed = self.src_embedding(src)  # 中文词索引 → 词向量 (B, L, DIM_MODEL)
        src_embed = self.position_encoding(src_embed)  # 加上位置编码（对应 PE 公式，见 PositionEncoding 类）
        # ===== 步骤 2~5：Encoder 层内（×NUM_ENCODER_LAYERS 层，由 nn.Transformer 内部完成）=====
        # 2 多头自注意力（Q=K=V 都来自 src_embed，h=NUM_HEADS 头）
        # 3 Add & Norm（残差 + LayerNorm）
        # 4 前馈网络 FFN（DIM_MODEL → 4*DIM_MODEL → DIM_MODEL）
        # 5 Add & Norm（第二次）
        # 送入编码器，src_key_padding_mask 屏蔽 pad 位置
        memory = self.transformer.encoder(src=src_embed, src_key_padding_mask=src_pad_mask)
        # ===== 步骤 6：memory 桥（Encoder 最终输出）=====
        # memory：(B, L, DIM_MODEL)，将作为每层 Decoder 交叉注意力（步骤 10）的 K、V
        return memory  # 返回编码结果（作为解码器的 memory）

    def decode(self, tgt, memory, tgt_mask, tgt_pad_mask, src_pad_mask):
        # ===== 步骤 7：输出嵌入 + 位置编码（Output Embedding + PE）=====
        # 目标序列（英文）右移一位后（前面补 <sos>），查词表 → 稠密向量 + 位置编码
        tgt_embed = self.tgt_embedding(tgt)  # 英文词索引 → 词向量 (B, Lt, DIM_MODEL)
        tgt_embed = self.position_encoding(tgt_embed)  # 加上位置编码
        # ===== 步骤 8~13：Decoder 层内（×NUM_DECODER_LAYERS 层，由 nn.Transformer 内部完成）=====
        # 8 掩码多头自注意力（Q=K=V 来自目标序列自己，tgt_mask 因果掩码保证"未来不可见"）
        # 9 Add & Norm（残差 + LayerNorm）
        # 10 交叉注意力 Cross-Attention（Q←步骤 9 输出[目标侧]，K/V←步骤 6 memory[源侧]）
        # 11 Add & Norm（残差 + LayerNorm）
        # 12 前馈网络 FFN（DIM_MODEL → 4*DIM_MODEL → DIM_MODEL）
        # 13 Add & Norm（最后一层 Decoder 的出口）
        # 送入解码器：tgt_mask 因果掩码，tgt_key_padding_mask 目标 pad，memory_key_padding_mask 源 pad
        output = self.transformer.decoder(tgt=tgt_embed, memory=memory, tgt_mask=tgt_mask,
                                          tgt_key_padding_mask=tgt_pad_mask,
                                          memory_key_padding_mask=src_pad_mask)
        # ===== 步骤 14：Linear 投影到词表（512→V，本项目中 DIM_MODEL→英文词表大小）=====
        # 本方法只输出 logits，不显式计算 softmax（步骤 15）与概率分布（步骤 16），由后续阶段承接：
        # ===== 步骤 15：Softmax 归一化 =====
        #   把 V 维 logits 转成概率分布 P(w) = exp(z_w) / Σ_v exp(z_v)。
        #   · 训练阶段：由 train.py 的 nn.CrossEntropyLoss 承接，其内部自动做 log_softmax + NLL，
        #     所以模型里不应再先算 softmax，否则会重复。
        #   · 推理阶段：由 predict.py 的 argmax 承接——softmax 单调递增、不改变 logits 大小顺序，
        #     直接 argmax(logits) 与先 softmax 再取最大值结果相同。
        # ===== 步骤 16：输出概率分布 P(下一个词 | 已生成序列) =====
        #   训练：所有位置并行预测，一次前向得到全部 logits，与右移后的真实目标逐位算交叉熵。
        #   推理：自回归生成——predict.py 每次只取最后一个位置的 argmax 作为下一词，
        #     拼回 decoder 输入后重复 7→16，直到输出 <eos>。这也是推理慢的根源。
        return self.linear(output)  # 投影到英文词表得到 logits (B, Lt, V)

    def forward(self, src, tgt, src_pad_mask, tgt_pad_mask, tgt_mask):
        # ===== 完整执行顺序 1 → 16 =====
        # Encoder 侧（1~6）：源语言 → memory
        memory = self.encode(src, src_pad_mask)  # 编码源语言（步骤 1~6）
        # Decoder 侧（7~14）：目标语言 + memory → logits
        output = self.decode(tgt, memory, tgt_mask, tgt_pad_mask, src_pad_mask)  # 解码生成目标（步骤 7~14）
        # 步骤 15 Softmax + 步骤 16 概率分布：由 train.py 的交叉熵损失（训练）或 predict.py（推理）承接
        return output  # 返回输出 logits (B, Lt, V)
