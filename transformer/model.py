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
        src_embed = self.src_embedding(src)  # 中文词索引 → 词向量
        src_embed = self.position_encoding(src_embed)  # 加上位置编码
        # 送入编码器，src_key_padding_mask 屏蔽 pad 位置
        memory = self.transformer.encoder(src=src_embed, src_key_padding_mask=src_pad_mask)
        return memory  # 返回编码结果（作为解码器的 memory）

    def decode(self, tgt, memory, tgt_mask, tgt_pad_mask, src_pad_mask):
        tgt_embed = self.tgt_embedding(tgt)  # 英文词索引 → 词向量
        tgt_embed = self.position_encoding(tgt_embed)  # 加上位置编码
        # 送入解码器：tgt_mask 因果掩码，tgt_key_padding_mask 目标 pad，memory_key_padding_mask 源 pad
        output = self.transformer.decoder(tgt=tgt_embed, memory=memory, tgt_mask=tgt_mask,
                                          tgt_key_padding_mask=tgt_pad_mask,
                                          memory_key_padding_mask=src_pad_mask)
        return self.linear(output)  # 投影到英文词表得到 logits

    def forward(self, src, tgt, src_pad_mask, tgt_pad_mask, tgt_mask):
        memory = self.encode(src, src_pad_mask)  # 编码源语言
        output = self.decode(tgt, memory, tgt_mask, tgt_pad_mask, src_pad_mask)  # 解码生成目标
        return output  # 返回输出
