"""
@Author: zzk
@Date: 2026/8/28
"""

import time                          # 时间模块，用于生成日志文件夹名
import torch                         # PyTorch 深度学习框架
from torch.nn import CrossEntropyLoss  # 交叉熵损失函数（用于分类/翻译任务）
from torch.utils.tensorboard import SummaryWriter  # TensorBoard 记录训练指标
from tqdm import tqdm                # 进度条显示库

from dataset import get_dataloader   # 导入数据加载函数
from tokenizer import ChineseTokenizer, EnglishTokenizer  # 中英文分词器
import config                        # 配置文件（路径、超参数等）
from model import TranslationModel   # 翻译模型

def train_one_epoch(dataloader, model, loss_function, optimizer, device, scheduler=None):
    model.train()                     # 切换到训练模式（启用 dropout、batch norm 等）
    total_loss = 0                    # 累加整个 epoch 的损失总和

    # 遍历数据加载器里的每个 batch，(src=中文输入, tgt=英文目标)
    # src: (B, S) = (batch大小, 源句子长度)；tgt: (B, T) = (batch大小, 目标句子长度)
    for src, tgt in tqdm(dataloader, desc='训练'):
        src = src.to(device)          # 把输入移到 GPU/CPU 设备，形状仍为 (B, S)
        tgt = tgt.to(device)          # 把目标移到设备，形状仍为 (B, T)

        # 生成 src 的 padding 掩码：标记 src 中等于 <pad> 的位置为 True
        # 逐元素比较，结果形状 (B, S)，True 表示该位置是 <pad>
        src_pad_mask = (src == model.src_embedding.padding_idx)
        # 生成 tgt 的 padding 掩码：标记 tgt 中等于 <pad> 的位置为 True
        # 结果形状 (B, T)
        tgt_pad_mask = (tgt == model.tgt_embedding.padding_idx)

        # tgt_input = 去掉最后一个 token（作为解码器输入，teacher forcing）
        # (B, T) -> (B, T-1)：每行去掉最后一列
        tgt_input = tgt[:, :-1]
        # tgt_output = 去掉第一个 token（作为要预测的目标）
        # (B, T) -> (B, T-1)：每行去掉第一列，与 tgt_input 错开一位形成"用前一个词预测后一个词"
        tgt_output = tgt[:, 1:]

        # 生成解码器用的因果掩码（下三角掩码，防止看到未来位置）
        # tgt_input.shape[1] = T-1；generate_square_subsequent_mask(T-1) 返回 (T-1, T-1) 方阵
        tgt_mask = model.transformer.generate_square_subsequent_mask(tgt_input.shape[1]).to(device)

        optimizer.zero_grad()         # 清空上一轮累积的梯度
        # 前向传播：模型根据 src、tgt_input 及掩码得到输出
        # tgt_pad_mask[:, :-1]：(B, T) -> (B, T-1)；output：(B, T-1, V) = (batch, 序列, 词表大小)
        output = model(src, tgt_input, src_pad_mask, tgt_pad_mask[:, :-1], tgt_mask)

        # 计算损失：把输出 reshape 成 (N, V)，目标拉平成 1 维 (N,)
        # 其中 N = B * (T-1)，满足交叉熵损失 (预测(N,V), 标签(N,)) 的形状要求
        # output.reshape(-1, V)：(B, T-1, V) -> (B*(T-1), V)
        # tgt_output.reshape(-1)：(B, T-1) -> (B*(T-1),)
        loss = loss_function(
            output.reshape(-1, output.shape[-1]),
            tgt_output.reshape(-1)
        )

        loss.backward()               # 反向传播，计算梯度
        optimizer.step()              # 更新模型参数
        if scheduler is not None:
            scheduler.step()          # 每个 batch 更新一次学习率（warmup 阶段）

        total_loss += loss.item()     # 累加本 batch 的损失值（转成 Python 数值）

    return total_loss / len(dataloader)  # 返回整个 epoch 的平均损失

def train():
    # 选择设备：有 GPU 用 GPU，否则用 CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader = get_dataloader()     # 获取训练数据加载器

    # 从词表文件加载中英文分词器,为了给下面用
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 创建翻译模型，传入中英文词表大小和各自 pad 索引，并移到设备
    model = TranslationModel(
        zh_tokenizer.vocab_size,      # 中文词表大小（输入词表）
        en_tokenizer.vocab_size,      # 英文词表大小（输出词表）
        zh_tokenizer.pad_token_index, # 中文 <pad> 索引
        en_tokenizer.pad_token_index  # 英文 <pad> 索引
    ).to(device)

    # 交叉熵损失，忽略目标中的 <pad> 位置（不计算损失）
    loss_function = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_index)
    # Adam 优化器，学习率来自配置
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # 学习率 warmup 调度器：前 WARMUP_STEPS 步学习率从 0 线性增长到 LEARNING_RATE，
    # 之后保持不变。这是 Transformer 训练的标准做法，能显著改善收敛。
    def lr_lambda(step):
        if step < config.WARMUP_STEPS:
            return step / config.WARMUP_STEPS  # warmup 阶段线性增长
        return 1.0  # warmup 后保持恒定学习率
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # TensorBoard 记录器，日志目录按当前时间命名（每次运行独立文件夹）
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')          # 记录最优损失，初始化为正无穷

    # 训练多个 epoch
    for epoch in range(1, config.EPOCHS + 1):
        print(f'========== Epoch {epoch} ==========')
        # 训练一个 epoch，得到平均损失
        avg_loss = train_one_epoch(dataloader, model, loss_function, optimizer, device, scheduler)
        print(f'平均损失: {avg_loss:.4f}')
        writer.add_scalar('Loss', avg_loss, epoch)   # 记录到 TensorBoard

        # 如果本 epoch 损失比历史最优还好，就保存模型
        if avg_loss < best_loss:
            best_loss = avg_loss                     # 更新最优损失
            torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')  # 保存模型参数
            print('模型已保存')
        else:
            print('未保存模型')                       # 否则不保存（防止保存更差的模型）

if __name__ == '__main__':
    train()                           # 直接运行脚本时执行训练
