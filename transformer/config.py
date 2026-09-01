"""
@Author: zzk
@Date: 2026/8/28
"""
from pathlib import Path  # 路径处理模块

# 获取项目根目录（transformer 的上一级目录）
BASE_DIR = Path(__file__).parent.parent

# 定义项目中常用路径
MODELS_DIR = BASE_DIR / 'models'  # 模型保存路径
PROCESSED_DATA_DIR = BASE_DIR / 'data' / 'processed'  # 处理后的数据保存路径
RAW_DATA_DIR = BASE_DIR / 'data' / 'raw'  # 原始数据保存路径
LOGS_DIR = BASE_DIR / 'logs'  # TensorBoard 日志目录

# 模型结构参数
DIM_MODEL = 256  # 词向量维度
NUM_HEADS = 8    # 多头注意力的头数
NUM_ENCODER_LAYERS = 4  # 编码器层数
NUM_DECODER_LAYERS = 4  # 解码器层数

# 训练相关超参数
BATCH_SIZE = 128  # 每个 batch 的样本数
SEQ_LEN = 20  # 序列长度（输入与输出最大长度），根据数据平均长度 9.5 设置，避免过多 pad
LEARNING_RATE = 1e-3  # 基础学习率
EPOCHS = 30  # 总训练轮数
WARMUP_STEPS = 4000  # 学习率 warmup 步数（Transformer 训练标配）
