"""
@Author: zzk
@Date: 2026/8/28
"""
# process.py

import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import ChineseTokenizer, EnglishTokenizer
import config

def process():
    """
    数据预处理主函数。
    """
    print('开始处理数据')

    # 读取原始平行语料 cmn.txt（中英对照）
    df = pd.read_csv(
        config.RAW_DATA_DIR / 'cmn.txt',   # 数据文件路径（原始数据目录下的 cmn.txt）
        sep='\t',                          # 文件用制表符 \t 分隔两列
        header=None,                       # 文件没有表头
        usecols=[0, 1],                    # 只读取第 0、1 两列
        names=['en', 'zh']                 # 给这两列命名：第0列叫 en，第1列叫 zh
    )

    # 数据清洗：去掉包含缺失值(NaN)的行
    df = df.dropna()
    # 数据清洗：去掉 en 或 zh 是空白字符串的行（保留两列都有实际内容的行）
    df = df[df['en'].str.strip().ne('') & df['zh'].str.strip().ne('')]

    # 划分训练集和测试集：测试集占 20%，random_state=42 保证结果可复现
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 用训练集的英文构建英文词表，并保存到 en_vocab.txt
    EnglishTokenizer.build_vocab(train_df['en'].tolist(), config.PROCESSED_DATA_DIR / 'en_vocab.txt')
    # 用训练集的中文构建中文词表，并保存到 zh_vocab.txt
    ChineseTokenizer.build_vocab(train_df['zh'].tolist(), config.PROCESSED_DATA_DIR / 'zh_vocab.txt')

    # 从词表文件加载英文分词器实例
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')
    # 从词表文件加载中文分词器实例
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')

    # 把训练集英文列编码成数字索引（每个句子加 <sos> 和 <eos> 首尾标记）
    train_df['en'] = train_df['en'].apply(
        lambda x: en_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=True)
    )
    # 把训练集中文列编码成数字索引（作为输出目标，不加首尾标记）
    train_df['zh'] = train_df['zh'].apply(
        lambda x: zh_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=False)
    )
    # 保存编码后的训练集为 JSONL 格式（每行一条 JSON 记录）
    train_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_train.jsonl', orient='records', lines=True)

    # 对测试集做同样的英文编码（加首尾标记）
    test_df['en'] = test_df['en'].apply(
        lambda x: en_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=True)
    )
    # 对测试集做同样的中文编码（不加首尾标记）
    test_df['zh'] = test_df['zh'].apply(
        lambda x: zh_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=False)
    )
    # 保存编码后的测试集为 JSONL 格式
    test_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_test.jsonl', orient='records', lines=True)

    print('数据处理完成')

if __name__ == '__main__':
    process()
