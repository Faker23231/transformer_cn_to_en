"""
@Author: zzk
@Date: 2026/8/28
"""
import torch  # PyTorch 深度学习框架
from nltk.translate.bleu_score import corpus_bleu  # NLTK 的 BLEU 指标（衡量翻译质量）
from tqdm import tqdm  # 进度条显示库

import config  # 项目配置
from tokenizer import ChineseTokenizer, EnglishTokenizer  # 中英文分词器
from model import TranslationModel  # 翻译模型
from dataset import get_dataloader  # 数据加载函数
from predict import predict_batch  # 批量生成函数

def evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device):
    # 计算测试集的 BLEU 分数
    all_references = []  # 答案
    all_predictions = []  # 所有模型预测
    # 需要从参考中剔除的特殊 token（pad、eos、sos）
    special_tokens = [zh_tokenizer.pad_token_index, zh_tokenizer.eos_token_index, zh_tokenizer.sos_token_index]
    for src, tgt in tqdm(dataloader, desc="评估"):  # 遍历每个 batch
        src = src.to(device)  # 中文输入移到设备
        tgt = tgt.tolist()  # 英文目标转成 Python 列表

        predict_indexes = predict_batch(src, model, en_tokenizer, device)  # 模型生成翻译结果

        all_predictions.extend(predict_indexes)  # 收集预测结果

        for indexes in tgt:  # 处理参考翻译
            indexes = [index for index in indexes if index not in special_tokens]  # 去掉特殊 token
            all_references.append([indexes])  # 加入参考列表（BLEU 需要嵌套一层）

    bleu = corpus_bleu(all_references, all_predictions)  # 计算整个语料的 BLEU
    return bleu  # 返回 BLEU 分数

def run_evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 选择设备

    # 加载中英文分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 创建模型并加载训练好的权重
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size,
                             en_vocab_size=en_tokenizer.vocab_size,
                             zh_padding_index=zh_tokenizer.pad_token_index,
                             en_padding_index=en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))  # 加载权重

    # 加载测试集
    dataloader = get_dataloader(train=False)

    bleu = evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device)  # 评估 BLEU
    with open(config.MODELS_DIR / 'bleu.txt', 'w', encoding='utf-8') as f:
        f.write(str(bleu))
    print(f'BLEU: {bleu:.2f}')  # 打印 BLEU（保留 2 位小数）

if __name__ == '__main__':
    run_evaluate()  # 直接运行脚本时执行评估
