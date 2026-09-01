"""
@Author: zzk
@Date: 2026/9/1


"""
import sys  # 读取命令行参数
import torch  # PyTorch 深度学习框架

from train import train  # 训练流程
from evaluate import run_evaluate  # 评估流程
from predict import run_predict  # 交互式翻译
from transformer import config


def main():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    with open(config.MODELS_DIR / 'bleu.txt', 'r', encoding='utf-8') as f:
        bleu = float(f.read().strip())
        if bleu > 0.3:
            print(f"model's bleu is {bleu}, bigger than 0.3, no need to train")
        else:
            print("model's bleu is smaller than 0.3, need to train")
            print('========== 开始训练 ==========')
            train()  # 训练并保存最优模型
            print('========== 开始评估 ==========')
            run_evaluate()  # 在测试集上评估 BLEU 分数


    print('========== 进入翻译系统 ==========')
    run_predict()  # 交互式翻译




if __name__ == '__main__':
    main()  # 程序入口
