"""
@Author: zzk
@Date: 2026/8/28
"""
import torch  # PyTorch 深度学习框架
from tokenizer import ChineseTokenizer, EnglishTokenizer  # 中英文分词器
from model import TranslationModel  # 翻译模型
import config  # 项目配置

def predict_batch(input_tensor, model, en_tokenizer, device):
    """
    批量生成翻译结果（自回归生成）。

    :param input_tensor: 中文输入张量 (batch_size, seq_len)。
    :param model: 翻译模型。
    :param en_tokenizer: 英文分词器。
    :param device: 设备。
    :return: 生成的英文索引列表。
    """
    model.eval()  # 切换到评估模式（关闭 dropout 等）
    with torch.no_grad():  # 关闭梯度计算（推理时不需要，节省内存）
        src_pad_mask = (input_tensor == 0)  # 中文 pad 索引是 0，生成源 padding 掩码
        memory = model.encode(src=input_tensor, src_pad_mask=src_pad_mask)  # 编码源语言得到 memory

        batch_size = input_tensor.shape[0]  # batch 大小
        # 解码器初始输入：每个样本开头都放 <sos>
        decoder_input = torch.full(
            size=(batch_size, 1),
            fill_value=en_tokenizer.sos_token_index,
            device=device
        )

        generated = [[] for _ in range(batch_size)]  # 每个样本的生成结果
        finished = [False for _ in range(batch_size)]  # 标记每个样本是否已生成 <eos>

        # ===== 步骤 16：自回归生成（推理阶段）=====
        # 训练时所有位置并行预测；推理时每次只取最后一位的概率，采样/greedy 选词，拼回输入再重复 7→16
        for step in range(1, config.SEQ_LEN):  # 逐位置生成，最多 SEQ_LEN 步
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1]).to(device)  # 因果掩码（步骤 8）
            tgt_pad_mask = (decoder_input == en_tokenizer.pad_token_index)  # 目标 pad 掩码

            decoder_output = model.decode(decoder_input, memory, tgt_mask, tgt_pad_mask, src_pad_mask)  # 解码（步骤 7~14）

            predict_indexes = decoder_output[:, -1, :].argmax(dim=-1)  # 步骤 15 Softmax 后取最后一位输出，选概率最大的索引（贪心）

            for i in range(batch_size):  # 遍历每个样本
                if finished[i]:  # 已结束的样本跳过
                    continue
                if predict_indexes[i].item() == en_tokenizer.eos_token_index:  # 生成了 <eos> 则标记结束
                    finished[i] = True
                    continue
                generated[i].append(predict_indexes[i].item())  # 否则把词索引加入结果

            if all(finished):  # 全部生成结束则提前停止
                break

            decoder_input = torch.cat([decoder_input, predict_indexes.unsqueeze(1)], dim=1)  # 把新生成的词拼回解码器输入（重复 7→16）

        return generated  # 返回每个样本的英文索引列表

def predict(zh_sentence, model, zh_tokenizer, en_tokenizer, device):
    """
    翻译单句中文。

    :param zh_sentence: 中文句子。
    :param model: 翻译模型。
    :param zh_tokenizer: 中文分词器。
    :param en_tokenizer: 英文分词器。
    :param device: 设备。
    :return: 英文翻译句子。
    """
    input_ids = zh_tokenizer.encode(zh_sentence, seq_len=config.SEQ_LEN, add_sos_eos=False)  # 中文编码成索引
    input_tensor = torch.tensor([input_ids], device=device)  # 转成张量（batch=1）
    generated = predict_batch(input_tensor, model, en_tokenizer, device)  # 生成英文索引
    en_indexes = generated[0]  # 取第一个（也是唯一一个）样本
    en_sentence = en_tokenizer.decode(en_indexes)  # 索引还原成英文句子
    return en_sentence  # 返回翻译结果

def run_predict():
    """
    启动交互式翻译。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 选择设备

    # 加载中英文分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 创建模型并加载训练好的权重
    model = TranslationModel(
        zh_vocab_size=zh_tokenizer.vocab_size,
        en_vocab_size=en_tokenizer.vocab_size,
        zh_padding_index=zh_tokenizer.pad_token_index,
        en_padding_index=en_tokenizer.pad_token_index
    ).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))  # 加载模型权重

    print('欢迎使用翻译系统，请输入中文句子：（输入 q 或 quit 退出）')
    while True:  # 交互循环
        user_input = input('中文：')  # 读取用户输入
        if user_input in ['q', 'quit']:  # 退出条件
            print('谢谢使用，再见！')
            break
        if not user_input.strip():  # 空输入提示
            print('请输入内容')
            continue

        result = predict(user_input, model, zh_tokenizer, en_tokenizer, device)  # 翻译
        print(f'英文：{result}')  # 打印结果

if __name__ == '__main__':
    run_predict()  # 直接运行脚本时启动交互翻译
