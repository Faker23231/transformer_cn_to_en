"""
@Author: zzk
@Date: 2026/8/28
"""

from abc import abstractmethod  # 抽象方法装饰器
from nltk import word_tokenize, TreebankWordDetokenizer  # NLTK 英文分词与还原
from tqdm import tqdm  # 进度条显示库

class BaseTokenizer:
    """
    分词器基类。
    """
    unk_token = '<unk>'  # 未登录词（词表里没有的词）
    pad_token = '<pad>'  # 填充符（补齐序列长度）
    sos_token = '<sos>'  # 句子起始符
    eos_token = '<eos>'  # 句子结束符

    @staticmethod
    @abstractmethod
    def tokenize(sentence):
        pass  # 静态抽象方法：把句子切成 token 列表，子类必须实现

    @abstractmethod
    def decode(self, indexes):
        pass  # 抽象方法：把索引列表还原成文本，子类必须实现

    @classmethod
    def build_vocab(cls, sentences, vocab_file):
        """
        构建词表并保存。

        :param sentences: 句子列表。
        :param vocab_file: 保存文件路径。
        """
        unique_words = set()  # 用集合存不重复的单词
        # 遍历每个句子，分词后把词加入集合（自动去重）
        for sentence in tqdm(sentences, desc='分词'):
            for word in cls.tokenize(sentence):
                unique_words.add(word)

        # 前 4 个固定特殊 token + 所有不重复的普通词（保证特殊 token 索引固定为 0-3）
        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + list(unique_words)
        # 每个词一行写入文件
        with open(vocab_file, 'w', encoding='utf-8') as f:
            for word in vocab_list:
                f.write(word + '\n')

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list  # 保存词表列表
        self.vocab_size = len(vocab_list)  # 词表大小
        self.word2index = {word: i for i, word in enumerate(vocab_list)}  # 词→索引 字典
        self.index2word = {i: word for i, word in enumerate(vocab_list)}  # 索引→词 字典
        # 预先缓存 4 个特殊 token 的索引，方便快速访问
        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]
        self.sos_token_index = self.word2index[self.sos_token]
        self.eos_token_index = self.word2index[self.eos_token]

    @classmethod
    def from_vocab(cls, vocab_file):
        # 读取词表文件，每行去掉首尾空白，得到词表列表
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)  # 用词表构造分词器实例并返回

    def encode(self, sentence, seq_len, add_sos_eos=False):
        tokens = self.tokenize(sentence)  # 分词
        indexes = [self.word2index.get(token, self.unk_token_index) for token in tokens]  # 每个 token 查词表转成数字，查不到用 <unk>
        if add_sos_eos:
            indexes = indexes[:seq_len - 2]  # 截断，留出首尾两个位置
            indexes = [self.sos_token_index] + indexes + [self.eos_token_index]  # 首尾加 <sos> 和 <eos>
        else:
            indexes = indexes[:seq_len]  # 不加标记，直接截断到 seq_len
        if len(indexes) < seq_len:
            indexes += [self.pad_token_index] * (seq_len - len(indexes))  # 长度不足时用 <pad> 填充
        return indexes  # 返回定长的数字索引列表

class ChineseTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(sentence):
        return list(sentence)  # 中文按单个字符切分

    def decode(self, indexes):
        return ''.join([self.index2word[i] for i in indexes])  # 中文用空字符串直接拼接

class EnglishTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(sentence):
        return word_tokenize(sentence)  # 英文用 NLTK 按单词切分

    def decode(self, indexes):
        tokens = [self.index2word[i] for i in indexes]  # 索引还原成 token
        return TreebankWordDetokenizer().detokenize(tokens)  # 还原成完整英文句子（处理空格和标点）
