"""
@Author: zzk
@Date: 2026/8/28
"""
import pandas as pd  # 数据分析库
import torch  # PyTorch 深度学习框架
from torch.utils.data import Dataset, DataLoader  # PyTorch 数据集与数据加载器
import config  # 项目配置

class TranslationDataset(Dataset):
    """
    翻译数据集，加载已编码的中英文索引。
    """

    def __init__(self, data_path):
        """
        初始化数据集。

        :param data_path: 数据文件路径（JSONL 格式）。
        """
        # 读取 JSONL 数据，转成字典列表（每条记录是一个 {"en": [...], "zh": [...]}）
        self.data = pd.read_json(data_path, lines=True).to_dict(orient='records')

    def __len__(self):
        """
        数据集样本数。
        """
        return len(self.data)  # 返回样本总数

    def __getitem__(self, index):
        """
        获取指定样本。

        :param index: 样本索引。
        :return: (input_tensor, target_tensor)
        """
        # 中文作为输入（模型源语言 src），转成 long 类型张量
        input_tensor = torch.tensor(self.data[index]['zh'], dtype=torch.long)
        # 英文作为目标（模型目标语言 tgt），转成 long 类型张量
        target_tensor = torch.tensor(self.data[index]['en'], dtype=torch.long)
        return input_tensor, target_tensor  # 返回 (输入, 目标)

def get_dataloader(train=True):
    """
    构建数据加载器。

    :param train: 是否加载训练集。
    :return: DataLoader 实例。
    """
    # 根据 train 参数选择训练集或测试集文件路径
    data_path = config.PROCESSED_DATA_DIR / ('indexed_train.jsonl' if train else 'indexed_test.jsonl')
    dataset = TranslationDataset(data_path)  # 创建数据集
    # 返回 DataLoader：按 BATCH_SIZE 分批，shuffle=True 打乱顺序
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

if __name__ == '__main__':
    # 测试代码：加载训练数据，打印一个 batch 的形状
    train_loader = get_dataloader(train=True)
    for inputs, targets in train_loader:
        print(inputs.shape, targets.shape)  # 打印形状
        break  # 只取第一个 batch 测试
