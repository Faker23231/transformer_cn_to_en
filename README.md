# Transformer 中英翻译

基于 PyTorch 内置 `nn.Transformer` 实现的中文 → 英文神经机器翻译（NMT），在 `cmn.txt` 中英平行语料上训练，并提供命令行交互式翻译。

## 目录结构

```
transformer_zzk/
├── transformer/                  # 源码
│   ├── config.py                 # 路径与超参数配置
│   ├── tokenizer.py              # 中/英文分词器与词表构建
│   ├── process.py                # 数据预处理（清洗、划分、编码）
│   ├── dataset.py                # Dataset / DataLoader
│   ├── model.py                  # 位置编码 + Transformer 翻译模型
│   ├── train.py                  # 训练流程（含 warmup、TensorBoard）
│   ├── evaluate.py               # 测试集 BLEU 评估
│   ├── predict.py                # 自回归推理与交互式翻译
│   ├── main.py                   # 一键运行入口
│   ├── Transformer_详细顺序图.md
│   ├── Transformer_顺序图.svg
│   └── Transformer_顺序图详解.html
├── data/
│   ├── raw/cmn.txt               # 原始平行语料（已入库）
│   └── processed/               # 预处理产物（gitignore）
├── models/
│   ├── model.pt                  # 训练得到的权重（gitignore，61MB）
│   └── bleu.txt                  # 最近一次 BLEU 分数
├── logs/                         # TensorBoard 日志（gitignore）
└── 深度学习_完整版.html
```

## 环境

- Python 3.12
- 主要依赖（本机实测版本）：

| 包 | 版本 |
| --- | --- |
| torch | 2.13.0+cu130 |
| nltk | 3.9.1 |
| pandas | 2.2.2 |
| scikit-learn | 1.5.1 |
| tqdm | 4.66.5 |
| tensorboard | 随 torch 附带 |

安装示例：

```bash
pip install torch nltk pandas scikit-learn tqdm tensorboard
```

首次使用需下载 NLTK 分词数据：

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
```

## 使用

所有命令均在**项目根目录**（`transformer_zzk/`）下执行。

```bash
# 1. 数据预处理：生成词表与 indexed_train/test.jsonl
python transformer/process.py

# 2. 训练：按 epoch 平均损失保存最优模型到 models/model.pt
python transformer/train.py

# 3. 评估：在测试集上计算 BLEU，结果写入 models/bleu.txt
python transformer/evaluate.py

# 4. 交互式翻译：输入中文，输出英文，输入 q / quit 退出
python transformer/predict.py
```

一键运行（读取 `models/bleu.txt`，低于 0.3 则先训练 + 评估，随后进入翻译系统）：

```bash
python transformer/main.py
```

查看训练曲线：

```bash
tensorboard --logdir logs
```

> 注意：`models/bleu.txt` 必须存在，否则 `main.py` 会报错。若没有该文件，先执行 `evaluate.py`，或手动创建并写入 `0`。

## 模型与训练配置

均定义在 `transformer/config.py`：

| 参数 | 值 | 说明 |
| --- | --- | --- |
| DIM_MODEL | 256 | 词向量 / 模型维度 |
| NUM_HEADS | 8 | 多头注意力头数 |
| NUM_ENCODER_LAYERS | 4 | 编码器层数 |
| NUM_DECODER_LAYERS | 4 | 解码器层数 |
| BATCH_SIZE | 128 | 批大小 |
| SEQ_LEN | 20 | 序列最大长度（语料平均长度约 9.5） |
| LEARNING_RATE | 1e-3 | Adam 基础学习率 |
| EPOCHS | 30 | 训练轮数 |
| WARMUP_STEPS | 4000 | 学习率线性 warmup 步数 |

实现要点：

- 位置编码：正弦/余弦编码，注册为 buffer，不参与训练
- 分词：中文按字切分，英文用 NLTK `word_tokenize`，还原时用 `TreebankWordDetokenizer`
- 特殊 token：`<pad>`=0、`<unk>`=1、`<sos>`=2、`<eos>`=3，索引固定
- 训练：teacher forcing（`tgt[:, :-1]` 输入 / `tgt[:, 1:]` 目标），交叉熵忽略 `<pad>`，warmup 后学习率恒定，仅当 epoch 平均损失创新低时保存模型
- 推理：贪心自回归解码，`generate_square_subsequent_mask` 因果掩码，全部样本生成 `<eos>` 后提前停止

## 效果

最近一次测试集 BLEU（`models/bleu.txt`）：`0.3038`

## 补充说明

- `data/processed/`、`logs/`、`models/model.pt` 已加入 `.gitignore`，克隆仓库后需重新执行 `process.py` 与 `train.py`
- 有 CUDA 时自动使用 GPU，否则回退 CPU
- `transformer/Transformer_顺序图.svg` 与 `Transformer_顺序图详解.html` 为数据流与调用顺序的可视化说明
- 内含详细图标教程:深度学习_完整版.html
