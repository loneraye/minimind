import json

from torch.utils.data import Dataset

import torch
import os

# 设置tokenizers不并行级加速，避免报错
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 先写dataset类
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)
    
    # 实现dataset内定的方法
    def load_data(self,path):
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f,1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples
    
    # _len_ 返回样本长度
    def _len_(self):
        return len(self.samples)
    
    # __getitem__
    def __getitem__(self, index):
        sample = self.samples[index]

        encoding = self.tokenizer(
            str(sample["text"]),  # 确保是字符串
            max_length=self.max_length, # 统一剪裁到固定长度（比如 512）
            padding="max_length", # 不够长就补 0（pad）
            truncation=True,      # 太长了就切断,操作对象是token序列
            return_tensors="pt"   # 直接返回 PyTorch 张量 [1,max_length]
        )
        # [max_length,] 得到输入的token序列
        input_ids = encoding["input_ids"].squeeze()
        # [1,1,1,0,0]
        loss_mask = input_ids != self.tokenizer.pad_token_id # 些数据是真正有意义的内容，哪些只是为了凑长度而填充的废话
        # 自回归
        x = torch.tensor(input_ids[:-1], dtype=torch.long) # [max_length-1,]  这是训练的时候 推理的时候不裁剪
        y = torch.tensor(input_ids[1:], dtype=torch.long)  # [max_length-1,]

        loss_mask = torch.tensor(loss_mask[:-1], dtype=torch.long) #哪些需要算分

        return x,y,loss_mask
    
    # 如果你的 x 包含了最后一位，那么 y 就要去预测“最后一位的下一位”。
    # 但在你的训练数据里，最后一位后面已经没有数据了。
    # 如果你强行预测，模型就没有“标准答案”来计算 Loss。
    # 如果你把最后一位传给模型，模型在训练时就相当于“偷看”了答案，这会导致训练变得毫无意义。
    # 在推理时，我们是不裁剪的。
    # 第一步：你把整句话（包含你所谓的“最后一位”）喂给模型。
    # 第二步：模型会对整个序列进行计算。
    # 第三步：模型利用最后一个词位置的输出（Hidden State），去预测下一个全新的词。
    # 区别点：
    # 训练时：我们要把已知的序列拆成“问题”和“答案”。
    # 推理时：已知的序列全部都是“问题”，我们要的是“新答案”。
    # 假设原始数据是：["我", "爱", "吃", "西", "瓜"]
    # 训练过程：
    # 输入 x：["我", "爱", "吃", "西"]
    # 目标 y：["爱", "吃", "西", "瓜"]
    # 当模型读到“西”时，它的任务是吐出“瓜”。看，“瓜”的信息被作为学习目标完美利用了。
    # 推理过程：
    # 你给模型输入：["我", "爱", "吃", "西", "瓜"]
    # 模型读到“瓜”后，结合上下文，预测下一个词可能是 ["。"] 或者 ["皮"]。

    # 这里的X其实也用到了teacher-forcing 在训练的时候对每一位的输出都使用正确的输入 而不用自回归生成的输出 再加之因果掩码的作用
    # 可以保证训练的并行性 加速训练 这里的逻辑和推理还是不一样的