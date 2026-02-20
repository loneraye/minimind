import os
import random
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

# 检查是否是主进程
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

# 日志
def Logger(content):
    if is_main_process():
        print(content)

# 动态学习率计算
def get_lr(current_step, total_steps, lr):
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))

# 初始化分布式
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1: 
        # RANK 是系统环境变量。
        # 如果通过 torchrun 或分布式启动器运行，
        # 系统会自动注入这个变量， 如果没有就给RANK赋“1”
        return 0  # 非DDP模式 Distributed Data Parallel多卡并行训练

    dist.init_process_group(backend="nccl")
    # 建立了一个进程组，让所有显卡之间能通过网络互相通信。
    # backend="nccl"：NCCL 是 NVIDIA 专门为 GPU 通信开发的库，
    # 是目前多卡训练中最快、最稳定的通信后端。
    # 它负责处理诸如“把所有卡的梯度加起来求平均”这种繁重的任务
    local_rank = int(os.environ["LOCAL_RANK"])
    # LOCAL_RANK：代表当前进程在当前这台机器上的显卡编号（比如一台机器 8 张卡，编号就是 0~7）
    torch.cuda.set_device(local_rank)
    # 告诉当前的 Python 进程：“你只准盯着第 local_rank 号显卡干活，别去抢别人的卡
    return local_rank

# 设置种子
# 如果不设置种子，模型每次训练的初始权重、数据的洗牌顺序、
# 甚至某些复杂的数学运算结果都会有微小差异。这会导致一个很头疼的问题：
# 你改了一个参数，发现效果变好了，但你无法确定是因为参数改得好，还是因为这次运气好（随机初始化得好）
def setup_seed(seed: int):
    random.seed(seed) #锁定 Python 原生 random 模块（用于简单的随机抽样）
    np.random.seed(seed) #锁定 Numpy 库（用于处理矩阵和各种数学运算）。
    torch.manual_seed(seed) #锁定 PyTorch 的 CPU 随机种子。
    torch.cuda.manual_seed(seed) #锁定当前 GPU 的随机种子。
    torch.cuda.manual_seed_all(seed) #锁定所有 GPU 的随机种子（在多卡并行训练时非常重要）。
    # 最后两行是针对 NVIDIA 的深度学习加速库 (cuDNN) 的
    torch.backends.cudnn.deterministic = True
    # 作用：强制 cuDNN 使用确定的算法。
    # 原理：很多卷积或矩阵运算为了追求极致速度，底层算法是不确定的（结果可能有极微小的舍入误差）。
    # 开启这个开关虽然会牺牲一点点性能，但能保证同样的输入永远得到同样的输出。
    torch.backends.cudnn.benchmark = False
    # 作用：关闭算法自动优化。
    # 原理：默认开启时，cuDNN 会在启动时测试多种算法并选一个最快的。但在某些情况下，这会引入微小的随机性。

# 设置检查点
def lm_checkpoint(
    lm_config,
    weight="full_sft",
    model=None,
    optimizer=None,
    epoch=0,
    step=0,
    wandb=None,
    save_dir="checkpoints",
    **kwargs,
):
    os.makedirs(save_dir, exist_ok=True)

    moe_path = "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
    ckp_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth"
    resume_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth"

    if model is not None:
        from torch.nn.parallel import DistributedDataParallel

        if isinstance(model, DistributedDataParallel):
            state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()

        ckp_tmp = ckp_path + ".tmp"
        torch.save({k: v.half() for k, v in state_dict.items()}, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)

        wandb_id = None
        if wandb:
            if hasattr(wandb, "get_run"):
                run = wandb.get_run()
                wandb_id = getattr(run, "id", None) if run else None
            else:
                wandb_id = getattr(wandb, "id", None)

        resume_data = {
            "model": state_dict,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "wandb_id": wandb_id,
        }

        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, "state_dict"):
                    if isinstance(value, DistributedDataParallel):
                        resume_data[key] = value.module.state_dict()
                    else:
                        resume_data[key] = value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + ".tmp"
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)

    else:  # 加载模式
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location="cpu")
            saved_ws = ckp_data.get("world_size", 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1

            if saved_ws != current_ws:
                ckp_data["step"] = ckp_data["step"] * saved_ws // current_ws
                Logger(
                    f"GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data['step']}"
                )

            return ckp_data
        return None

def init_model(
    lm_config,           # 模型的配置参数（如：隐藏层维度、层数等）
    from_weight="pretrain", # 初始权重的来源名，默认寻找以 pretrain 开头的权重文件
    tokenizer_path=None, # 分词器文件夹路径
    save_dir="out",      # 权重存储所在的文件夹
    device="cuda",       # 运行设备（cuda 或 cpu）
):
    from transformers import AutoTokenizer           # 导入分词器加载工具
    from model.model import MokioMindForCausalLM     # 导入你定义的模型类

    # 逻辑判断：如果你没给分词器路径，它会去寻找当前代码文件的上级目录下的 model 文件夹
    if tokenizer_path is None:
        # __file__ 是当前文件的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 获取父级目录，即项目根目录
        project_root = os.path.dirname(current_dir)
        # 拼接出 model 文件夹的路径
        tokenizer_path = os.path.join(project_root, "model")

    # 加载 Tokenizer：读取 model 文件夹下的 vocab.json 等分词规则文件
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # 实例化模型：根据配置（lm_config）在内存中搭建好神经网络的架构
    # 此时模型里的参数是完全随机的数字，还没开始学习
    model = MokioMindForCausalLM(lm_config)

    if from_weight != "none": # 如果你指定了权重来源（不是从零开始练）
        # 自动判断是否是混合专家模型（MoE），决定路径里要不要加 "_moe" 后缀
        moe_suffix = (
            "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
        )
        # 拼接出完整的权重文件路径（例如：out/pretrain_512_moe.pth）
        weight_path = (
            f"{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
        )

        # 从硬盘读取张量数据。map_location=device 确保直接加载到指定的设备（显存）
        weights = torch.load(weight_path, map_location=device)

        # 核心步骤：将读取的权重值填充进 model 的架构中
        # strict=False 允许“不完全匹配”，比如你修改了部分结构，模型依然能加载匹配的部分
        model.load_state_dict(weights, strict=False)

    # 计算模型中有多少个“可学习”的参数
    # p.numel() 返回一个参数张量里元素的总数
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 打印日志：除以 1e6（一百万）并格式化为 3 位小数，方便查看模型规模（如 15.500 M）
    Logger(f"所加载Model可训练参数：{total_params / 1e6:.3f} 百万")

    # model.to(device)：将模型搬运到显卡上
    # 返回就绪的模型和分词器
    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler        # 基础采样器（负责决定数据读取的顺序，如顺序或随机）
        self.batch_size = batch_size  # 每个批次包含多少个样本
        self.skip_batches = skip_batches # 需要跳过的批次数量（断点续练的关键）

    def __iter__(self):
        batch = []      # 用于临时存放当前攒出来的批次索引
        skipped = 0     # 计数器：记录目前已经跳过了多少个批次

        for idx in self.sampler: # 从基础采样器里一个一个拿样本索引
            batch.append(idx)    # 把索引塞进小车（batch）里

            # 当小车装满了（达到 batch_size）
            if len(batch) == self.batch_size:
                # 检查：我们跳够了吗？
                if skipped < self.skip_batches:
                    skipped += 1 # 还没跳够，计数器加 1
                    batch = []   # 直接把这一车货倒掉（清空），不返回给模型
                    continue     # 继续攒下一车
                
                # 跳够了，把这一车索引交给 DataLoader
                yield batch      
                batch = []       # 交完货，清空车子准备装下一批

        # 如果循环结束了，车里还有剩下的几个样本（不满一个 batch_size）
        # 且我们已经完成了跳过任务
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        # 计算原始数据一共能分成多少个批次（向上取整逻辑）
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        
        # 返回剩下的批次数量（总数 - 跳过的数），不能小于 0
        return max(0, total_batches - self.skip_batches)