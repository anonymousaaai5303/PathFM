import torch.nn.functional as F
import numpy as np
import torch
from torch.utils.data.dataloader import default_collate
from einops import repeat
import math

def pooling(outputs):
        return F.normalize(torch.sum(outputs,dim=1), p=2, dim=1)

#获取一段话的嵌入向量
def get_sentence_embedding(sentence, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt").to("cuda")
    print(inputs["attention_mask"])
    embedding = model(input_ids=inputs["input_ids"],
                             attention_mask=inputs["attention_mask"],
                             output_hidden_states=True,
                             return_dict=True)["hidden_states"][-1][:,1:]
    return torch.mean(embedding, dim=1)

def get_batch_mask(B,L,valid_len):
    mask = repeat(torch.arange(end=L,device=valid_len.device),'L -> B L',B=B) < repeat(valid_len,'B -> B L',L=L)
    return mask
    
def estimate_memory_usage(model, args):
    # 参数相关
    total_params = sum(p.numel() for p in model.parameters())
    param_mem = total_params * 4 / (1024**2)  # MB
    grad_mem = total_params * 4 / (1024**2)
    optim_mem = total_params * 8 / (1024**2)  # Adam
    
    # 输入输出
    batch_size = args.batch_size
    seq_len = args.max_len if hasattr(args, 'max_len') else 512  # 默认假设
    hidden_size = args.out_dim
    
    input_mem = batch_size * seq_len * 4 / (1024**2)
    embedding_mem = batch_size * seq_len * hidden_size * 4 / (1024**2)
    attn_mem = batch_size * seq_len * seq_len * 4 / (1024**2)
    
    # 总显存估算（峰值，前向+反向）
    total_mem = (param_mem + grad_mem + optim_mem + 
                 2 * embedding_mem +  # 输入输出
                 3 * attn_mem)  # 中间激活
    
    print(f"""
    显存估算结果（MB）:
    - 模型参数: {param_mem:.2f} MB
    - 梯度存储: {grad_mem:.2f} MB
    - 优化器状态: {optim_mem:.2f} MB
    - 输入数据: {input_mem:.2f} MB
    - 嵌入输出: {embedding_mem:.2f} MB
    - Attention矩阵: {attn_mem:.2f} MB
    --------------------------
    预估峰值显存: {total_mem:.2f} MB
    """)


#t1:type_seq,   t2:link_seq
def inter_tensors(type_seq, link_seq, dim=1):
    assert type_seq.size(dim) == link_seq.size(dim), "Tensors must have the same size along the interleave dimension."

    t1 = type_seq.unsqueeze(dim + 1)
    t2 = link_seq.unsqueeze(dim + 1)

    interleaved = torch.cat((t1, t2), dim=dim + 1)

    shape = list(interleaved.shape)
    shape[dim] *= 2  
    shape.pop(dim + 1) 

    return interleaved.reshape(shape)

#偶数位掩码(不会连续)
def Even_Mask(p = 0.1):
     return 

def pretrain_collate_fn1(batch):
    lengths = torch.stack([i[2] for i in batch])  # 堆叠成长度张量
    max_len_batch = torch.max(lengths).item()
    # max_len_batch = 10
    # max_len_batch = max(i[2] for i in batch)

    #根据DataSet做出修改
    #path, label, path_len
    batch = [(i[0][:max_len_batch], i[1][:max_len_batch]) for i in batch]
    
    return default_collate(batch)

"""
input:
    batch = path1, num1, time, speed, pathpep, label, path21, num21, path22, num22, sim
output:
    path1, time, speed, pathpep, label, path21, path22, sim
"""
def pretrain_collate_fn2(batch):
    lengths1 = torch.stack([i[1] for i in batch]) 
    lengths21 = torch.stack([i[7] for i in batch]) 
    lengths22 = torch.stack([i[9] for i in batch])

    max_len_batch1 = torch.max(lengths1).item()
    max_len_batch21 = torch.max(lengths21).item()
    max_len_batch22 = torch.max(lengths22).item()
    
    batch = [(i[0][:max_len_batch1], i[2], i[3], i[4][:max_len_batch1], i[5], i[6][:max_len_batch21], i[8][:max_len_batch22], i[10]) for i in batch]
    return default_collate(batch)
def ttl_collate_fn(batch):
     #这个2修改成path_len所在的索引
    max_len_batch = max(i[2] for i in batch)

    #根据DataSet做出修改
    #type_path, link_path, type_path_len, mask_input, path_time
    batch = [(i[0][:max_len_batch], i[1][:max_len_batch], i[2], i[3][:max_len_batch], i[4]) for i in batch]
    
    return default_collate(batch)
def pr_collate_fn(batch):

    max_len_batch = max([i[2] for i in batch])
    batch = [(i[0][:max_len_batch],i[1],i[2]) for i in batch]
    # print(max_len_batch)
    # print(batch)
    return default_collate(batch)
def pathllm_collate_fn(batch):
     #这个2修改成path_len所在的索引
    max_len_batch = max(i[1] for i in batch)

    #根据DataSet做出修改
    #type_path, link_path, type_path_len, mask_input, path_time
    batch = [(i[0][:max_len_batch], i[1], i[2]) for i in batch]
    
    return default_collate(batch)

# def get_mask_path(batch_size, mask_input, type_path_len):
#     batch_indices = torch.arange(batch_size).unsqueeze(1).repeat(1, 1)
#     type_mask = mask_input.clone()
#     link_mask = mask_input.clone()
#     link_mask[batch_indices, type_path_len.unsqueeze(dim=-1) - 1] = 0
#     path_mask = inter_tensors(type_mask, link_mask)
#     return path_mask

def generate_mask_tensor(input_tensor):
    mask_tensor = (input_tensor != 128467).int()
    return mask_tensor
def get_batch_mask(B,L,valid_len):
    mask = repeat(torch.arange(end=L,device=valid_len.device),'L -> B L',B=B) < repeat(valid_len,'B -> B L',L=L)
    return mask

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
    
    #socre > bestscore update
    def __call__(self, val_loss, model, path, args):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, args)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, args)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path, args):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + f'/{args.model}_checkpoint.pth')
        self.val_loss_min = val_loss

def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    if args.lradj == 'type7':
        lr_adjust = {epoch: args.learning_rate * (0.7 ** ((epoch - 1) // 1))}
    if args.lradj == 'type6':
        lr_adjust = {epoch: args.learning_rate * (0.6 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

#lightpath
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor
def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

