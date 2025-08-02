import torch
import torch.nn as nn

    
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-torch.log(torch.tensor(10000.0)) / embed_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]
class GradientMaskedEmbedding(nn.Module):
    def __init__(self, original_embedding, trainable_token_ids):
        super().__init__()
        self.original_embedding = original_embedding
        self.trainable_token_ids = set(trainable_token_ids)
    
    def forward(self, input_ids):
        embeddings = self.original_embedding(input_ids)
        # 注册 hook 来屏蔽非目标 token 的梯度
        if self.training:
            embeddings.register_hook(lambda grad: self._mask_gradients(grad, input_ids))
        return embeddings
    
    def _mask_gradients(self, grad, input_ids):
        # 只保留目标 token 的梯度
        mask = torch.isin(input_ids, list(self.trainable_token_ids))
        grad = grad * mask.unsqueeze(-1)
        return grad
class Adapter(nn.Module):
    def __init__(self, input_dim, out_dim, adapter_dim):
        super(Adapter, self).__init__()
        self.up_proj = nn.Linear(input_dim, adapter_dim)
        self.down_proj = nn.Linear(adapter_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.down_proj(self.act(self.up_proj(x)))  

class AttentionModule(nn.Module):
    def __init__(self, model_dim):
        super(AttentionModule, self).__init__()
        self.softmax = nn.Softmax(dim=-1)
        self.scale = model_dim ** 0.5

    def forward(self, q, k, v):
        attn_weights = self.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.scale)  
        attn_output = torch.matmul(attn_weights, v)  
        return attn_output


def add_token(tokenizer, model, token_name, vector):
    """
    为tokenizer添加新token，并将对应向量赋值给模型的嵌入层。

    参数:
      tokenizer: 模型的分词器实例。
      model: 模型实例（如LlamaForCausalLM）。
      token_name: 要添加的token名称，字符串。
      vector: token对应的向量，应该是一个list或torch.Tensor，维度需与嵌入层一致。

    命名规则: 
    路段token: f"{city}_{}"
    连接token: f"{city}_{}"


    # 路段拓扑: f"<{city_name}_road_{road_id}"    eg: <xian_road_19>
    # 路段类型文本: f"<text_{type_name}"   eg: <text_trunk>
    # 路段类型图像: f"<image_{type_name}>"    ge: <image_trunk>

    返回:
      新添加token的id。
    """

    # 如果token已经存在则返回其id
    if token_name in tokenizer.get_vocab():
        token_id = tokenizer.convert_tokens_to_ids(token_name)
        print(f"Token '{token_name}' 已存在，id: {token_id}")
        return token_id

    # 添加token到tokenizer
    tokenizer.add_tokens([token_name])

    # 调整模型的token embedding矩阵大小
    model.resize_token_embeddings(len(tokenizer))

    # 获取新token的id
    token_id = tokenizer.convert_tokens_to_ids(token_name)

    # 确保vector为tensor，并转换到模型对应设备
    if not isinstance(vector, torch.Tensor):
        vector = torch.tensor(vector, dtype=model.get_input_embeddings().weight.dtype)
    vector = vector.to(model.get_input_embeddings().weight.device)

    # 检查向量的维度是否与模型嵌入层匹配
    embedding_dim = model.get_input_embeddings().weight.size(1)
    if vector.numel() != embedding_dim:
        raise ValueError(f"传入向量的大小({vector.numel()})与模型嵌入维度({embedding_dim})不匹配。")

    # 将新token的向量赋值到embedding矩阵中
    with torch.no_grad():
        model.get_input_embeddings().weight[token_id] = vector

    print(f"Token '{token_name}' 已成功添加，id: {token_id}")
    return token_id

