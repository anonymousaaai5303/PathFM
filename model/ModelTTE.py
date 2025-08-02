import torch
import torch.nn.functional as F
from torch import nn
from utils.tools import generate_mask_tensor

from peft3 import get_peft_model,LoraConfig, TaskType, PeftModel
from transformers import AutoModelForCausalLM
from layers.layers import GatedFusion, PathEncoder, BiGRU, MultiHeadSelfAttention, PositionalEncoding, EncoderLayer, PIMMODEL
from layers.layers import MaskedAutoencoderViT as MAE
import numpy as np
class PathFMTTE(torch.nn.Module):
    def __init__(self,args):
        super(PathFMTTE,self).__init__()
        self.args = args
        self.batch_size = args.batch_size
        
        self.crossingNum = args.crossingNum
        self.roadNum = args.roadNum
        self.adapter_dim = args.adapter_dim
        self.llm_dir = args.llm_dir
        self.out_dim = args.out_dim
        self.vocab_size = args.vocab_size
        self.old_vocab_size = args.old_vocab_size
        self.padTokenId = args.padTokenId
        
        self.llm = AutoModelForCausalLM.from_pretrained(self.llm_dir, device_map=None)
        
        self.device = self.llm.device
        self.lora_adapters = []  # 存储已添加的适配器名称
        self.llm_emb = self.llm.get_input_embeddings().weight  # shape: [V, D]
        
        # self.head_tte = torch.nn.Sequential(
        #                         nn.LeakyReLU(),
        #                         nn.Linear(self.out_dim, 1)
        #                      )

        #initial 3
        self.norm_tte1 = nn.LayerNorm(self.out_dim)
        self.norm_tte2 = nn.LayerNorm(self.out_dim // 2)
        self.relu_tte = nn.LeakyReLU()
        self.linear_tte1 = nn.Linear(self.out_dim, self.out_dim // 2)
        self.linear_tte2 = nn.Linear(self.out_dim // 2, 1)
        self.sp = nn.Softplus()

        # # initial 5
        # self.norm_tte = nn.LayerNorm(self.out_dim)
        # self.relu_tte = nn.LeakyReLU()
        # self.linear_tte = nn.Linear(self.out_dim, 1)
    def add_city_adapter(self, city_id):
        adapter_name = f"city_{city_id}"
        if adapter_name in self.lora_adapters:
            print(f"Adapter {adapter_name} already exists.")
            return

        #稀疏lora model.layers.27.self_attn.v_proj
        target_layers = [f"model.layers.{i}.self_attn.q_proj" for i in [1, 3, 5, 7, 9, 11, 13, 15]] + \
                        [f"model.layers.{i}.self_attn.v_proj" for i in [1, 3, 5, 7, 9, 11, 13, 15]]      
        # LoRA配置
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            # target_modules=["self_attn.q_proj", "self_attn.v_proj"],
            target_modules=target_layers,
            bias="none",
            inference_mode=False,
            extend_params={'key_temperature': 10,
                           'trans_input_dim': 128,
                           'smoothing_factor': 0.1,
                           'dynamic_merge': True}
        )
        self.lora_adapters.append(adapter_name)
        # 首次添加时需要转换模型为PeftModel
        if not isinstance(self.llm, PeftModel):
            self.llm = get_peft_model(self.llm, lora_config, adapter_name=adapter_name)
        else:
            self.llm.add_adapter(adapter_name, lora_config)

        # # 冻结所有参数，只保留当前适配器可训练
        # for name, param in self.llm.named_parameters():
        #     if "lora" in name and adapter_name in name:
        #         param.requires_grad = True
        #     else:
        #         param.requires_grad = False

        self.llm.set_adapter(adapter_name)
    def set_adapter(self, city_id):
        adapter_name = f"city_{city_id}"
        self.llm.set_adapter(adapter_name)


    # #initial 5
    # def tteForward(self, path):
    #     x = torch.mean(self.embedToken(path), dim = 1)

    #     x = self.relu_tte(x)
    #     x = self.norm_tte(x) # B, L, D/2
    #     # pred = self.sp(self.linear_tte2(x2))
    #     pred = self.linear_tte(x)
    #     pred = torch.squeeze(pred)
    #     return pred

    #initial 3
    def tteForward(self, path):
        x = torch.mean(self.embedToken(path), dim = 1)
        x = self.relu_tte(x)
        x = self.norm_tte1(x)
        x2 = self.linear_tte1(x)
        x2 = self.relu_tte(x2)
        x2 = self.norm_tte2(x2)
        x2 = self.linear_tte2(x2)
        pred = self.sp(x2)
        pred = torch.squeeze(pred)
        return pred

    # def tteForward(self, path):
    #     x = torch.mean(self.embedToken(path), dim = 1)
        
    #     pred = self.head_tte(x)
    #     print(pred.shape)
    #     return pred

    def embedToken(self, path, path_mask = None):
        if(path_mask == None):
            path_mask = self.getPathMask(path)
        
        embed_input = self.llm_emb[path]

        path_embedding = self.llm(inputs_embeds=embed_input,
                            attention_mask=path_mask,
                            output_hidden_states=True,
                            return_dict=True)["hidden_states"][-1]
        return path_embedding
    def embedPath(self, path, path_mask = None):
        if(path_mask == None):
            path_mask = self.getPathMask(path)
        path_embedding = self.llm(input_ids=path,
                             attention_mask=path_mask,
                             output_hidden_states=True,
                             return_dict=True)["hidden_states"][-1]
        return torch.mean(path_embedding, dim = 1)

    def getPathMask(self, path):
        mask = (path != self.args.padTokenId).int()
        return mask




