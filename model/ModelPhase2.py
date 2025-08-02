import torch
import torch.nn.functional as F
from torch import nn
from model.layer import Adapter, AttentionModule
from transformers import (AutoTokenizer, AutoModelForCausalLM)
from utils.tools import inter_tensors,pooling, estimate_memory_usage
from peft3 import get_peft_model,LoraConfig, TaskType, PeftModel
import os



class PathFMModel(torch.nn.Module):
    def __init__(self,args):
        super(PathFMModel,self).__init__()
        self.args = args
        self.batch_size = args.batch_size
        self.phase = args.phase
        self.crossingNum = args.crossingNum
        self.roadNum = args.roadNum
        self.adapter_dim = args.adapter_dim
        self.llm_dir = args.llm_dir
        self.out_dim = args.out_dim
        self.vocab_size = args.vocab_size
        self.old_vocab_size = args.old_vocab_size
        self.padTokenId = args.padTokenId
        
        self.llm = AutoModelForCausalLM.from_pretrained(self.llm_dir).cuda()
        # print(f'llm divice: {self.llm.device}')
        self.device = self.llm.device
        self.lora_adapters = []  # 存储已添加的适配器名称

        #multi-task adapter
        self.adapter_tte = Adapter(self.out_dim, self.out_dim, self.adapter_dim)  #path time estimation #回归
        self.predictor_tte = nn.Linear(self.out_dim * 2, 1)

        self.adapter_tse = Adapter(self.out_dim, self.out_dim, self.adapter_dim)  #path speed estimation #回归
        self.predictor_tse = nn.Linear(self.out_dim * 2, 1)

        self.adapter_pep = Adapter(self.out_dim, self.out_dim, self.adapter_dim)  # path endpoint prediction
        # self.predictor_pep = nn.Linear(self.out_dim * 2, self.vocab_size)
        # 修改为（多输出）
        self.predictor_pep = nn.Linear(self.out_dim * 2, 3 * self.vocab_size)
        
        self.adapter_psc = Adapter(self.out_dim * 2, self.out_dim, self.adapter_dim)  #path similarity classification # 二分类概率

        # self.predictor_psc = nn.Sequential(
        #     nn.Linear(self.out_dim * 2, 1),
        #     nn.Sigmoid()
        # )
        self.predictor_psc = nn.Linear(self.out_dim * 2, 1)

        # self.adapter_pr = Adapter(self.out_dim, self.out_dim, self.adapter_dim)   #path ranking   #回归
        # self.predictor_pr = nn.Linear(self.out_dim * 2, 1)

        # self.shared_attention = AttentionModule(self.out_dim)

        self.query = nn.Parameter(
            torch.randn(1, self.out_dim),  # [1, D]
            requires_grad=True
        )
        self.shared_attention = nn.MultiheadAttention(
            embed_dim=self.out_dim,
            num_heads=self.args.num_heads,
            batch_first=False
        )
        
        # self.mlm_head = nn.Linear(self.out_dim, self.vocab_size)

        # 从 LLM 中取出 embedding 权重
        self.llm_emb = self.llm.get_input_embeddings().weight  # shape: [V, D]

        # #重新embedding layer, crossing tokens可训练, road tokens冻结
        # self.crossingEmbedding = nn.Embedding(self.vocab_size, self.out_dim)
        
        # with torch.no_grad():
        #     self.crossingEmbedding.weight.copy_(self.llm_emb)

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
                           'dynamic_merge': self.args.dynamic_merge}
        )
        self.lora_adapters.append(adapter_name)
        # 首次添加时需要转换模型为PeftModel
        if not isinstance(self.llm, PeftModel):
            self.llm = get_peft_model(self.llm, lora_config, adapter_name=adapter_name)
        else:
            self.llm.add_adapter(adapter_name, lora_config)

        # 冻结所有参数，只保留当前适配器可训练
        for name, param in self.llm.named_parameters():
            if "lora" in name and adapter_name in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.llm.set_adapter(adapter_name)
    def set_adapter(self, city_id):
        adapter_name = f"city_{city_id}"
        self.llm.set_adapter(adapter_name)

    """
    path_one: 代表时间，速度和终点预测任务的输入 一条路径
    path_two: 代表相似分类预测任务的输入    两条路径
    """
    def multiTaskForward(self, path1, pathpep, path21, path22):
        # print(path1.device)
        x_rg = torch.mean(self.embedToken(path1), dim = 1) # size = B, D
        
        x_pep = torch.mean(self.embedToken(pathpep), dim = 1) 

        x_psc1 = torch.mean(self.embedToken(path21), dim = 1) 
        x_psc2 = torch.mean(self.embedToken(path22), dim = 1) 
        x_psc = torch.cat([x_psc1, x_psc2], dim=-1)

        # ============== Regression Tasks ==============
        tte_specific = self.adapter_tte(x_rg)   # TTE 
        tse_specific = self.adapter_tse(x_rg)   # TSE 
        pep_specific = self.adapter_pep(x_pep)  # PEP
        psc_specific = self.adapter_psc(x_psc)  # PSC

       
            
        # Combine features for attention [4, batch_size, out_dim]
        combined_specific = torch.stack([tte_specific, tse_specific, pep_specific, psc_specific], dim=0)    # size: M * B * D
        
        # Apply shared attention
        queries = self.query.unsqueeze(0).expand(len(path1), -1, -1)  # [B, 1, D]
        queries = queries.permute(1, 0, 2)  # [1, B, D]
        
        shared_feature, _ = self.shared_attention(
            query=queries,          # [1, B, D]
            key=combined_specific,  # [M, B, D]
            value=combined_specific # [M, B, D]
        )  # 输出形状: [1, B, D]
         
        shared_feature = shared_feature.squeeze(0)  # [B, D]

        # shared_feature = self.shared_norm(shared_feature)
        
        
        tte_combined = torch.cat([tte_specific, shared_feature], dim=-1)  # [batch_size, 2*out_dim]
        tse_combined = torch.cat([tse_specific, shared_feature], dim=-1)
        pep_combined = torch.cat([pep_specific, shared_feature], dim=-1)
        psc_combined = torch.cat([psc_specific, shared_feature], dim=-1)

        tte_output = self.predictor_tte(tte_combined).squeeze(-1)
        tse_output = self.predictor_tse(tse_combined).squeeze(-1)
        pep_output = self.predictor_pep(pep_combined).view(-1, 3, self.vocab_size)
        psc_output = self.predictor_psc(psc_combined)

        # # ============== Classification Task ==============
        # x_cls1 = self.embedPath(path_cls1)
        # x_cls2 = self.embedPath(path_cls2)

        # x_cls = torch.stack([x_cls1, x_cls2], dim=1)

        # cls_specific = self.adapter_psc(x_cls)
       
        # # combined_cls = torch.stack([cls1_specific, cls2_specific], dim=1)  # [batch_size, 2, n, out_dim]

        # shared_cls = self.shared_attention(cls_specific, x_cls, x_cls)  # [batch_size, 2, n, out_dim]
       
        
        # cls_combined = torch.cat([cls_specific, shared_cls], dim=-1)

        # sim_feature = torch.abs(cls_combined[:, 0, :] - cls_combined[:, 1 , :])      
    
        # psc_output = self.predictor_psc(sim_feature).squeeze(-1)

        return tte_output, tse_output, pep_output, psc_output


    def embedToken(self, path, path_mask = None):
        if(path_mask == None):
            path_mask = self.getPathMask(path)
        
        #重新获取embedding
        if self.phase == 1:
            B, L = path.size()
            # 构造一个 mask 来表示偶数位 or 奇数位
            pos = torch.arange(L, device=self.device).unsqueeze(0).expand(B, L)  # [B, L]
            
            mask_finetune = path_mask & (pos % 2 == 1)
            mask_finetune = mask_finetune.bool()   
            
            mask_frozen = ~mask_finetune
            

            # 取出需要嵌入的 id
            # 原始 path: [B, L]
            id_frozen = torch.zeros_like(path) + self.padTokenId # shape = (B, L)
            id_finetune = torch.zeros_like(path) + self.padTokenId
            
            # 用 mask 选出来的地方赋值，其余地方仍为 0 或其他默认值（如 -1）
            id_frozen[mask_frozen] = path[mask_frozen]
            id_finetune[mask_finetune] = path[mask_finetune]
            
            emb_frozen = self.llm_emb[id_frozen]
            emb_finetune = self.crossingEmbedding(id_finetune)
           

            embed_input = emb_finetune + emb_frozen
        else:
            embed_input = self.llm_emb[path]
            # embed_input = self.llm.base_model.model.model.embed_tokens(path)

        # path_embedding = self.llm(input_ids=path,
        #                      attention_mask=path_mask,
        #                      output_hidden_states=True,
        #                      return_dict=True)["hidden_states"][-1]
        # mask_3d = torch.unsqueeze(path_mask, 2).repeat(1, 1, self.out_dim)
        # path_mask = self.getPathMask(path).to(self.device)
        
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
    
   
    def predictMaskTokens(self, mask_path, path_mask=None):

        embeddings = self.embedToken(mask_path, path_mask)
        # logits = self.mlm_head(embeddings)
        logits = self.mlm_head(embeddings.to(self.mlm_head.weight.dtype))

        return logits


# import torch
# import torch.nn.functional as F
# from torch import nn
# from model.layer import Adapter, AttentionModule
# from transformers import (AutoTokenizer, AutoModelForCausalLM)
# from utils.tools import inter_tensors,pooling, estimate_memory_usage
# from peft3 import get_peft_model,LoraConfig, TaskType, PeftModel
# import os



# class PathFMModel(torch.nn.Module):
#     def __init__(self,args):
#         super(PathFMModel,self).__init__()
#         self.args = args
#         self.batch_size = args.batch_size
#         self.phase = args.phase
#         self.crossingNum = args.crossingNum
#         self.roadNum = args.roadNum
#         self.adapter_dim = args.adapter_dim
#         self.llm_dir = args.llm_dir
#         self.out_dim = args.out_dim
#         self.vocab_size = args.vocab_size
#         self.old_vocab_size = args.old_vocab_size
#         self.padTokenId = args.padTokenId
        
#         self.llm = AutoModelForCausalLM.from_pretrained(self.llm_dir).cuda()
#         # print(f'llm divice: {self.llm.device}')
#         self.device = self.llm.device
#         self.lora_adapters = []  # 存储已添加的适配器名称

#         #multi-task adapter
#         self.predictor_tte = nn.Linear(self.out_dim , 1)

        
#         self.predictor_tse = nn.Linear(self.out_dim , 1)

    
        
#         self.predictor_pep = nn.Linear(self.out_dim , 3 * self.vocab_size)
        
        
#         self.predictor_psc = nn.Linear(self.out_dim * 2, 1)

#         # self.adapter_pr = Adapter(self.out_dim, self.out_dim, self.adapter_dim)   #path ranking   #回归
#         # self.predictor_pr = nn.Linear(self.out_dim * 2, 1)

#         # self.shared_attention = AttentionModule(self.out_dim)
        
#         # self.mlm_head = nn.Linear(self.out_dim, self.vocab_size)

#         # 从 LLM 中取出 embedding 权重
#         self.llm_emb = self.llm.get_input_embeddings().weight  # shape: [V, D]

#         # #重新embedding layer, crossing tokens可训练, road tokens冻结
#         # self.crossingEmbedding = nn.Embedding(self.vocab_size, self.out_dim)
        
#         # with torch.no_grad():
#         #     self.crossingEmbedding.weight.copy_(self.llm_emb)

#     def add_city_adapter(self, city_id):
#         adapter_name = f"city_{city_id}"
#         if adapter_name in self.lora_adapters:
#             print(f"Adapter {adapter_name} already exists.")
#             return

#         #稀疏lora model.layers.27.self_attn.v_proj
#         target_layers = [f"model.layers.{i}.self_attn.q_proj" for i in [1, 3, 5, 7, 9, 11, 13, 15]] + \
#                         [f"model.layers.{i}.self_attn.v_proj" for i in [1, 3, 5, 7, 9, 11, 13, 15]]      
#         # LoRA配置
#         lora_config = LoraConfig(
#             r=8,
#             lora_alpha=16,
#             lora_dropout=0.1,
#             # target_modules=["self_attn.q_proj", "self_attn.v_proj"],
#             target_modules=target_layers,
#             bias="none",
#             inference_mode=False,
#             extend_params={'key_temperature': 10,
#                            'trans_input_dim': 128,
#                            'smoothing_factor': 0.1,
#                            'dynamic_merge': self.args.dynamic_merge}
#         )
#         self.lora_adapters.append(adapter_name)
#         # 首次添加时需要转换模型为PeftModel
#         if not isinstance(self.llm, PeftModel):
#             self.llm = get_peft_model(self.llm, lora_config, adapter_name=adapter_name)
#         else:
#             self.llm.add_adapter(adapter_name, lora_config)

#         # 冻结所有参数，只保留当前适配器可训练
#         for name, param in self.llm.named_parameters():
#             if "lora" in name and adapter_name in name:
#                 param.requires_grad = True
#             else:
#                 param.requires_grad = False

#         self.llm.set_adapter(adapter_name)
#     def set_adapter(self, city_id):
#         adapter_name = f"city_{city_id}"
#         self.llm.set_adapter(adapter_name)

#     """
#     path_one: 代表时间，速度和终点预测任务的输入 一条路径
#     path_two: 代表相似分类预测任务的输入    两条路径
#     """
#     def multiTaskForward(self, path1, pathpep, path21, path22):
#         # print(path1.device)
#         x_rg = torch.mean(self.embedToken(path1), dim = 1) # size = B, D
        
#         x_pep = torch.mean(self.embedToken(pathpep), dim = 1) 

#         x_psc1 = torch.mean(self.embedToken(path21), dim = 1) 
#         x_psc2 = torch.mean(self.embedToken(path22), dim = 1) 
#         x_psc = torch.cat([x_psc1, x_psc2], dim=-1)



#         tte_output = self.predictor_tte(x_rg).squeeze(-1)
#         tse_output = self.predictor_tse(x_rg).squeeze(-1)
#         pep_output = self.predictor_pep(x_pep).view(-1, 3, self.vocab_size)
#         psc_output = self.predictor_psc(x_psc)

#         return tte_output, tse_output, pep_output, psc_output


#     def embedToken(self, path, path_mask = None):
#         if(path_mask == None):
#             path_mask = self.getPathMask(path)
        
#         #重新获取embedding
#         if self.phase == 1:
#             B, L = path.size()
#             # 构造一个 mask 来表示偶数位 or 奇数位
#             pos = torch.arange(L, device=self.device).unsqueeze(0).expand(B, L)  # [B, L]
            
#             mask_finetune = path_mask & (pos % 2 == 1)
#             mask_finetune = mask_finetune.bool()   
            
#             mask_frozen = ~mask_finetune
            

#             # 取出需要嵌入的 id
#             # 原始 path: [B, L]
#             id_frozen = torch.zeros_like(path) + self.padTokenId # shape = (B, L)
#             id_finetune = torch.zeros_like(path) + self.padTokenId
            
#             # 用 mask 选出来的地方赋值，其余地方仍为 0 或其他默认值（如 -1）
#             id_frozen[mask_frozen] = path[mask_frozen]
#             id_finetune[mask_finetune] = path[mask_finetune]
            
#             emb_frozen = self.llm_emb[id_frozen]
#             emb_finetune = self.crossingEmbedding(id_finetune)
           

#             embed_input = emb_finetune + emb_frozen
#         else:
#             embed_input = self.llm_emb[path]
#             # embed_input = self.llm.base_model.model.model.embed_tokens(path)

#         # path_embedding = self.llm(input_ids=path,
#         #                      attention_mask=path_mask,
#         #                      output_hidden_states=True,
#         #                      return_dict=True)["hidden_states"][-1]
#         # mask_3d = torch.unsqueeze(path_mask, 2).repeat(1, 1, self.out_dim)
#         # path_mask = self.getPathMask(path).to(self.device)
        
#         path_embedding = self.llm(inputs_embeds=embed_input,
#                             attention_mask=path_mask,
#                             output_hidden_states=True,
#                             return_dict=True)["hidden_states"][-1]
#         return path_embedding
#     def embedPath(self, path, path_mask = None):
#         if(path_mask == None):
#             path_mask = self.getPathMask(path)
#         path_embedding = self.llm(input_ids=path,
#                              attention_mask=path_mask,
#                              output_hidden_states=True,
#                              return_dict=True)["hidden_states"][-1]
#         return torch.mean(path_embedding, dim = 1)

#     def getPathMask(self, path):
#         mask = (path != self.args.padTokenId).int()
#         return mask
    
   
#     def predictMaskTokens(self, mask_path, path_mask=None):

#         embeddings = self.embedToken(mask_path, path_mask)
#         # logits = self.mlm_head(embeddings)
#         logits = self.mlm_head(embeddings.to(self.mlm_head.weight.dtype))

#         return logits
