from data_provider.data_factory import DataProvider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, estimate_memory_usage
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn as nn
from torch import optim
from sklearn import preprocessing
# from peft3 import LoraConfig, get_peft_model
import os
import time
import warnings
import numpy as np
warnings.filterwarnings('ignore')

class Exp_PathFMPretrain(Exp_Basic):
    def __init__(self, args):
        super(Exp_PathFMPretrain, self).__init__(args)
        self.vocab_size = args.vocab_size
    def _build_model(self):
        model = self.model_dict[self.args.model](self.args)

        # 如果有预训练模型路径，则加载参数
        if hasattr(self.args, 'pretrained_model_path') and self.args.pretrained_model_path:
            print("------start loading pretrain lora models------")
            
            model.add_city_adapter("xian")

            print(f"Loading pretrained parameters from {self.args.pretrained_model_path}")
            
            model.load_state_dict(torch.load(self.args.pretrained_model_path),strict = True)
        model.add_city_adapter(self.args.cityName)
        estimate_memory_usage(model, self.args)
        print("llm_emb:", model.llm_emb.requires_grad)
        print("crossingEmbedding: ", model.crossingEmbedding.weight.requires_grad)
        # 检查LoRA适配器的可训练参数
        for name, param in model.named_parameters():
            if 'adapter_' in name or 'predictor_' in name or 'shared_attention' in name:
                param.requires_grad = False
            if param.requires_grad:  
                print(f"可训练: {name} | 形状: {param.shape} | 参数量: {param.numel()}")
            else:
                
                print(f"冻结: {name}")  
        # 在训练循环中添加参数监控
        self.prev_params = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.prev_params[name] = param.data.clone().to(model.llm.device)
        
        # trainable_token_ids = []
        # with torch.no_grad():
        #     tokenizer = AutoTokenizer.from_pretrained(self.args.llm_dir)
        #     embedding_layer = model.llm.get_input_embeddings()
        #     # 第一步：冻结所有embedding参数
        #     embedding_layer.weight.requires_grad_(True)
            
        #     for i in range(self.args.crossingNum):
        #         token = f'<{self.args.cityName}_crossing_{i}>'
        #         token_id = tokenizer.convert_tokens_to_ids(token)
        #         trainable_token_ids.append(token_id)
        #     # 第二步：仅解冻指定token IDs的位置
        #     print(embedding_layer.num_embeddings)
        #     for token_id in trainable_token_ids:
        #         if token_id < embedding_layer.num_embeddings:
        #             embedding_layer.weight.data[token_id].requires_grad = True
        #         else:
        #             print(f"Warning: Token ID {token_id} exceeds embedding size")
        
        # print(model)
        def verify_token_gradients(model, tokenizer, test_token_ids):
        
            model.train()  # 确保在训练模式
            embedding = model.llm.get_input_embeddings()
            
            # 创建测试输入
            input_ids = torch.tensor(test_token_ids).unsqueeze(0).to(model.llm.device)
            
            # 前向+反向传播
            outputs = model.llm(input_ids)
            loss = outputs.logits.sum()  # 任意损失函数

            loss.backward()
            

            for token_id in test_token_ids:
                token = tokenizer.convert_ids_to_tokens(token_id)
                is_trainable = embedding.weight[token_id].requires_grad
                has_grad = embedding.weight.grad[token_id].abs().sum().item() > 0
                
                status = "可训练" if is_trainable else "冻结"
                grad_status = "有梯度" if has_grad else "无梯度"
                
                print(f"Token '{token}' (ID:{token_id}) [{status}]: {grad_status}, {embedding.weight.data[token_id].requires_grad}")

        # # 使用示例
        # test_tokens = [
        #     tokenizer.convert_tokens_to_ids(f"<{self.args.cityName}_crossing_0>"),  # 应可训练
        #     tokenizer.convert_tokens_to_ids("the")     # 普通token（应冻结）
        # ]
        # model.train()
        # print("Embedding layer 的地址:", id(embedding_layer.weight))
        # print(test_tokens)
        # print("所有 token 的 requires_grad 情况：")
        # print(embedding_layer.weight.requires_grad)  # 整个权重矩阵是否可训练（应该是 False）
        # print("特定 token 的 requires_grad 情况：")
        # print(len(trainable_token_ids))
        # for token_id in trainable_token_ids[:5]:
        #     print(f"Token {token_id}: {embedding_layer.weight[token_id].requires_grad}")
        # verify_token_gradients(model, tokenizer, test_tokens)

        print(model)
        return model
    
    def _get_data(self, flag):
        print(flag)
        data_set, data_loader = DataProvider(self.args, flag)
        return data_set, data_loader
    def _select_criterion(self):
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        return criterion
    
    def vali(self, vali_data_loader):
        vali_loss = []
        self.model.eval()
        with torch.no_grad():
            for data in vali_data_loader:
                vali_path, vali_label = data
                vaild_logits = self.model.predictMaskTokens(vali_path)
                vali_loss_i = self.criterion(
                    vaild_logits.view(-1, self.vocab_size),
                    vali_label.view(-1)
                )
                vali_loss.append(vali_loss_i.item())

        vali_loss_epoch = np.average(vali_loss)

        return vali_loss_epoch

    def train(self, setting, logging):
        _ , train_loader = self._get_data(flag='train')
        _ , vali_loader = self._get_data(flag='val')
        _ , test_loader = self._get_data(flag='test')
        train_batch_num = len(train_loader)
        
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints', setting)
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=10, verbose=True)
    
        #train results
        train_loss = []
        

        #vali results
        vali_loss = []
        

        #test results
        test_loss = []
        
        
        train_batch_num = len(train_loader)
        iter_count = 0

        for epoch in range(self.args.train_epochs):
            epoch_start = time.time()
            self.model.train()
            train_loss_epoch = []
            
            for data in train_loader:
                iter_count += 1

                train_path, train_label = data
                
                train_logits = self.model.predictMaskTokens(train_path)
                
                loss = self.criterion(
                    train_logits.view(-1, self.vocab_size),
                    train_label.view(-1)
                )
                train_loss_epoch.append(loss.item())
                self.model_optim.zero_grad()
                loss.backward()
                self.model_optim.step()
                print("\t train iters: {0}, epoch: {1} | loss: {2:.7f}".format(iter_count , epoch + 1, loss.item()))  
                if iter_count % 100000 == 2:
                    # 检查参数变化
                    for name, param in self.model.named_parameters():
                        if param.requires_grad:
                            if name in self.prev_params:
                                change = (param.data - self.prev_params[name]).abs().sum().item()
                                print(f"Parameter {name} changed by: {change}")
                    original_emb = self.model.llm.get_input_embeddings().weight.detach().cpu().numpy()
                    crossing_emb = self.model.crossingEmbedding.weight.detach().cpu().numpy()
                    # 计算每个token的L2距离
                    distances = np.linalg.norm(original_emb - crossing_emb, axis=1)
                    # 找出变化最大的token索引
                    changed_indices = np.where(distances > 1e-6)[0]  # 设置一个小的阈值来检测变化
                    
                    print(f"Total tokens: {len(original_emb)}")
                    print(f"Number of changed tokens: {len(changed_indices)}")
                    print(f"Changed token indices: {changed_indices}")
                    print("train_path:", train_path)
                    
                    print(original_emb[train_path[0][0]])
                    print(crossing_emb[train_path[0][0]])

                    print(original_emb[train_path[0][1]])
                    print(crossing_emb[train_path[0][1]])

            train_loss.append(np.average(train_loss_epoch))
            
            print('---------- starting vali ----------')
            vali_loss_epoch = self.vali(vali_loader)
            vali_loss.append(vali_loss_epoch)

            print('---------- starting test ----------')
            test_loss_epoch = self.vali(test_loader)
            test_loss.append(test_loss_epoch)
            
            early_stopping(vali_loss_epoch, self.model, path, self.args)

            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(self.model_optim, epoch + 1, self.args)

            epoch_end = time.time()
            logging.info(f'the cost of one epoch:{epoch_end-epoch_start:.3f}秒.')

        save_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'train/'
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        #loss, mid_loss, left_loss, right_loss, lt_loss
        
        np.save(save_path + 'train_loss.npy',train_loss)
        
        np.save(save_path+'vali_loss.npy',vali_loss)

        np.save(save_path+'test_results.npy',test_loss)

        best_model_path = path + f'/{self.args.model}_checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        if not os.path.exists(f'./params/{self.args.model}'):
            os.makedirs(f'./params/{self.args.model}')
        torch.save(self.model,f'./params/{self.args.model}/' + setting + '.pth')
        return self.model

    def test(self, setting):
        _ , test_loader = self._get_data(flag='test')
        # _ , train_loader = self._get_data(flag='train')
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints',setting)
        print('loading model')
        self.model.load_state_dict(torch.load(os.path.join(path, f'{self.args.model}_checkpoint.pth')),strict = True)
        
        # best_model_train_loss = []
        best_model_test_loss = []
        
        folder_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'test/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        self.model.eval()
        
        print('----------starting testing test data----------')
        with torch.no_grad():
            for data in test_loader:
                test_path, test_label = data
                
                test_logits = self.model.predictMaskTokens(test_path)
                loss = self.criterion(
                    test_logits.view(-1, self.vocab_size),
                    test_label.view(-1)
                )
            
                best_model_test_loss.append(loss.item())
                
        
        np.save(folder_path + 'best_model_test_loss.npy',best_model_test_loss)
        return




