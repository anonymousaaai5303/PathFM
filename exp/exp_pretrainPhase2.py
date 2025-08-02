from data_provider.data_factory import DataProvider
from exp.exp_basic import Exp_Basic

from utils.tools import EarlyStopping, adjust_learning_rate, estimate_memory_usage
import torch
import torch.nn as nn
# from peft3 import LoraConfig, get_peft_model
import os
import time
import warnings
import numpy as np
warnings.filterwarnings('ignore')



class Exp_PathFMPretrainTwo(Exp_Basic):
    def __init__(self, args):
        super(Exp_PathFMPretrainTwo, self).__init__(args)
        self.vocab_size = args.vocab_size
        self.criterion_multi = nn.CrossEntropyLoss()   #多元分类
        self.criterion_rg = nn.MSELoss()    #回归预测
        # self.criterion_binary = nn.BCELoss()    #二元分类
        self.criterion_binary = nn.BCEWithLogitsLoss()
 
        # #deepspeed
        # import deepspeed
        # from deepspeed.ops.adam import DeepSpeedCPUAdam
        # optimizer = DeepSpeedCPUAdam(self.model.parameters(), lr=1e-3)
        # self.model, self.model_optim, _, _ = deepspeed.initialize(
        #     model=self.model,
        #     optimizer=optimizer,
        #     config="ds_config.json"
        # )
    def _build_model(self):
        if hasattr(self.args, 'pretrained_PhaseTwo_path') and self.args.pretrained_PhaseTwo_path:
            model = torch.load(self.args.pretrained_PhaseTwo_path).cuda()
           
            model.set_adapter(self.args.cityName)
            estimate_memory_usage(model, self.args)
            # print("llm_emb:", model.llm_emb.requires_grad)
            # print("crossingEmbedding: ", model.crossingEmbedding.weight.requires_grad)
            # 检查LoRA适配器的可训练参数
            for name, param in model.named_parameters():
                
                if 'keysDict.city' in name or 'trans_input' in name:
                    param.requires_grad = True
                if 'crossingEmbedding' in name or 'mlm_head' in name or 'lora_B' in name:
                    param.requires_grad = False
                if param.requires_grad:  
                    print(f"可训练: {name} | 形状: {param.shape} | 参数量: {param.numel()}")
                else:
                    
                    print(f"冻结: {name}")  
            # # 在训练循环中添加参数监控
            self.prev_params = {}
            for name, param in model.named_parameters():
                print(f"name: {name},  params:{param.data}")
                if param.requires_grad:
                    self.prev_params[name] = param.data.clone().to(model.llm.device)

            return model

        model = self.model_dict[self.args.model](self.args)

        # 如果有预训练模型路径，则加载参数
        if hasattr(self.args, 'pretrained_model_path') and self.args.pretrained_model_path:

            
            model.add_city_adapter("xian")
            model.add_city_adapter("chengdu")
            model.add_city_adapter("porto")
            model.add_city_adapter("danmai")

            
            
            # def load_partial_state_dict(model, state_dict, verbose=True):
            #     model_dict = model.state_dict()
                
            #     # 初始化统计信息
            #     loaded = []
            #     skipped_missing = []
            #     skipped_size_mismatch = []
                
            #     matched_state_dict = {}
                
            #     for k, v in state_dict.items():
            #         if k not in model_dict:
            #             skipped_missing.append(k)
            #             continue
                        
            #         if v.size() != model_dict[k].size():
            #             skipped_size_mismatch.append((k, v.size(), model_dict[k].size()))
            #             continue
                        
            #         matched_state_dict[k] = v
            #         loaded.append(k)
                
            #     model_dict.update(matched_state_dict)
            #     model.load_state_dict(model_dict, strict=False)
            #     # 打印加载信息
            #     if verbose:
            #         print("\n===== 参数加载报告 =====")
            #         print(f"成功加载的参数 ({len(loaded)}个):")
            #         if loaded:
            #             print(" - " + "\n - ".join(loaded))
            #         else:
            #             print(" (无)")
                        
            #         print(f"\n跳过的参数 - 模型中不存在 ({len(skipped_missing)}个):")
            #         if skipped_missing:
            #             print(" - " + "\n - ".join(skipped_missing))
            #         else:
            #             print(" (无)")
                        
            #         print(f"\n跳过的参数 - 尺寸不匹配 ({len(skipped_size_mismatch)}个):")
            #         if skipped_size_mismatch:
            #             for item in skipped_size_mismatch:
            #                 print(f" - {item[0]}: 预训练尺寸 {item[1]}, 当前模型尺寸 {item[2]}")
            #         else:
            #             print(" (无)")
                    
            #         print(f"\n总结: 共尝试加载 {len(state_dict)} 个参数")
            #         print(f"      成功加载 {len(loaded)} 个")
            #         print(f"      跳过 {len(skipped_missing)+len(skipped_size_mismatch)} 个")
            #         print("=======================\n")
                
            #     return model
            def load_partial_state_dict(model, state_dict, verbose=True):
                model_dict = model.state_dict()
                
                # 记录原始参数值（用于比较变化）
                original_params = {k: v.clone() for k, v in model_dict.items()}
                
                # 初始化统计信息
                loaded = []
                skipped_missing = []
                skipped_size_mismatch = []
                changed_params = []
                unchanged_params = []
                
                matched_state_dict = {}
                
                for k, v in state_dict.items():
                    if k not in model_dict:
                        skipped_missing.append(k)
                        continue
                        
                    if v.size() != model_dict[k].size():
                        skipped_size_mismatch.append((k, v.size(), model_dict[k].size()))
                        continue
                        
                    matched_state_dict[k] = v
                    loaded.append(k)
                
                # 更新模型参数
                model_dict.update(matched_state_dict)
                model.load_state_dict(model_dict, strict=False)
                
                # 检查参数变化
                current_params = model.state_dict()
                for k in loaded:
                    original = original_params[k]
                    current = current_params[k]
                    change = torch.abs(original - current).sum().item()
                    
                    if change > 1e-6:  # 认为有显著变化
                        changed_params.append((k, change, original.mean().item(), current.mean().item()))
                    else:
                        unchanged_params.append(k)
                
                # 打印加载信息
                if verbose:
                    print("\n===== 参数加载详细报告 =====")
                    print(f"成功加载的参数 ({len(loaded)}个):")
                    if loaded:
                        print(" - " + "\n - ".join(loaded))
                    else:
                        print(" (无)")
                        
                    print(f"\n实际发生变化的参数 ({len(changed_params)}个):")
                    if changed_params:
                        for param_info in changed_params:
                            name, change, orig_mean, curr_mean = param_info
                            print(f" - {name}:")
                            print(f"   变化量: {change:.6f}")
                            print(f"   原始均值: {orig_mean:.6f} -> 当前均值: {curr_mean:.6f}")
                    else:
                        print(" (无)")
                        
                    print(f"\n加载但未变化的参数 ({len(unchanged_params)}个):")
                    if unchanged_params:
                        print(" - " + "\n - ".join(unchanged_params))
                    else:
                        print(" (无)")
                        
                    print(f"\n跳过的参数 - 模型中不存在 ({len(skipped_missing)}个):")
                    if skipped_missing:
                        print(" - " + "\n - ".join(skipped_missing[:10]))  # 只显示前10个避免过多输出
                        if len(skipped_missing) > 10:
                            print(f"  (以及另外 {len(skipped_missing)-10} 个...)")
                    else:
                        print(" (无)")
                        
                    print(f"\n跳过的参数 - 尺寸不匹配 ({len(skipped_size_mismatch)}个):")
                    if skipped_size_mismatch:
                        for item in skipped_size_mismatch[:5]:  # 只显示前5个
                            print(f" - {item[0]}: 预训练尺寸 {item[1]}, 当前模型尺寸 {item[2]}")
                        if len(skipped_size_mismatch) > 5:
                            print(f"  (以及另外 {len(skipped_size_mismatch)-5} 个...)")
                    else:
                        print(" (无)")
                    
                    print("\n===== 关键参数变化 =====")
                    # 特别关注某些关键参数
                    target_params = [k for k in loaded if 'lora_' in k or 'keysDict' in k or 'trans_input' in k]
                    for k in target_params:
                        original = original_params[k]
                        current = current_params[k]
                        change = torch.abs(original - current).sum().item()
                        print(f"{k}:")
                        print(f"  变化量: {change:.6f}")
                        print(f"  原始形状: {original.shape} 当前形状: {current.shape}")
                        print(f"  原始均值: {original.mean().item():.6f} -> 当前均值: {current.mean().item():.6f}")
                        if original.numel() <= 10:  # 如果参数很少，打印全部值
                            print(f"  原始值: {original.detach().cpu().numpy()}")
                            print(f"  当前值: {current.detach().cpu().numpy()}")
                    
                    print(f"\n总结: 共尝试加载 {len(state_dict)} 个参数")
                    print(f"      成功加载 {len(loaded)} 个 (其中 {len(changed_params)} 个有变化)")
                    print(f"      跳过 {len(skipped_missing)+len(skipped_size_mismatch)} 个")
                    print("=============================\n")
                
                return model

            #### 只需要在第一次训练时使用 ####

            # print(f"Loading pretrained parameters from {self.args.pretrained_model_path}")
            # model = load_partial_state_dict(model, torch.load(self.args.pretrained_model_path))
            
            #### 后续训练使用下面 ####
            # print("------start loading pretrain lora models------")
        
            print(f"Loading pretrained parameters from {self.args.pretrained_model_path}")
            
            model.load_state_dict(torch.load(self.args.pretrained_model_path),strict = False)

        model.set_adapter(self.args.cityName)
        estimate_memory_usage(model, self.args)
        # print("llm_emb:", model.llm_emb.requires_grad)
        # print("crossingEmbedding: ", model.crossingEmbedding.weight.requires_grad)
        # 检查LoRA适配器的可训练参数
        for name, param in model.named_parameters():
            if 'keysDict.city' in name or 'trans_input' in name:
                param.requires_grad = True
            if 'crossingEmbedding' in name or 'mlm_head' in name or 'lora_CC' in name:
                param.requires_grad = False
            if param.requires_grad:  
                print(f"可训练: {name} | 形状: {param.shape} | 参数量: {param.numel()}")
            else:
                
                print(f"冻结: {name}")  
        # 在训练循环中添加参数监控
        self.prev_params = {}
        
        for name, param in model.named_parameters():
            # print(f"name: {name},  params:{param.data}")
            if param.requires_grad:
                self.prev_params[name] = param.data.clone().to(model.llm.device)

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
                vali_path1, vali_time, vali_speed, vali_pathpep, vali_label, vali_path21, vali_path22, vali_sim = data
                vali_tte, vali_tse, vali_pep, vali_psc = self.model.multiTaskForward(vali_path1, vali_pathpep, vali_path21, vali_path22)

                vali_loss_tte_i = self.criterion_rg(vali_tte, vali_time)
                vali_loss_tse_i = self.criterion_rg(vali_tse, vali_speed)
                vali_loss_pep_i = self.criterion_multi(
                    vali_pep.view(-1, self.vocab_size),
                    vali_label.view(-1)
                )
                vali_loss_psc_i = self.criterion_binary(vali_psc.squeeze(), vali_sim.float())

                # 预存所有相关参数
                lora_params = {}
                lora_active_params = {}
                
                # 单次遍历分类参数
                for name, param in self.model.named_parameters():
                    if "lora_A" in name and self.args.cityName not in name:
                        prefix = name.split("lora_A")[0] + name.split("lora_A")[1]
                        lora_params[prefix] = param
                    elif "lora_A" in name and self.args.cityName in name:
                        prefix = name.split("lora_A")[0][:-1]
                        lora_active_params[prefix] = param
                
                # 计算正交损失
                vali_loss_orth = 0.
                for prefix in lora_params:
                    if prefix.split('..')[0] in lora_active_params:
                        A = lora_params[prefix]  # [r, dim]
                        A_active = lora_active_params[prefix.split('..')[0]]  # [r, dim]
                        vali_loss_orth += torch.abs(A @ A_active.T).sum()
                vali_loss_i = vali_loss_tte_i + vali_loss_tse_i + vali_loss_pep_i + vali_loss_psc_i + vali_loss_orth
                vali_loss.append(vali_loss_i.item())
                
        vali_loss_epoch = np.average(vali_loss)
        
        return vali_loss_epoch
    def train(self, setting, logging):
        print("optimizer: ", self.model_optim.state_dict())
        _ , train_loader = self._get_data(flag='train')
        _ , vali_loader = self._get_data(flag='val')
        _ , test_loader = self._get_data(flag='test')
                
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints', setting)
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=10, verbose=True)
    
        #train results
        train_loss = []
        train_loss_tte = []
        train_loss_tse = []
        train_loss_pep = []
        train_loss_psc = []
        train_loss_orth = []
        

        #vali results
        vali_loss = []
        

        #test results
        test_loss = []
        
        
        iter_count = 0

        for epoch in range(self.args.train_epochs):
            epoch_start = time.time()
            self.model.train()
            train_loss_epoch = []
            train_loss_epoch_tte = []
            train_loss_epoch_tse = []
            train_loss_epoch_pep = []
            train_loss_epoch_psc = []
            train_loss_epoch_orth = []
            

            train_loss_batch = []       
            train_loss_batch_tte = []
            train_loss_batch_tse = []
            train_loss_batch_pep = []
            train_loss_batch_psc = []
            train_loss_batch_orth = []

            for data in train_loader:
                iter_count += 1
                train_path1, train_time, train_speed, train_pathpep, train_label, train_path21, train_path22, train_sim = data
                train_tte, train_tse, train_pep, train_psc = self.model.multiTaskForward(train_path1, train_pathpep, train_path21, train_path22)

                loss_tte = self.criterion_rg(train_tte, train_time)
                loss_tse = self.criterion_rg(train_tse, train_speed)
                loss_pep = self.criterion_multi(
                    train_pep.view(-1, self.vocab_size),
                    train_label.view(-1)
                )
                
                loss_psc = self.criterion_binary(train_psc.squeeze(), train_sim.float())
                

                # 预存所有相关参数
                lora_params = {}
                lora_active_params = {}
                
                # 单次遍历分类参数
                for name, param in self.model.named_parameters():
                    if "lora_A" in name and self.args.cityName not in name:
                        prefix = name.split("lora_A")[0] + name.split("lora_A")[1]
                        lora_params[prefix] = param
                    elif "lora_A" in name and self.args.cityName in name:
                        prefix = name.split("lora_A")[0][:-1]
                        lora_active_params[prefix] = param
                
                # 计算正交损失
                loss_orth = 0.
                for prefix in lora_params:
                    if prefix.split('..')[0] in lora_active_params:
                        A = lora_params[prefix]  # [r, dim]
                        A_active = lora_active_params[prefix.split('..')[0]]  # [r, dim]
                        loss_orth += torch.abs(A @ A_active.T).sum()

                # print("loss_tte", loss_tte)
                # print("loss_pep", loss_pep)
                # print("loss_psc", loss_psc)
                # print("loss_pep", loss_pep)
                
                loss = loss_tte + loss_tse + loss_pep + loss_psc + loss_orth

                # print(loss_tte.item())
                # print(loss_tse.item())
                # print(loss_pep.item())
                # print(loss_psc.item())
                # print(loss_orth.item())

                train_loss_epoch.append(loss.item())
                train_loss_epoch_tte.append(loss_tte.item())
                train_loss_epoch_tse.append(loss_tse.item())
                train_loss_epoch_pep.append(loss_pep.item())
                train_loss_epoch_psc.append(loss_psc.item())
                train_loss_epoch_orth.append(loss_orth.item())

                train_loss_batch.append(loss.item())
                train_loss_batch_tte.append(loss_tte.item())
                train_loss_batch_tse.append(loss_tse.item())
                train_loss_batch_pep.append(loss_pep.item())
                train_loss_batch_psc.append(loss_psc.item())
                train_loss_batch_orth.append(loss_orth.item())

                self.model_optim.zero_grad()
                loss.backward()
                self.model_optim.step()

                #deepspeed
                # self.model.backward(loss)
                # self.model.step()

                print("\t train iters: {0}, epoch: {1} | loss: {2:.7f}".format(iter_count , epoch + 1, loss.item()))  
                # print(loss_tte.item())
                # print(loss_tse.item())
                # print(loss_pep.item())
                # print(loss_psc.item())
                # print(loss_orth.item())
                # if iter_count % 100000 == 6:
                #     # 检查参数变化
                #     for name, param in self.model.named_parameters():
                #         if param.requires_grad:
                #             if name in self.prev_params:
                #                 change = (param.data - self.prev_params[name]).abs().sum().item()
                #                 print(f"Parameter {name} changed by: {change}")
                            # # 打印梯度信息
                            # if param.grad is not None:
                            #     grad_norm = param.grad.data.abs().sum().item()  # 梯度绝对值之和
                            #     grad_mean = param.grad.data.mean().item()      # 梯度平均值
                            #     grad_std = param.grad.data.std().item()        # 梯度标准差
                            #     print(f"Gradient {name} - norm: {grad_norm:.6f}, mean: {grad_mean:.6f}, std: {grad_std:.6f}")
                            # else:
                            #     print(f"Gradient {name} - None (no gradient)")

                    

            train_loss.append(np.average(train_loss_epoch))
            train_loss_tte.append(np.average(train_loss_epoch_tte))
            train_loss_tse.append(np.average(train_loss_epoch_tse))
            train_loss_pep.append(np.average(train_loss_epoch_pep))
            train_loss_psc.append(np.average(train_loss_epoch_psc))
            train_loss_orth.append(np.average(train_loss_epoch_orth))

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
        np.save(save_path + 'train_loss_tte.npy',train_loss_tte)
        np.save(save_path + 'train_loss_tse.npy',train_loss_tse)
        np.save(save_path + 'train_loss_pep.npy',train_loss_pep)
        np.save(save_path + 'train_loss_psc.npy',train_loss_psc)
        np.save(save_path + 'train_loss_orth.npy',train_loss_orth)


        np.save(save_path + 'train_loss_batch.npy',train_loss_batch)
        np.save(save_path + 'train_loss_tte_batch.npy',train_loss_batch_tte)
        np.save(save_path + 'train_loss_tse_batch.npy',train_loss_batch_tse)
        np.save(save_path + 'train_loss_pep_batch.npy',train_loss_batch_pep)
        np.save(save_path + 'train_loss_psc_batch.npy',train_loss_batch_psc)
        np.save(save_path + 'train_loss_orth_batch.npy',train_loss_batch_orth)
        
        np.save(save_path+'vali_loss.npy',vali_loss)
        np.save(save_path+'test_loss.npy',test_loss)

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
        
        
        best_model_test_loss = []
        
        folder_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'test/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        self.model.eval()
        
        print('----------starting testing test data----------')
        with torch.no_grad():
            for data in test_loader:
                test_path1, test_time, test_speed, test_pathpep, test_label, test_path21, test_path22, test_sim = data
                test_tte, test_tse, test_pep, test_psc = self.model.multiTaskForward(test_path1, test_pathpep, test_path21, test_path22)

                loss_tte = self.criterion_rg(test_tte, test_time)
                loss_tse = self.criterion_rg(test_tse, test_speed)
                loss_pep = self.criterion_multi(
                    test_pep.view(-1, self.vocab_size),
                    test_label.view(-1)
                )
                loss_psc = self.criterion_binary(test_psc.squeeze(), test_sim.float())

                # 预存所有相关参数
                lora_params = {}
                lora_active_params = {}
                
                
                # 单次遍历分类参数
                for name, param in self.model.named_parameters():
                    if "lora_A" in name and self.args.cityName not in name:
                        prefix = name.split("lora_A")[0] + name.split("lora_A")[1]
                        lora_params[prefix] = param
                    elif "lora_A" in name and self.args.cityName in name:
                        prefix = name.split("lora_A")[0][:-1]
                        lora_active_params[prefix] = param
                
                # 计算正交损失
                loss_orth = 0.
                for prefix in lora_params:
                    if prefix.split('..')[0] in lora_active_params:
                        A = lora_params[prefix]  # [r, dim]
                        A_active = lora_active_params[prefix.split('..')[0]]  # [r, dim]
                        loss_orth += torch.abs(A @ A_active.T).sum()

                loss = loss_tte + loss_tse + loss_pep + loss_psc + loss_orth

                
                
            
                best_model_test_loss.append(loss.item())
                
        
        np.save(folder_path + 'best_model_test_loss.npy',best_model_test_loss)
        return




