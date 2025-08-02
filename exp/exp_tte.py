from data_provider.data_factory import DataProvider
from exp.exp_basic import Exp_Basic

from utils.tools import EarlyStopping, adjust_learning_rate, estimate_memory_usage
import torch
import torch.nn as nn
# from peft3 import LoraConfig, get_peft_model
import os
import time
import warnings
from tqdm import tqdm
import numpy as np
warnings.filterwarnings('ignore')



class Exp_PathFMTTE(Exp_Basic):
    def __init__(self, args):
        super(Exp_PathFMTTE, self).__init__(args)
        self.vocab_size = args.vocab_size
        
        self.criterion_rg = nn.MSELoss()    #回归预测
        
    def _build_model(self):
        def compare_parameters(before, after, threshold=1e-6):
            """
            比较两个state_dict的参数变化
            
            参数:
                before: 加载前的state_dict
                after: 加载后的state_dict
                threshold: 认为有变化的阈值
            
            返回:
                dict: 包含变化信息的字典
            """
            changes = {}
            for key in before:
                if key not in after:
                    continue
                    
                param_before = before[key].float()
                param_after = after[key].float()
                
                # 计算变化量
                diff = torch.abs(param_after - param_before)
                max_diff = torch.max(diff).item()
                mean_diff = torch.mean(diff).item()
                
                # 判断是否有显著变化
                changed = max_diff > threshold
                
                changes[key] = {
                    'shape': tuple(param_before.shape),
                    'max_diff': max_diff,
                    'mean_diff': mean_diff,
                    'changed': changed,
                    'before_mean': torch.mean(param_before).item(),
                    'after_mean': torch.mean(param_after).item()
                }
            
            return changes

        def print_changes(changes):
            """
            打印参数变化信息
            """
            print("\n参数变化统计:")
            print(f"{'参数名':<50} {'形状':<20} {'最大变化':<12} {'平均变化':<12} {'是否变化':<8} {'前均值':<12} {'后均值':<12}")
            print("-"*120)
            
            changed_count = 0
            for key, info in changes.items():
                if info['changed']:
                    changed_count += 1
                    print(f"{key:<50} {str(info['shape']):<20} {info['max_diff']:<12.4e} {info['mean_diff']:<12.4e} {'是':<8} {info['before_mean']:<12.4e} {info['after_mean']:<12.4e}")
            
            print("\n汇总:")
            print(f"总参数数量: {len(changes)}")
            print(f"变化参数数量: {changed_count} ({changed_count/len(changes)*100:.2f}%)")
            print(f"未变化参数数量: {len(changes)-changed_count} ({(len(changes)-changed_count)/len(changes)*100:.2f}%)")
        model = torch.load(self.args.tte_initial_path).cuda()


        # model = self.model_dict[self.args.model](self.args)
        # # 加载旧模型的完整结构和权重
        # pretrained_model = torch.load(self.args.pretrained_PhaseTwo_path)  # 替换为 self.args.pretrained_PhaseTwo_path
        # # 获取旧模型的 state_dict（权重字典）
        # pretrained_dict = pretrained_model.state_dict() if hasattr(pretrained_model, 'state_dict') else pretrained_model
        # # 初始化四个城市 LoRA adapter
        # cities = ["xian", "chengdu", "danmai", "porto"]
        # crossingNum = {
        #     "xian": 5052,
        #     "chengdu": 9511,
        #     "danmai": 12132,
        #     "porto": 10667
        # }
        # for city in cities:
        #     model.add_city_adapter(city)
        # new_dict = model.state_dict()

        # # 记录加载前的参数
        # before_dict = {k: v.clone() for k, v in model.state_dict().items()}

        # # 从旧模型中过滤出在新模型中也存在的参数
        # matched_dict = {k: v for k, v in pretrained_dict.items() if k in new_dict and v.size() == new_dict[k].size()}

        # # 更新新模型的权重
        # new_dict.update(matched_dict)
        # model.load_state_dict(new_dict)

        # # 记录加载后的参数
        # after_dict = {k: v.clone() for k, v in model.state_dict().items()}

        # # 比较参数变化
        # changes = compare_parameters(before_dict, after_dict)
        # print_changes(changes)

        # model.set_adapter(self.args.cityName)
        model.set_adapter('xian')
        estimate_memory_usage(model, self.args)
        # print("llm_emb:", model.llm_emb.requires_grad)
        # print("crossingEmbedding: ", model.crossingEmbedding.weight.requires_grad)
        # 检查LoRA适配器的可训练参数
        for name, param in model.named_parameters():
            if '_tte' in name:
                param.requires_grad = True
            # elif "15.mlp" in name:
            #     param.requires_grad = True
            # elif '15.mlp.gate_proj' in name or '14.mlp.gate_proj' in name:
            #     param.requires_grad = True
            # elif '15.mlp.up_proj' in name or '15.mlp.up_proj' in name or '15.mlp.up_proj' in name:
            #     param.requires_grad = True
            # elif '15.mlp.down_proj' in name or '15.mlp.down_proj' in name or '15.mlp.down_proj' in name:
            #     param.requires_grad = True
            # elif '15.input_layernorm' in name or '15.input_layernorm' in name or '15.input_layernorm' in name:
            #     param.requires_grad = True
            # elif '15.post_attention_layernorm' in name or '15.post_attention_layernorm' in name or '15.post_attention_layernorm' in name:
            #     param.requires_grad = True
            # elif 'model.norm.' in name:
            #     param.requires_grad = True
            # elif 'norm' in name:
            #     param.requires_grad = True
            # elif 'input_layernorm' in name:
            #     param.requires_grad = True
            # elif 'post_attention_layernorm' in name:
            #     param.requires_grad = True
            elif 'gate_proj' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
            if param.requires_grad:  
                print(f"可训练: {name} | 形状: {param.shape} | 参数量: {param.numel()}")
            else:
                
                print(f"冻结: {name}")  
        # 在训练循环中添加参数监控
        self.prev_params = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.prev_params[name] = param.data.clone().cpu()

        return model

    
    def _get_data(self, flag):
        print(flag)
        data_set, data_loader = DataProvider(self.args, flag)
        return data_set, data_loader
    
    def _select_criterion(self):
        criterion = nn.MSELoss()    #回归预测
        return criterion

    def vali(self, vali_data_loader):
        vali_loss = []
        vali_mape = []
        vali_mae = []

        self.model.eval()

        with torch.no_grad():
            for data in vali_data_loader:
                vali_path, vali_time, _ , _, _, _, _, _ = data
                
                pred = self.model.tteForward(vali_path)

                loss = self.criterion(pred, vali_time)
                mape = torch.mean(torch.abs((pred - vali_time) / vali_time)).item()
                mae = torch.mean(torch.abs(pred - vali_time)).item()
                vali_loss.append(loss.item())
                vali_mape.append(mape)
                vali_mae.append(mae)

        vali_loss_epoch = np.average(vali_loss)
        vali_mape_epoch = np.average(vali_mape)
        vali_mae_epoch = np.average(vali_mae)

        return vali_loss_epoch, vali_mape_epoch, vali_mae_epoch
    def train(self, setting, logging):
        
        _ , train_loader = self._get_data(flag='train')
        _ , vali_loader = self._get_data(flag='val')
        _ , test_loader = self._get_data(flag='test')
                
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints', setting)
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=10, verbose=True)
    
        #train results
        train_loss = []
        train_mape = []
        train_mae = []
        

        #vali results
        vali_loss = []
        vali_mape = []
        vali_mae = []

        #test results
        test_loss = []
        test_mape = []
        test_mae = []
        
        iter_count = 0
        iter_loss = []
        iter_mape = []
        iter_mae = []

        for epoch in range(self.args.train_epochs):
            epoch_start = time.time()
            self.model.train()
            train_loss_epoch = []
            train_mape_epoch = []
            train_mae_epoch = []
            
            
            for data in train_loader:
                iter_count += 1
                train_path, train_time, _, _, _, _, _, _ = data
                pred = self.model.tteForward(train_path)

                loss = self.criterion(pred, train_time)
                mape = torch.mean(torch.abs((pred - train_time) / train_time)).item()
                mae = torch.mean(torch.abs(pred - train_time)).item()
                

                
                

                train_loss_epoch.append(loss.item())
                train_mae_epoch.append(mae)
                train_mape_epoch.append(mape)

                
                self.model_optim.zero_grad()
                loss.backward()
                self.model_optim.step()

               

                print("\t train iters: {0}, epoch: {1} | loss: {2:.7f}".format(iter_count , epoch + 1, loss.item()))  
                if iter_count % 10000 == 1:
                    # 检查参数变化
                    for name, param in self.model.named_parameters():
                        if param.requires_grad:
                            if name in self.prev_params:
                                change = (param.data.cpu() - self.prev_params[name]).abs().sum().item()
                                print(f"Parameter {name} changed by: {change}")
                    

            train_loss.append(np.average(train_loss_epoch))
            train_mae.append(np.average(train_mae_epoch))
            train_mape.append(np.average(train_mape_epoch))

            print('---------- starting vali ----------')
            vali_loss_epoch, vali_mape_epoch, vali_mae_epoch = self.vali(vali_loader)
            vali_loss.append(vali_loss_epoch)
            vali_mape.append(vali_mape_epoch)
            vali_mae.append(vali_mae_epoch)

            print('---------- starting test ----------')
            test_loss_epoch, test_mape_epoch, test_mae_epoch = self.vali(test_loader)
            test_loss.append(test_loss_epoch)
            test_mape.append(test_mape_epoch)
            test_mae.append(test_mae_epoch)
            
            
            early_stopping(vali_loss_epoch, self.model, path, self.args)

            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(self.model_optim, epoch + 1, self.args)

            epoch_end = time.time()
            logging.info(f'the cost of one epoch:{epoch_end - epoch_start:.3f}秒.')

        save_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'train/'
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        #loss, mid_loss, left_loss, right_loss, lt_loss
        
        train_results = []
        train_results.append(train_loss)
        train_results.append(train_mape)
        train_results.append(train_mae)
        np.save(save_path + 'train_results.npy',train_results)

        
        
        vali_results = []
        vali_results.append(vali_loss)
        vali_results.append(vali_mape)
        vali_results.append(vali_mae)
        np.save(save_path+'vali_results.npy',vali_results)

        test_results = []
        test_results.append(test_loss)
        test_results.append(test_mape)
        test_results.append(test_mae)
        np.save(save_path+'test_results.npy',test_results)

        best_model_path = path + f'/{self.args.model}_checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        if not os.path.exists(f'./params/{self.args.model}'):
            os.makedirs(f'./params/{self.args.model}')
        torch.save(self.model,f'./params/{self.args.model}/' + setting + '.pth')
        return self.model

    def test(self, setting):
        _ , test_loader = self._get_data(flag='test')
        # _ , train_loader = self._get_data(flag='train')
        # path = os.path.join(f'./experiments/{self.args.model}/checkpoints',setting)
        # print('loading model')
        # self.model.load_state_dict(torch.load(os.path.join(path, f'{self.args.model}_checkpoint.pth')),strict = True)
        # self.model.load_state_dict(torch.load('/root/workspace/PathFM/experiments/PathFMTTE/checkpoints/0619_1900_chengdu_bts32_info_tte_chengdu_0619_01/PathFMTTE_checkpoint.pth'),strict = True)
        
        
        best_model_test_loss = []
        best_model_test_mape = []
        best_model_test_mae = []
        best_model_test_mare = []

        folder_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'test/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        self.model.eval()
        
        print('----------starting testing test data----------')
        with torch.no_grad():
            for data in tqdm(test_loader):
                test_path, test_time, _, _, _, _, _, _ = data
                test_tte = self.model.tteForward(test_path)

                loss = self.criterion(test_tte, test_time)
                mape = torch.mean(torch.abs((test_tte - test_time) / test_time)).item()
                mae = torch.mean(torch.abs(test_tte - test_time)).item()
                mare = (torch.sum(torch.abs(test_tte - test_time))/torch.sum(test_time)).item()
                
                best_model_test_loss.append(loss.item())
                best_model_test_mape.append(mape)
                best_model_test_mae.append(mae)
                best_model_test_mare.append(mare)
        
        best_model_test_results = []
        best_model_test_results.append(best_model_test_loss)
        best_model_test_results.append(best_model_test_mape)
        best_model_test_results.append(best_model_test_mae)
        best_model_test_results.append(best_model_test_mare)
        np.save(folder_path + 'best_model_test_results.npy',best_model_test_results)
        return







