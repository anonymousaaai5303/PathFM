from data_provider.data_factory import DataProvider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate
import torch
import torch.nn as nn
from torch import optim
from sklearn import preprocessing
from peft import LoraConfig, get_peft_model
import os
import time
import warnings
import numpy as np
warnings.filterwarnings('ignore')

class Exp_PathFMPretrain(Exp_Basic):
    def __init__(self, args):
        super(Exp_PathFMPretrain, self).__init__(args)
    def _build_model(self):
        model = self.model_dict[self.args.model](self.args)
        # 定义LoRA配置
        lora_config = LoraConfig(
            r=8,  # 低秩矩阵的秩
            lora_alpha=16,  # LoRA的缩放因子
            target_modules = ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj", "mlp.up_proj"]  # 需要应用LoRA的模块
        )
        # 将LoRA配置应用到模型
        lora_model = get_peft_model(model, lora_config)
        return lora_model
    
    def _get_data(self, flag):
        print(flag)
        data_set, data_loader = DataProvider(self.args, flag)
        return data_set, data_loader
    def _select_criterion(self):
        criterion = nn.NLLLoss()
        return criterion
    def vali(self, vali_data_loader):
        vali_mid_loss = []
        vali_left_loss = []
        vali_right_loss = []
        vali_lt_loss = []
        self.model.eval()
        with torch.no_grad():
            for data in vali_data_loader:
                vali_type_path, vali_link_path, _ , _ , vali_mask_mid, _ , vali_mask_three = data
                #mid mask: tensor
                vali_mid_label, vali_mid_log_p = self.model.random_mask_link_mid(vali_type_path, vali_link_path, vali_mask_mid)
                vali_mid_loss_i = self.criterion(vali_mid_log_p, vali_mid_label.long())
                vali_mid_loss.append(vali_mid_loss_i.item())
                #left mask: tensor
                vali_left_label, vali_left_log_p = self.model.random_mask_link_left(vali_type_path, vali_link_path, vali_mask_mid)
                vali_left_loss_i = self.criterion(vali_left_log_p, vali_left_label.long())
                vali_left_loss.append(vali_left_loss_i.item())
                #right mask: tensor
                vali_right_label, vali_right_log_p = self.model.random_mask_link_right(vali_type_path, vali_link_path, vali_mask_mid)
                vali_right_loss_i = self.criterion(vali_right_log_p, vali_right_label.long())
                vali_right_loss.append(vali_right_loss_i.item())
                #last_three: tuple
                vali_lt_label, _ , vali_lt_log_p = self.model.random_mask_last_three(vali_type_path, vali_link_path, vali_mask_three)
                vali_lt_loss_i = self.criterion(vali_lt_log_p[0], vali_lt_label[:, 0].long()) + \
                                    self.criterion(vali_lt_log_p[1], vali_lt_label[:, 1].long()) + \
                                    self.criterion(vali_lt_log_p[2], vali_lt_label[:, 2].long())
                vali_lt_loss.append(vali_lt_loss_i.item())
        
        vali_left_loss_epoch = np.average(vali_left_loss)
        vali_mid_loss_epoch = np.average(vali_mid_loss)
        vali_right_loss_epoch = np.average(vali_right_loss)
        vali_lt_loss_epoch = np.average(vali_lt_loss)

        return np.sum(vali_left_loss_epoch + vali_mid_loss_epoch + vali_right_loss_epoch + vali_lt_loss_epoch), \
            vali_mid_loss_epoch, vali_left_loss_epoch, vali_right_loss_epoch, vali_lt_loss_epoch

    def train(self, setting, logging):
        _ , train_loader = self._get_data(flag='train')
        _ , vali_loader = self._get_data(flag='val')
        _ , test_loader = self._get_data(flag='test')
        train_batch_num = len(train_loader)
        
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints', setting)
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=10, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        #train results
        train_loss = []
        train_mid_loss = []
        train_left_loss = []
        train_right_loss = []
        train_lt_loss = []

        #vali results
        vali_loss = []
        vali_mid_loss = []
        vali_left_loss = []
        vali_right_loss = []
        vali_lt_loss = []

        #test results
        test_loss = []
        test_mid_loss = []
        test_left_loss = []
        test_right_loss = []
        test_lt_loss = []

        #iter results
        iter_loss = []
        iter_mid_loss = []
        iter_left_loss = []
        iter_right_loss = []
        iter_lt_loss = []

        train_batch_num = len(train_loader)
        iter_count = 0

        for epoch in range(self.args.train_epochs):
            epoch_start = time.time()
            self.model.train()
            train_mid_loss_epoch = 0
            train_left_loss_epoch = 0
            train_right_loss_epoch = 0
            train_lt_loss_epoch = 0
            for data in train_loader:
                iter_count += 1
                train_type_path, train_link_path, _ , _ , train_mask_mid, _ , train_mask_three = data
                #mid mask: tensor
                train_mid_label, train_mid_log_p = self.model.random_mask_link_mid(train_type_path, train_link_path, train_mask_mid)
                train_mid_loss_i = self.criterion(train_mid_log_p, train_mid_label.long())
                train_mid_loss_epoch += train_mid_loss_i.item()
                iter_mid_loss.append(train_mid_loss_i.item())
                #left mask: tensor
                train_left_label, train_left_log_p = self.model.random_mask_link_left(train_type_path, train_link_path, train_mask_mid)
                train_left_loss_i = self.criterion(train_left_log_p, train_left_label.long())
                train_left_loss_epoch += train_left_loss_i.item()
                iter_left_loss.append(train_left_loss_i.item())
                #right mask: tensor
                train_right_label, train_right_log_p = self.model.random_mask_link_right(train_type_path, train_link_path, train_mask_mid)
                train_right_loss_i = self.criterion(train_right_log_p, train_right_label.long())
                train_right_loss_epoch += train_right_loss_i.item()
                iter_right_loss.append(train_right_loss_i.item())
                #last_three: tuple
                train_lt_label, _ , train_lt_log_p = self.model.random_mask_last_three(train_type_path, train_link_path, train_mask_three)
                train_lt_loss_i = self.criterion(train_lt_log_p[0], train_lt_label[:, 0].long()) + \
                                    self.criterion(train_lt_log_p[1], train_lt_label[:, 1].long()) + \
                                    self.criterion(train_lt_log_p[2], train_lt_label[:, 2].long())
                train_lt_loss_epoch += train_lt_loss_i.item()
                iter_lt_loss.append(train_lt_loss_i.item())
                loss = train_mid_loss_i + train_left_loss_i + train_right_loss_i + train_lt_loss_i
                iter_loss.append(loss.item())
                self.model_optim.zero_grad()
                loss.backward()
                self.model_optim.step()
                print("\t train iters: {0}, epoch: {1} | loss: {2:.7f}".format(iter_count , epoch + 1, loss.item()))  

            train_mid_loss_epoch /= train_batch_num
            train_left_loss_epoch /= train_batch_num
            train_right_loss_epoch /= train_batch_num
            train_lt_loss_epoch /= train_batch_num
            train_loss_epoch = train_mid_loss_epoch + train_left_loss_epoch + train_right_loss_epoch + train_lt_loss_epoch

            train_loss.append(train_loss_epoch)
            train_mid_loss.append(train_mid_loss_epoch)
            train_left_loss.append(train_left_loss_epoch)
            train_right_loss.append(train_right_loss_epoch)
            train_lt_loss.append(train_lt_loss_epoch)
            
            print('---------- starting vali ----------')
            vali_loss_epoch, vali_mid_loss_epoch, vali_left_loss_epoch, vali_right_loss_epoch, vali_lt_loss_epoch = self.vali(vali_loader)
            vali_loss.append(vali_loss_epoch)
            vali_mid_loss.append(vali_mid_loss_epoch)
            vali_left_loss.append(vali_left_loss_epoch)
            vali_right_loss.append(vali_right_loss_epoch)
            vali_lt_loss.append(vali_lt_loss_epoch)

            print('---------- starting test ----------')
            test_loss_epoch, test_mid_loss_epoch, test_left_loss_epoch, test_right_loss_epoch, test_lt_loss_epoch = self.vali(test_loader)
            test_loss.append(test_loss_epoch)
            test_mid_loss.append(test_mid_loss_epoch)
            test_left_loss.append(test_left_loss_epoch)
            test_right_loss.append(test_right_loss_epoch)
            test_lt_loss.append(test_lt_loss_epoch)
            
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
        train_results = []
        train_results.append(train_loss)
        train_results.append(train_mid_loss)
        train_results.append(train_left_loss)
        train_results.append(train_right_loss)
        train_results.append(train_lt_loss)
        np.save(save_path+'train_results.npy',train_results)
        
        vali_results = []
        vali_results.append(vali_loss)
        vali_results.append(vali_mid_loss)
        vali_results.append(vali_left_loss)
        vali_results.append(vali_right_loss)
        vali_results.append(vali_lt_loss)
        np.save(save_path+'vali_results.npy',vali_results)

        test_results = []
        test_results.append(test_loss)
        test_results.append(test_mid_loss)
        test_results.append(test_left_loss)
        test_results.append(test_right_loss)
        test_results.append(test_lt_loss)
        np.save(save_path+'test_results.npy',test_results)

        np.save(save_path+'iter_loss.npy',iter_loss)
        np.save(save_path+'iter_mid_loss.npy',iter_mid_loss)
        np.save(save_path+'iter_left_loss.npy',iter_left_loss)
        np.save(save_path+'iter_right_loss.npy',iter_right_loss)
        np.save(save_path+'iter_lt_loss.npy',iter_lt_loss)


        best_model_path = path + f'/{self.args.model}_checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        if not os.path.exists(f'./params/{self.args.model}'):
            os.makedirs(f'./params/{self.args.model}')
        torch.save(self.model,f'./params/{self.args.model}/' + setting + '.pth')
        return self.model

    def test(self, setting):
        _ , test_loader = self._get_data(flag='test')
        _ , train_loader = self._get_data(flag='train')
        path = os.path.join(f'./experiments/{self.args.model}/checkpoints',setting)
        print('loading model')
        self.model.load_state_dict(torch.load(os.path.join(path, f'{self.args.model}_checkpoint.pth')),strict = True)
        
        best_model_train_loss = []
        best_model_test_loss = []
        best_model_train_mid_loss = []
        best_model_test_mid_loss = []
        best_model_train_left_loss = []
        best_model_test_left_loss = []
        best_model_train_right_loss = []
        best_model_test_right_loss = []
        best_model_train_lt_loss = []
        best_model_test_lt_loss = []

        folder_path = f'./experiments/{self.args.model}/results/' + setting + '/' + 'test/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        self.model.eval()
        
        print('----------starting testing test data----------')
        with torch.no_grad():
            for data in test_loader:
                test_type_path, test_link_path, _ , _ , test_mask_mid, _ , test_mask_three = data
                #mid mask: tensor
                test_mid_label, test_mid_log_p = self.model.random_mask_link_mid(test_type_path, test_link_path, test_mask_mid)
                test_mid_loss_i = self.criterion(test_mid_log_p, test_mid_label.long())
                #left mask: tensor
                test_left_label, test_left_log_p = self.model.random_mask_link_left(test_type_path, test_link_path, test_mask_mid)
                test_left_loss_i = self.criterion(test_left_log_p, test_left_label.long())
                #right mask: tensor
                test_right_label, test_right_log_p = self.model.random_mask_link_right(test_type_path, test_link_path, test_mask_mid)
                test_right_loss_i = self.criterion(test_right_log_p, test_right_label.long())
                #last_three: tuple
                test_lt_label, _ , test_lt_log_p = self.model.random_mask_last_three(test_type_path, test_link_path, test_mask_three)
                test_lt_loss_i = self.criterion(test_lt_log_p[0], test_lt_label[:, 0].long()) + \
                                    self.criterion(test_lt_log_p[1], test_lt_label[:, 1].long()) + \
                                    self.criterion(test_lt_log_p[2], test_lt_label[:, 2].long()) 
                loss = test_mid_loss_i + test_left_loss_i + test_right_loss_i + test_lt_loss_i

                
                best_model_test_loss.append(loss.item())
                best_model_test_mid_loss.append(test_mid_loss_i.item())
                best_model_test_left_loss.append(test_left_loss_i.item())
                best_model_test_right_loss.append(test_right_loss_i.item())
                best_model_test_lt_loss.append(test_lt_loss_i.item())
        #loading results
        best_model_test_results = []
        best_model_test_results.append(best_model_test_loss)
        best_model_test_results.append(best_model_test_mid_loss)
        best_model_test_results.append(best_model_test_left_loss)
        best_model_test_results.append(best_model_test_right_loss)
        best_model_test_results.append(best_model_test_lt_loss)
        np.save(folder_path + 'best_model_test_results.npy',best_model_test_results)
        return




