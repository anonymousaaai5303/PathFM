from torch.utils.data import Dataset
import os
import numpy as np
import torch

class MultiTaskDataSet(Dataset):
    def __init__(self,args,flag):
        """
        label: 重点预测标签
        sim: 0或1 表示是否相似
        """
        path1, num1, time, speed, pathpep, label, path21, num21, path22, num22,  sim = self.getData(args)
        self.path_num = int(len(path1) )
        # self.path_num = 400

        #split the Data in 8:1:1

        self.flag = flag
        self.train_indices, self.val_indices, self.test_indices = self.split_dataset(self.path_num)
        
        #train dataset
        self.train_path1 = path1[self.train_indices]
        self.train_num1 = num1[self.train_indices]
        self.train_time = time[self.train_indices]
        self.train_speed = speed[self.train_indices]
        self.train_pathpep = pathpep[self.train_indices]
        self.train_label = label[self.train_indices]
        self.train_path21 = path21[self.train_indices]
        self.train_num21 = num21[self.train_indices]
        self.train_path22 = path22[self.train_indices]
        self.train_num22 = num22[self.train_indices]
        self.train_sim = sim[self.train_indices]
        



        #valid dataset
        self.val_path1 = path1[self.val_indices]
        self.val_num1 = num1[self.val_indices]
        self.val_time = time[self.val_indices]
        self.val_speed = speed[self.val_indices]
        self.val_pathpep = pathpep[self.val_indices]
        self.val_label = label[self.val_indices]
        self.val_path21 = path21[self.val_indices]
        self.val_num21 = num21[self.val_indices]
        self.val_path22 = path22[self.val_indices]
        self.val_num22 = num22[self.val_indices]
        self.val_sim = sim[self.val_indices]

        #test dataset
        self.test_path1 = path1[self.test_indices]
        self.test_num1 = num1[self.test_indices]
        self.test_time = time[self.test_indices]
        self.test_speed = speed[self.test_indices]
        self.test_pathpep = pathpep[self.test_indices]
        self.test_label = label[self.test_indices]
        self.test_path21 = path21[self.test_indices]
        self.test_num21 = num21[self.test_indices]
        self.test_path22 = path22[self.test_indices]
        self.test_num22 = num22[self.test_indices]
        self.test_sim = sim[self.test_indices]

    
    def __getitem__(self, index):
        if self.flag == 'train':
            return self.train_path1[index], \
                self.train_num1[index], \
                self.train_time[index], \
                self.train_speed[index], \
                self.train_pathpep[index], \
                self.train_label[index], \
                self.train_path21[index], \
                self.train_num21[index], \
                self.train_path22[index], \
                self.train_num22[index], \
                self.train_sim[index]
                
        elif self.flag == 'val':
            return self.val_path1[index], \
                self.val_num1[index], \
                self.val_time[index], \
                self.val_speed[index], \
                self.val_pathpep[index], \
                self.val_label[index], \
                self.val_path21[index], \
                self.val_num21[index], \
                self.val_path22[index], \
                self.val_num22[index], \
                self.val_sim[index]
        else:
            return self.test_path1[index], \
                self.test_num1[index], \
                self.test_time[index], \
                self.test_speed[index], \
                self.test_pathpep[index], \
                self.test_label[index], \
                self.test_path21[index], \
                self.test_num21[index], \
                self.test_path22[index], \
                self.test_num22[index], \
                self.test_sim[index]
    def __len__(self):
        if self.flag == 'train':
            return len(self.train_path1)
        elif self.flag == 'val':
            return len(self.val_path1)
        else:
            return len(self.test_path1)
        
    def getData(self,args):

        if 'PathFM' in args.model:
            path1 = np.load(os.path.join(args.data_path, f'path_2_path1_id_300_{args.cityName}.npy'), allow_pickle=True)
            num1 = np.load(os.path.join(args.data_path, f'path_2_num1_300_{args.cityName}.npy'))
            pathpep = np.load(os.path.join(args.data_path, f'path_2_pathpep_id_300_{args.cityName}.npy'), allow_pickle=True)
            path21 = np.load(os.path.join(args.data_path, f'path_2_path21_id_300_{args.cityName}.npy'), allow_pickle=True)
            num21 = np.load(os.path.join(args.data_path, f'path_2_num21_300_{args.cityName}.npy'))
            path22 = np.load(os.path.join(args.data_path, f'path_2_path22_id_300_{args.cityName}.npy'), allow_pickle=True)
            num22 = np.load(os.path.join(args.data_path, f'path_2_num22_300_{args.cityName}.npy'))

        else:
            path1 = np.load(os.path.join(args.data_path, f'path_2_oldpath1_id_300_{args.cityName}.npy'), allow_pickle=True)
            num1 = np.load(os.path.join(args.data_path, f'path_2_oldnum1_300_{args.cityName}.npy'))
            pathpep = np.load(os.path.join(args.data_path, f'path_2_pathpep_id_300_{args.cityName}.npy'), allow_pickle=True)
            path21 = np.load(os.path.join(args.data_path, f'path_2_oldpath21_id_300_{args.cityName}.npy'), allow_pickle=True)
            num21 = np.load(os.path.join(args.data_path, f'path_2_oldnum21_300_{args.cityName}.npy'))
            path22 = np.load(os.path.join(args.data_path, f'path_2_oldpath22_id_300_{args.cityName}.npy'), allow_pickle=True)
            num22 = np.load(os.path.join(args.data_path, f'path_2_oldnum22_300_{args.cityName}.npy'))

        path1 = torch.IntTensor(path1).cuda()
        num1 = torch.IntTensor(num1).cuda()
        pathpep = torch.IntTensor(pathpep).cuda()
        path21 = torch.IntTensor(path21).cuda()
        num21 = torch.IntTensor(num21).cuda()
        path22 = torch.IntTensor(path22).cuda()
        num22 = torch.IntTensor(num22).cuda()

        time = np.load(os.path.join(args.data_path, f'path_2_time_300_{args.cityName}.npy')) / 60
        time = torch.tensor(time, dtype=torch.float32).cuda() 

        speed = np.load(os.path.join(args.data_path, f'path_2_speed_300_{args.cityName}.npy'))
        speed = torch.tensor(speed, dtype=torch.float32).cuda() 

            

        label = np.load(os.path.join(args.data_path, f'path_2_label_300_{args.cityName}.npy'))
        label = torch.LongTensor(label).cuda()

        

        sim = np.load(os.path.join(args.data_path, f'path_2_sim_300_{args.cityName}.npy'))
        sim = torch.IntTensor(sim).cuda()
        return path1, num1, time, speed, pathpep, label, path21, num21, path22, num22 , sim

    def split_dataset(self, data_size):

        indices = torch.randperm(data_size)

        train_size = int(data_size * 0.8)
        val_size = int(data_size * 0.1)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        return train_indices, val_indices, test_indices

class MaskTaskDataSet(Dataset):
    def __init__(self,args,flag):
        path, label, path_len = self.getData(args)
        self.path_num = len(path)
        # self.path_num = 20
        #split the Data in 8:1:1
        self.flag = flag
        self.train_indices, self.val_indices, self.test_indices = self.split_dataset(self.path_num)
        
        #train dataset
        self.train_path = path[self.train_indices]
        self.train_label = label[self.train_indices]
        self.train_path_len = path_len[self.train_indices]


        #valid dataset
        self.val_path = path[self.val_indices]
        self.val_label = label[self.val_indices]
        self.val_path_len = path_len[self.val_indices]

        #test dataset
        self.test_path = path[self.test_indices]
        self.test_label = label[self.test_indices]    
        self.test_path_len = path_len[self.test_indices]

    #order: type_path, link_path, type_path_len, mask_input, mask_mid, mask_num, mask_three
    def __getitem__(self, index):
        if self.flag == 'train':
            return self.train_path[index], \
                self.train_label[index], \
                self.train_path_len[index]
                
        elif self.flag == 'val':
            return self.val_path[index], \
                self.val_label[index], \
                self.val_path_len[index]
        else:
            return self.test_path[index], \
                self.test_label[index], \
                self.test_path_len[index]
    def __len__(self):
        if self.flag == 'train':
            return len(self.train_path)
        elif self.flag == 'val':
            return len(self.val_path)
        else:
            return len(self.test_path)
        
    def getData(self,args):

        path = np.load(os.path.join(args.data_path, f'path_1_masked_300_{args.cityName}.npy'), allow_pickle=True)
        path = torch.IntTensor(path).cuda()

        label = np.load(os.path.join(args.data_path, f'path_1_labels_300_{args.cityName}.npy'))
        label = torch.LongTensor(label).cuda()

        path_len = np.load(os.path.join(args.data_path, f'path_1_num_300_{args.cityName}.npy'))
        path_len = torch.IntTensor(path_len).cuda()
        return path, label, path_len
    def split_dataset(self, data_size):

        indices = torch.randperm(data_size)

        train_size = int(data_size * 0.8)
        val_size = int(data_size * 0.1)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        return train_indices, val_indices, test_indices



'''
返回的数据
type_path, link_path, type_path_len, mask_input, mask_mid, mask_num, mask_three
'''
class Pretrain_DataSet(Dataset):
    def __init__(self,args,flag):
        type_path, link_path, type_path_len, mask_input, mask_mid, mask_num, mask_three = self.getData(args)
        self.path_num = len(type_path_len)
        # self.path_num = 100
        #split the Data in 8:1:1
        self.flag = flag
        self.train_indices, self.val_indices, self.test_indices = self.split_dataset(self.path_num)
        
        #train dataset
        self.train_type_path = type_path[self.train_indices]
        self.train_link_path = link_path[self.train_indices]
        self.train_type_path_len = type_path_len[self.train_indices]
        self.train_mask_input = mask_input[self.train_indices]
        self.train_mask_mid = mask_mid[self.train_indices]
        self.train_mask_num = mask_num[self.train_indices]
        self.train_mask_three = mask_three[self.train_indices]

        #valid dataset
        self.val_type_path = type_path[self.val_indices]
        self.val_link_path = link_path[self.val_indices]
        self.val_type_path_len = type_path_len[self.val_indices]
        self.val_mask_input = mask_input[self.val_indices]
        self.val_mask_mid = mask_mid[self.val_indices]
        self.val_mask_num = mask_num[self.val_indices]
        self.val_mask_three = mask_three[self.val_indices]

        #test dataset
        self.test_type_path = type_path[self.test_indices]
        self.test_link_path = link_path[self.test_indices]
        self.test_type_path_len = type_path_len[self.test_indices]
        self.test_mask_input = mask_input[self.test_indices]
        self.test_mask_mid = mask_mid[self.test_indices]
        self.test_mask_num = mask_num[self.test_indices]
        self.test_mask_three = mask_three[self.test_indices]

    #order: type_path, link_path, type_path_len, mask_input, mask_mid, mask_num, mask_three
    def __getitem__(self, index):
        if self.flag == 'train':
            return self.train_type_path[index], \
                self.train_link_path[index], \
                self.train_type_path_len[index], \
                self.train_mask_input[index], \
                self.train_mask_mid[index], \
                self.train_mask_num[index], \
                self.train_mask_three[index]
        elif self.flag == 'val':
            return self.val_type_path[index], \
                self.val_link_path[index], \
                self.val_type_path_len[index], \
                self.val_mask_input[index], \
                self.val_mask_mid[index], \
                self.val_mask_num[index], \
                self.val_mask_three[index]
        else:
            return self.test_type_path[index], \
                self.test_link_path[index], \
                self.test_type_path_len[index], \
                self.test_mask_input[index], \
                self.test_mask_mid[index], \
                self.test_mask_num[index], \
                self.test_mask_three[index]
        
    def __len__(self):
        if self.flag == 'train':
            return len(self.train_type_path_len)
        elif self.flag == 'val':
            return len(self.val_type_path_len)
        else:
            return len(self.test_type_path_len)
        
    def getData(self,args):
        '''
        type_path
        description: type token ids sequences
        size: (n,max_len)
        '''
        type_path = np.load(os.path.join(args.data_path, 'type_path_ids.npy'), allow_pickle=True)
        type_path = torch.IntTensor(type_path).cuda()

        '''
        link_path
        description: link token ids sequences
        size: (n,max_len)
        '''
        link_path = np.load(os.path.join(args.data_path, 'link_path_ids.npy'))
        link_path = torch.IntTensor(link_path).cuda()

        '''
        type_path_len
        description: the length of each type path 
        size: (n,)
        '''
        type_path_len = np.load(os.path.join(args.data_path, 'row_num_remove_10_xian.npy'))
        type_path_len = torch.IntTensor(type_path_len).cuda()

        '''
        mask_input
        description: value = 0 if the token is PAD else 1
        size: (n,max_len)
        '''
        mask_input = np.load(os.path.join(args.data_path, 'mask_input.npy'))
        mask_input = torch.IntTensor(mask_input).cuda()

        '''
        mask_mid
        description: the position index of masked token on a path
        size: (n,max_num)
        '''
        mask_mid = np.load(os.path.join(args.data_path, 'mask_mid.npy'))
        mask_mid = torch.IntTensor(mask_mid).cuda()

        '''
        mask_num
        description: 
        size: (n,)
        '''
        mask_num = np.load(os.path.join(args.data_path, 'mask_num.npy'))
        mask_num = torch.IntTensor(mask_num).cuda()
        
        '''
        mask_three
        description: the position index of last three type tokens across each path
        size: (n, 3)
        '''
        mask_three = np.load(os.path.join(args.data_path, 'mask_three.npy'))
        mask_three = torch.IntTensor(mask_three).cuda()

        return type_path, link_path, type_path_len, mask_input, mask_mid, mask_num, mask_three
    
    #split dataset into training, validation, and test sets in 8:1:1
    def split_dataset(self, data_size):

        indices = torch.randperm(data_size)

        train_size = int(data_size * 0.8)
        val_size = int(data_size * 0.1)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        return train_indices, val_indices, test_indices

class PR_Dataset(Dataset):
    def __init__(self, args, flag) :
        rank_score = np.load(os.path.join(args.data_path, f'rank_score_{args.cityName}.npy'))
        rank_score = torch.tensor(rank_score).float().cuda()
        #data_road = data_dep[:,:-1]
        data_road = np.load(os.path.join(args.data_path,f'path_rank_id_{args.cityName}.npy'))
        data_road = torch.tensor(data_road).cuda()
        #row_num = data_dep[:,-1]
        row_num = np.load(os.path.join(args.data_path,f'path_rank_newnum_{args.cityName}.npy'))
        row_num = torch.tensor(row_num).cuda()
        #id
        # id = np.load(os.path.join(args.data_path,'id_rank.npy'))
        # id = torch.tensor(id_rank).cuda()

        self.trip_num = len(row_num) 
        # sort_index_train = np.load(os.path.join(args.data_path,'sort_index_train_pr.npy'))
        #8:1:1
        train_line = int(self.trip_num*0.8)
        val_line = int(self.trip_num*0.9)
        
        
        self.flag = flag
        self.train_data_road = data_road[0:train_line]
        # self.train_data_road = self.train_data_road[sort_index_train]
        # self.train_data_road = torch.cat([self.train_data_road,self.train_data_road[10000:]],dim=0)
        # self.train_data_road = torch.cat([self.train_data_road,torch.flip(self.train_data_road,dims=[0])],dim=0)

        self.train_score = rank_score[0:train_line]
        # self.train_score = self.train_score[sort_index_train]
        # self.train_score = torch.cat([self.train_score,self.train_score[10000:]],dim=0)
        # self.train_score = torch.cat([self.train_score,torch.flip(self.train_score,dims=[0])],dim=0)

        self.train_row_num = row_num[0:train_line]
        # self.train_row_num = self.train_row_num[sort_index_train]
        # self.train_row_num = torch.cat([self.train_row_num,self.train_row_num[10000:]],dim=0)
        # self.train_row_num = torch.cat([self.train_row_num,torch.flip(self.train_row_num,dims=[0])],dim=0)
        

    
        self.val_data_road = data_road[train_line:val_line]
        self.val_score = rank_score[train_line:val_line]
        self.val_row_num = row_num[train_line:val_line]
        # self.val_id = id[train_line:val_line]

        self.test_data_road = data_road[val_line:self.trip_num]
        self.test_score = rank_score[val_line:self.trip_num]
        self.test_row_num = row_num[val_line:self.trip_num]
        # self.test_id = id[val_line:]
    def __getitem__(self, index):
        if self.flag == "train":
            return self.train_data_road[index],self.train_score[index],self.train_row_num[index]
        elif self.flag == "val":
            return self.val_data_road[index],self.val_score[index],self.val_row_num[index]
        else:
            return self.test_data_road[index],self.test_score[index],self.test_row_num[index]
    def __len__(self):
        if self.flag == "train":
            return len(self.train_row_num)
        elif self.flag == "val":
            return len(self.val_row_num)
        else:
            return len(self.test_row_num)