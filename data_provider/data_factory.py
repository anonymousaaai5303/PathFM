from data_provider.data_set import Pretrain_DataSet, MaskTaskDataSet, MultiTaskDataSet, PR_Dataset
from torch.utils.data import DataLoader
from utils.tools import pretrain_collate_fn1, ttl_collate_fn, pathllm_collate_fn, pretrain_collate_fn2, pr_collate_fn
from torch.utils.data.dataloader import default_collate
data_dict = {
    'PathFMPretrainOne': MaskTaskDataSet,
    'PathFMPretrainTwo': MultiTaskDataSet,
    'PathFMTTE': MultiTaskDataSet,
    'PathFMTSE': MultiTaskDataSet,
    'PathFMPSC': MultiTaskDataSet,
    'PathFMPR': PR_Dataset,
    'PathLLMTTE': MultiTaskDataSet,
    'PathLLMTSE': MultiTaskDataSet,
    'PathLLMPSC': MultiTaskDataSet,
    'LightPathTTE': MultiTaskDataSet,
    'LightPathTSE': MultiTaskDataSet,
    'LightPathPSC': MultiTaskDataSet,
    'STARTTTE': MultiTaskDataSet,
    'STARTTSE': MultiTaskDataSet,
    'STARTPSC': MultiTaskDataSet,
    'HMTRLTTE': MultiTaskDataSet,
    'HMTRLTSE': MultiTaskDataSet,
    'HMTRLPSC': MultiTaskDataSet,
    'PathRankTTE': MultiTaskDataSet,
    'PathRankTSE': MultiTaskDataSet,
    'PathRankPSC': MultiTaskDataSet,
    'TrembrTTE': MultiTaskDataSet,
    'TrembrTSE': MultiTaskDataSet,
    'TrembrPSC': MultiTaskDataSet,
    'ToastTTE': MultiTaskDataSet,
    'ToastTSE': MultiTaskDataSet,
    'PIMTSE': MultiTaskDataSet,
    'Node2vecTSE': MultiTaskDataSet,
}

collate_fn_dict = {
    'PathFMPretrainOne': pretrain_collate_fn1,
    'PathFMPretrainTwo': pretrain_collate_fn2,
    'PathFMTTE': pretrain_collate_fn2,
    'PathFMTSE': pretrain_collate_fn2,
    'PathFMPSC': pretrain_collate_fn2,
    'PathFMPR': pr_collate_fn,
    'PathLLMTTE': pretrain_collate_fn2,
    'PathLLMTSE': pretrain_collate_fn2,
    'PathLLMPSC': pretrain_collate_fn2,
    'LightPathTTE': default_collate,
    'LightPathTSE': default_collate,
    'LightPathPSC': default_collate,
    'STARTTTE': pretrain_collate_fn2,
    'STARTTSE': pretrain_collate_fn2,
    'STARTPSC': pretrain_collate_fn2,
    'HMTRLTTE': pretrain_collate_fn2,
    'HMTRLTSE': pretrain_collate_fn2,
    'HMTRLPSC': pretrain_collate_fn2,
    'PathRankTTE': pretrain_collate_fn2,
    'PathRankTSE': pretrain_collate_fn2,
    'PathRankPSC': pretrain_collate_fn2,
    'TrembrTTE': pretrain_collate_fn2,
    'TrembrTSE': pretrain_collate_fn2,
    'TrembrPSC': pretrain_collate_fn2,
    'ToastTTE': pretrain_collate_fn2,
    'ToastTSE': pretrain_collate_fn2,
    'PIMTSE': pretrain_collate_fn2,
    'Node2vecTSE': pretrain_collate_fn2,
}

'''
8:1:1划分数据集
'''
def DataProvider(args, flag):
    DataSet = data_dict[args.model]
    if flag == 'test':
        shuffle_flag = False
    else:
        shuffle_flag = True
    batch_size = args.batch_size
    data_set = DataSet(args,flag)
    print(f"{flag} dataset size: {len(data_set)}")
    my_collate_fn = collate_fn_dict[args.model]
    data_loader = DataLoader(
        data_set,
        batch_size = batch_size,
        shuffle = shuffle_flag,
        collate_fn = my_collate_fn,
        drop_last=True
    )
    return data_set, data_loader
