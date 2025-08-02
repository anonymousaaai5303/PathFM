import argparse
import os


parser = argparse.ArgumentParser(description='PathFM')
parser.add_argument('--data_path',type=str)
parser.add_argument('--model',type=str,default="PathFM")
parser.add_argument('--out_dim',type=int,default=3072, help='the dimension of model output')
parser.add_argument('--max_len', type=int, default=143)
parser.add_argument('--batch_size',type=int,default=4)
parser.add_argument('--adapter_dim',type=int,default=128)
parser.add_argument('--learning_rate',type=float,default=0.001)
parser.add_argument('--train_epochs',type=int)
parser.add_argument('--lradj',type=str,default='type1')
parser.add_argument('--data_name',type=str, help='the name of data')
parser.add_argument('--cityName',type=str, help='the name of data')
parser.add_argument('--padTokenId',type=int, default=190374)
parser.add_argument('--maskTokenId',type=int, default=190375)
parser.add_argument('--vocab_size',type=int, default=190376)
parser.add_argument('--crossingNum',type=int, default=37250)
parser.add_argument('--cityCrossingNum',type=int)
parser.add_argument('--cityRoadNum',type=int)
parser.add_argument('--roadNum',type=int, default=24868)
parser.add_argument('--old_vocab_size',type=int, default=128256)
parser.add_argument('--phase',type=int, default=2)
parser.add_argument('--num_heads',type=int, default=1)
parser.add_argument('--llm_dir',type=str, default="/root/workspace/PathFM/Llama-3.2-1B-expanded_add_19")
parser.add_argument('--pretrained_model_path', type=str, default=None)
parser.add_argument('--pretrained_PhaseTwo_path', type=str, default=None)
parser.add_argument('--info', type=str, default=None)
parser.add_argument('--mon_day', type=str, default=None)
parser.add_argument('--min_sec', type=str, default=None)
parser.add_argument('--cuda_device', type=str, default=None)
parser.add_argument('--dynamic_merge', type=bool, default=True)
args = parser.parse_args()

print('Args in experiment:')
print(args)

os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_device

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# os.environ["TORCH_USE_CUDA_DSA"] = "1"

print(f"当前进程PID: {os.getpid()}")
import torch
from exp import exp_pretrain2, exp_pretrainPhase2
import time
import logging

fix_seed = 2025
torch.manual_seed(fix_seed)
torch.set_default_dtype(torch.float32)



Exp_dict = {
            
            'PathFMPretrainTwo': exp_pretrainPhase2.Exp_PathFMPretrainTwo
            
        }
Exp = Exp_dict[args.model]

exp = Exp(args)  # set experiments

#几月几日+几点几分+数据名+batch_size: 0318_2034_xian_8
# mon_day = "0619"
# min_sec = '1900'
info = f'info_phase2_{args.cityName}_{args.info}'  #info根据需要替换成相关实验信息
setting = '{}_{}_{}_bts{}_{}'.format(
        args.mon_day,
        args.min_sec,
        args.data_name,
        args.batch_size,
        info
)
log_path = './logs/' + args.data_name + '/' + args.model
if not os.path.exists(log_path):
                os.makedirs(log_path)
logging.basicConfig(filename='./logs/' + args.data_name + '/' + args.model  + '/' + setting + '_execution.log', level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

print(setting)

print('>>>>>>>>>>>>>> start training >>>>>>>>>>>>>>')
st_time = time.time()
exp.train(setting, logging)
# logging.info(f'the cost of training {args.train_epochs} epochs: {train_time-time.time():.3f}秒.')

print('>>>>>>>>>>>>>> start testing >>>>>>>>>>>>>>')

exp.test(setting)
# logging.info(f'the cost of testing: {test_time-time.time():.3f}秒.')
torch.cuda.empty_cache()
print(time.time() - st_time)
