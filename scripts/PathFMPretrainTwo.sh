
python -u run_pretrain_two.py \
  --cuda_device 3 \
  --info 0619_08 \
  --mon_day 0619 \
  --min_sec 1900 \
  --data_path ./data_porto/ \
  --cityName porto \
  --data_name porto \
  --model PathFMPretrainTwo \
  --pretrained_PhaseTwo_path /root/workspace/PathFM/params/PathFMPretrainTwo/0619_1900_danmai_bts4_info_phase2_danmai_0619_08.pth \
  --max_len 300 \
  --out_dim 2048 \
  --batch_size 4 \
  --train_epochs 3 \
  --cityCrossingNum 10667 \
  --cityRoadNum 7097 \
  --dynamic_merge False
  
# python -u run_pretrain_two.py \
#   --cuda_device 3 \
#   --info 0619_08 \
#   --mon_day 0619 \
#   --min_sec 1900 \
#   --data_path ./data_danmai/ \
#   --cityName danmai \
#   --data_name danmai \
#   --model PathFMPretrainTwo \
#   --pretrained_PhaseTwo_path /root/workspace/PathFM/params/PathFMPretrainTwo/0619_1900_chengdu_bts4_info_phase2_chengdu_0619_08.pth \
#   --max_len 300 \
#   --out_dim 2048 \
#   --batch_size 4 \
#   --train_epochs 3 \
#   --cityCrossingNum 12132 \
#   --cityRoadNum 10280 \
#   --dynamic_merge False

# python -u run_pretrain_two.py \
#   --cuda_device 0 \
#   --info 0619_08 \
#   --mon_day 0619 \
#   --min_sec 1900 \
#   --data_path ./data_chengdu/ \
#   --cityName chengdu \
#   --data_name chengdu \
#   --model PathFMPretrainTwo \
#   --pretrained_PhaseTwo_path /root/workspace/PathFM/params/PathFMPretrainTwo/0619_1900_xian_bts4_info_phase2_xian_0619_08.pth \
#   --max_len 169 \
#   --out_dim 2048 \
#   --batch_size 4 \
#   --train_epochs 3 \
#   --cityCrossingNum 9511 \
#   --cityRoadNum 4315


# python -u run_pretrain_two.py \
#   --cuda_device 0 \
#   --info 0619_09 \
#   --mon_day 0619 \
#   --min_sec 1900 \
#   --data_path ./data_xian/ \
#   --cityName xian \
#   --data_name xian \
#   --pretrained_model_path  /root/workspace/PathFM/params/PathFMPretrainOne1B2.pth \
#   --model PathFMPretrainTwo \
#   --out_dim 2048 \
#   --batch_size 4 \
#   --train_epochs 2 \
#   --cityCrossingNum 5052 \
#   --cityRoadNum 3315 \
#   --dynamic_merge True


# python -u run_pretrain_one.py \
#   --data_path ./data_chengdu/ \
#   --cityName chengdu \
#   --data_name chengdu \
#   --model PathFMPretrainOne \
#   --pretrained_model_path /root/workspace/PathFM/experiments/PathFMPretrainOne/checkpoints/0429_1900_xian_bts8_info/PathFMPretrainOne_checkpoint.pth \
#   --max_len 169 \
#   --out_dim 3072 \
#   --batch_size 4 \
#   --train_epochs 5 \
#   --cityCrossingNum 9511 \
#   --cityRoadNum 4315


# python -u run_pretrain_one.py \
#   --data_path ./data_chengdu/ \
#   --cityName chengdu \
#   --data_name chengdu \
#   --model PathFMPretrainTwo \
#   --max_len 169 \
#   --out_dim 3072 \
#   --batch_size 4 \
#   --train_epochs 2 \
#   --cityCrossingNum 9511 \
#   --cityRoadNum 4315


# python -u run_pretrain_one.py \
#   --data_path ./data_danmai/ \
#   --cityName danmai \
#   --data_name danmai \
#   --model PathFMPretrainOne \
#   --max_len 300 \
#   --out_dim 3072 \
#   --batch_size 4 \
#   --train_epochs 2 \
#   --cityCrossingNum 12132 \
#   --cityRoadNum 10280