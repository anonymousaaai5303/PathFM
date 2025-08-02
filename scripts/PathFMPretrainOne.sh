# python -u run_pretrain_one.py \
#   --data_path ./data_porto/ \
#   --cityName porto \
#   --data_name porto \
#   --model PathFMPretrainOne \
#   --max_len 300 \
#   --out_dim 2048 \
#   --batch_size 8 \
#   --train_epochs 2 \
#   --cityCrossingNum 10667 \
#   --cityRoadNum 10667

python -u run_pretrain_one.py \
  --data_path ./data_xian/ \
  --cityName xian \
  --data_name xian \
  --model PathFMPretrainOne \
  --max_len 143 \
  --out_dim 2048 \
  --batch_size 8 \
  --train_epochs 2 \
  --cityCrossingNum 5052 \
  --cityRoadNum 3315

# python -u run_pretrain_one.py \
#   --data_path ./data_chengdu/ \
#   --cityName chengdu \
#   --data_name chengdu \
#   --model PathFMPretrainOne \
#   --pretrained_model_path /root/workspace/PathFM/experiments/PathFMPretrainOne/checkpoints/0429_1900_xian_bts8_info/PathFMPretrainOne_checkpoint.pth \
#   --max_len 169 \
#   --out_dim 2048 \
#   --batch_size 4 \
#   --train_epochs 5 \
#   --cityCrossingNum 9511 \
#   --cityRoadNum 4315


# python -u run_pretrain_one.py \
#   --data_path ./data_chengdu/ \
#   --cityName chengdu \
#   --data_name chengdu \
#   --model PathFMPretrainOne \
#   --max_len 169 \
#   --out_dim 2048 \
#   --batch_size 8 \
#   --train_epochs 2 \
#   --cityCrossingNum 9511 \
#   --cityRoadNum 4315


# python -u run_pretrain_one.py \
#   --data_path ./data_danmai/ \
#   --cityName danmai \
#   --data_name danmai \
#   --model PathFMPretrainOne \
#   --max_len 300 \
#   --out_dim 2048 \
#   --batch_size 8 \
#   --train_epochs 2 \
#   --cityCrossingNum 12132 \
#   --cityRoadNum 10280