python -u run_tte.py \
  --cuda_device 0 \
  --info 0619_04_zero \
  --mon_day 0619 \
  --min_sec 1900 \
  --data_path ./data_chengdu/ \
  --cityName chengdu \
  --data_name chengdu \
  --model PathFMTTE \
  --tte_initial_path /root/workspace/PathFM/params/PathFMTTE/0606_1900_xian_bts32_info_tte_xian_16.pth \
  --max_len 300 \
  --out_dim 2048 \
  --batch_size 32 \
  --train_epochs 1 \
  --cityCrossingNum 9511 \
  --cityRoadNum 4315

