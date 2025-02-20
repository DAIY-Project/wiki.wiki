# Deploy

```
python deploy.py \
    --training_config ./ckpt/example/config.yaml \
    --ckpt_path ./ckpt/example/epoch_029.pth.tar \
    --data_dir ./data/example \
    --save_dir ./data/example \
    --subset_path data/example/example_subset.json \
    --device cuda:0
    --batch_size 2
```