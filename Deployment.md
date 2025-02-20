# Deployment

```
python eval.py \
    --training_config ./ckpt/example/config.yaml \
    --data_dir ./data/example/ \
    --ckpt_path ./ckpt/example/epoch_029.pth.tar \
    --device cuda:0
    --batch_size 2
```