# Training

The second step in the DAIY pipeline is training the inference model. The default model used for this step is the [TriDet](https://github.com/dingfengshi/tridetplus/tree/main) model. 

For more information on how to load the features, see [data](https://).

**Training Parameters**

| Name | Type | Default | Description |
| -------- | -------- | -------- | -------- |
| model_config_path     | *path*     | None     | Path to the yaml file containing the model information. |
| dataset_config_path     | *path*     | None     | Path to the yaml file containing the dataset information. |
| save_dir     | *dir*     | None     | Path of the directory where the checkpoints will be saved in. |
| data_dir     | *dir*     | None     | Path of the directory containing the training features. |
| validation_step     | *int*     | None     | Number of epochs between validating. |
| ckpt_freq     | *int*     | None     | Number of epochs between checkpointing. |
| device     | *string*     | None     | Cuda device to run the training on. For now, it is only possible to run it on one device at a time. |

```
python train.py \
    --model_config ./configs/model/base_model.yaml \
    --dataset_config ./configs/dataset/base_data.yaml \
    --save_dir ./ckpt/example/ \
    --data_dir ./data/example/ \
    --validation_step 5 \
    --ckpt_freq 10 \
    --device cuda:0
```

**Architecture Details**

[TO FIX]