# Training

The second step in the DAIY pipeline is training the inference model. The default model used for this step is the [TriDet](https://github.com/dingfengshi/tridetplus/tree/main) model. Once the model is trained, the checkpointed weights will be saved accordingly so that the model can be loaded anytime in the future.

The prediction head is trained on the pre-extracted features, for more info see [feature extraction](https://). It is important that for correct training the pre-extracted features and the prediction head are compatible with their parameters: the prediction head expects a certain feature size, frame window size, and step size. For information on how the features are loaded, see [dataloaders]().

The parent class [Trainer]() holds information for a generic training pipeline. The TriDet specific [TridetTrainer]() takes care of adapting the generic trainer for the TriDet pipeline. If a user wants to add their own model, we advise them to create their own child of [Trainer]().

Further configurations are stored in the architecture config file, which we assume will be model-dependent. Here, the args that will not change through runs are stored, such as architecture layout, size, and hyperparameters.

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
| annotations_file     | *file*     | None     |  |
| batch_size     | *int*     | None     |  |

```
python train.py \
    --model_config ./configs/model/base_model.yaml \
    --dataset_config ./configs/dataset/base_data.yaml \
    --save_dir ./ckpt/example/ \
    --data_dir ./data/example/ \
    --annotations_file ./data/thumos/annotations/subset_thumos.json \
    --batch_size 2 \
    --validation_step 5 \
    --ckpt_freq 10 \
    --device cuda:0
```

**Architecture Details**

[TO FIX]