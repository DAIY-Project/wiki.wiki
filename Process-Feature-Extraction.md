# Feature Extraction

The first step in the DAIY pipeline is feature extraction, as in preprocessing the video through a vision aware module that returns informative features. The vision module used for this step is the [VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2?tab=readme-ov-file) model. 

This is a large pre-trained model trained through video masking, and we recommend the user to download a checkpoint from their [github repository](https://github.com/OpenGVLab/VideoMAEv2?tab=readme-ov-file). It is possible to train a custom feature extraction module, or finetune VideoMAEv2 for a specific task, given enough compute power. The user will have to carry this out themselves, and integrate it within the DAIY pipeline.

The [Extractor](https://) parent class defines the basic operations every extractor must have, takes care of computing the loading and save urls for the child extractor, and pretty printing. As each extraction module is different, the custom [VideoMAEExtractor](https://) class implements custom functions following the author implementation. The model architecture is defined in [models](https://), and the checkpoint is loaded with [timm](https://). Finally, each video file is preprocessed and fed through VideoMAEv2 to obtain a .npy file. The graph below illustrates the architecture and pipeline.

The baseline VideoMAEv2 model that DAIY comes with is `vit_small_patch16_224` and its [relative checkpoint](https://github.com/OpenGVLab/VideoMAEv2/blob/master/docs/MODEL_ZOO.md) `vit_s_k710_dl_from_giant.pth`. The architecture configuration file must be specified before loading the checkpoint, and for this specific checkpoint it is stored in `./models/architectures/videomae/vit_s_k710_dl_from_giant_config.yaml`. This file contains all the information needed to build the architecture, such as output feature size. The user can also choose how many frames to process at once and the train-deploy pipeline will have to match.

For more information on how to load the video files, see [data](https://).

**Extraction Parameters**:
    
| Name | Type | Default | Description |
| -------- | -------- | -------- | -------- |
| data_dir     | *dir*     | None     | Path of the directory containing the videos to extract features from. |
| subset_path     | *path*     | None     | Path to the json file containing a list of video ids. Extraction will only be run on this subset. |
| save_dir     | *dir*     | None     | Path of the directory to save the extracted features in. |
| ckpt_path     | *path*     | <div style="max-width: 200px; overflow-x: auto; white-space: nowrap; display: block; scrollbar-width: thin;">`./ckpt/videomae/vit_s_k710_dl_from_giant.pth`</div>     | Path to the checkpoint file. |
| arch_config_path     | *path*     |     <div style="max-width: 200px; overflow-x: auto; white-space: nowrap; display: block; scrollbar-width: thin;">`./models/architectures/videomae/vit_s_k710_dl_from_giant_config.yaml`</div>     | Path to the config file for the architecture |
| device     | *string*     | None     | Cuda device to run the extraction on. For now, it is only possible to run it on one device at a time, though you can start multiple jobs on different devices. |

Example extraction on a subset of THUMOS14 with a [VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2/blob/master/docs/MODEL_ZOO.md) pretrained distilled model, checkpoint `vit_s_k710_dl_from_giant.pth`.

```
python extract.py \
    --data_dir ./data/thumos/videos \
    --subset_path data/example/example_subset.json \
    --save_dir ./data/example \
    --ckpt_path ./ckpt/videomae/vit_s_k710_dl_from_giant.pth \
    --arch_config_path ./models/architectures/videomae/vit_s_k710_dl_from_giant_config.yaml \
    --device cuda:0
```

**Architecture Details**

This file contains all the information needed to build the chosen model. To modify the archiecture, the user must modify this config file, as it cannot be done through CLI.

The default config[ file](https://) for `vit_s_k710_dl_from_giant.pth`, more information on how to build this architecture can be found on the author's [github repository](https://github.com/OpenGVLab/VideoMAEv2?tab=readme-ov-file).

```
frame_window: 16                       # how many frames to select per feature
stride: 4                              # how many frames to skip between features
img_size: 224                          # size to reshape each image frame to
pretrained: True
num_classes: 710                       # 710 as the Kinetics-710 classes
tubelet_size: 2
drop_path_rate: 0.3
use_mean_pooling: True
feature_size: 384                      # feature output size
base_model: "vit_small_patch16_224"    # ViT base architecture, saved in models/model_finetuning
```