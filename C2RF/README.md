# C2RF

这是论文 **C2RF: Bridging Multi-modal Image Registration and Fusion via Commonality Mining and Contrastive Learning** 的 PyTorch 实现。论文链接见[这里](https://link.springer.com/article/10.1007/s11263-025-02427-1)。

当前 README 已按本项目工作区内的修改版本更新，重点覆盖：

- `Datasets/MSRS-wrap` 的训练与测试
- `train_Fu.py -> train_Reg.py -> test.py` 的完整流程
- 单卡/双卡训练方式
- 训练过程中的可视化输出
- 使用时容易踩坑的注意事项

## 1. 推荐环境

建议至少安装以下依赖：

- `python3`
- `torch 1.10.2+cu102`
- `torchvision 0.8.2`
- `kornia 0.5.2`
- `opencv-python`
- `scipy`
- `natsort`
- `tensorboardX`
- `Pillow`

如果你的环境里没有 `python` 命令，请统一使用 `python3`。

## 2. 框架图

![C2RF Framework](./C2RF/Framework.png)

## 3. 数据组织

### 3.1 原始支持的数据集

原始代码支持如下组织方式：

```text
dataset/
├── train/
│   ├── RoadScene/
│   │   ├── vi/
│   │   └── ir/
│   └── PET-MRI/
│       ├── PET/
│       └── MRI/
└── test/
    ├── RoadScene/
    └── PET-MRI/
```

### 3.2 当前已支持的 `MSRS-wrap`

当前代码已经支持直接把数据根目录指向 `Datasets/MSRS-wrap`，目录结构如下：

```text
MSRS-wrap/
├── ir/
├── vi/
├── irWarp/
└── irDisp/
```

说明：

- 训练阶段只使用 `ir/` 和 `vi/`
- `irWarp/` 主要用于测试
- `irDisp/` 当前训练流程不读取，不影响训练

也就是说，下面两种写法现在都可以：

```bash
--train_dataroot ../Datasets --dataset MSRS-wrap
```

```bash
--train_dataroot ../Datasets/MSRS-wrap --dataset MSRS-wrap
```

推荐直接用第二种，最直观。

## 4. 预训练权重

原始作者提供了 RoadScene 和 PET-MRI 的预训练权重，可放到 `./checkpoint/` 下：

- RoadScene: [Google Drive](https://drive.google.com/drive/folders/1wOSVg9CsqZBJkHWYMGD1kCER9tThSxYk?usp=sharing)
- PET-MRI: [Google Drive](https://drive.google.com/drive/folders/1M99NDvcnk71iZUVC6BlYyRvAKIZlUIK6?usp=sharing)

对于 `MSRS-wrap`，如果你自己训练，不需要额外下载预训练权重，但必须按下面的顺序先训融合、再训配准。

## 5. 完整训练流程

如果你不想手工依次执行三条命令，现在也可以直接使用完整流程脚本：

```bash
bash run_c2rf_pipeline.sh
```

例如双卡执行完整流程：

```bash
bash run_c2rf_pipeline.sh \
  --dataset MSRS-wrap \
  --train-root ../Datasets/MSRS-wrap \
  --test-root ../Datasets/MSRS-wrap \
  --fu-batch-size 6 \
  --reg-batch-size 2 \
  --fu-gpu-ids 0,1 \
  --reg-gpu-ids 0,1 \
  --test-gpu 0
```

如果你只想先看看脚本实际会执行什么命令，可以加：

```bash
--dry-run
```

## 5.1 第一步：训练融合模块 `train_Fu.py`

进入工程目录：

```bash
cd /home/zh/Documents/22222/sota/C2RF
```

### 单卡示例

```bash
python3 train_Fu.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 8 \
  --gpu 0
```

### 双卡示例

```bash
python3 train_Fu.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 8 \
  --gpu_ids 0,1
```

### 脚本行为说明

- `train_Fu.py` 默认总共训练 `150` 个 epoch
- 前 `1-50` 个 epoch 是 **Phase I**
  - 只训练 `Encoder` 和 `Decoder`
  - 这一阶段不会产生有效的 `Fusion_layer.pth`
- 后 `51-150` 个 epoch 是 **Phase II**
  - 开始训练 `Fusion_layer`

### 训练完成后会生成

共享权重：

```text
checkpoint/MSRS-wrap/
├── Encoder.pth
├── Decoder.pth
└── Fusion_layer.pth
```

阶段性结果：

```text
result/train/MSRS-wrap/
├── weight/
├── recon/
└── fu/
```

其中：

- `recon/`：Phase I 的重建可视化
- `fu/`：Phase II 的融合可视化
- `weight/`：阶段性保存的权重文件

### 可视化相关参数

`train_Fu.py` 现在支持训练过程可视化：

- `--fu_vis_freq`：每隔多少个 epoch 保存一次预览图，默认 `5`
- `--fu_vis_num`：每张预览图最多保存多少个样本，默认 `4`

例如每个 epoch 都保存一次：

```bash
python3 train_Fu.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 8 \
  --gpu_ids 0,1 \
  --fu_vis_freq 1 \
  --fu_vis_num 4
```

如果不想保存可视化：

```bash
--fu_vis_freq 0
```

## 5.2 第二步：训练配准模块 `train_Reg.py`

`train_Reg.py` 依赖第一步生成的三份融合权重：

- `Encoder.pth`
- `Decoder.pth`
- `Fusion_layer.pth`

只有这三份权重都存在时，配准训练才能开始。

### 单卡示例

```bash
python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu 0
```

### 双卡示例

```bash
python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu_ids 0,1
```

### 训练完成后会生成

```text
checkpoint/MSRS-wrap/
├── Encoder.pth
├── Decoder.pth
├── Fusion_layer.pth
├── RegNet.pth
└── RegNet_resume.pth
```

同时会在：

```text
result/train/MSRS-wrap/
```

下保存配准训练过程的中间图像和权重。

其中：

- `checkpoint/<dataset>/RegNet.pth`：最新的配准权重，供 `test.py` 直接使用
- `checkpoint/<dataset>/RegNet_resume.pth`：最新的完整训练状态，包含 `epoch / total_it / optimizer / scheduler`
- `result/train/<dataset>/weight/RegNet_ep*.pth`：按频率保存的历史纯权重
- `result/train/<dataset>/weight/RegNet_train_state_ep*.pth`：按频率保存的历史完整训练状态

### 从中断处继续训练

现在 `train_Reg.py` 的 `--resume` 已经是可用的，支持两种写法：

```bash
python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu 0 \
  --resume ./checkpoint/MSRS-wrap/RegNet_resume.pth
```

或者直接给目录：

```bash
python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu 0 \
  --resume ./checkpoint/MSRS-wrap
```

说明：

- 如果传目录，脚本会优先找 `RegNet_resume.pth`
- 如果目录里没有它，会退回去找最新的 `RegNet_train_state_ep*.pth`
- 如果你传的是旧格式 `RegNet_ep*.pth` 或 `RegNet.pth`，脚本只能恢复权重，优化器状态会重新初始化

## 5.3 第三步：测试 `test.py`

### 单卡示例

```bash
python3 test.py \
  --dataset MSRS-wrap \
  --test_dataroot ../Datasets/MSRS-wrap \
  --gpu 0
```

### 可选的显式指定方式

`MSRS-wrap` 的测试目录会自动识别 `irWarp/`，一般不需要额外参数。  
如果你想显式指定，也可以这样写：

```bash
python3 test.py \
  --dataset MSRS-wrap \
  --test_dataroot ../Datasets/MSRS-wrap \
  --test_warp_folder irWarp \
  --test_moving_modal ir \
  --gpu 0
```

### 测试输出

结果会保存在：

```text
result/test/MSRS-wrap/
├── reg_cb/
├── reg_ir/ 或 reg_vi/
├── reg_fu/
└── reg_flow/
```

说明：

- 当测试集使用 `irWarp/` 时，输出目录是 `reg_ir/`
- 当测试集使用 `vi_warp/` 时，输出目录是 `reg_vi/`

## 6. 双卡训练说明

当前版本已支持 **双卡训练**，实现方式是 `DataParallel`。

使用方式：

```bash
--gpu_ids 0,1
```

注意：

- `--gpu_ids` 表示参与训练的 GPU 列表
- 第一张卡会被当作主卡
- `--batch_size` 是总 batch size，不是单卡 batch size
- 例如 `--gpu_ids 0,1 --batch_size 8`，通常可理解为每张卡大约分到 4 张
- 对于 `train_Reg.py`，如果你用双卡，`--batch_size 2` 是比较自然的起点
- 对于 `train_Fu.py`，建议保证每张卡至少分到 `2` 个样本；双卡时通常不要把 `--batch_size` 设到 `4` 以下

当前实现是 `DataParallel`，不是 `DistributedDataParallel`。如果你后续追求更高训练效率，再考虑改成 DDP。

## 7. 常见问题与注意事项

### 7.1 为什么 `train_Reg.py` 会报缺少 `Fusion_layer.pth`

这是最常见的问题。

原因通常是：

- 你还没有先跑完 `train_Fu.py`
- 或者 `train_Fu.py` 只跑到了前 50 个 epoch 以内

因为 `Fusion_layer` 是在 `Phase II` 才开始训练和保存的。  
如果你在 `epoch 30` 就停掉，只会得到：

- `Encoder.pth`
- `Decoder.pth`

不会有：

- `Fusion_layer.pth`

这时 `train_Reg.py` 会直接报错，这是正常行为。

### 7.2 `MSRS-wrap` 训练时到底用哪些目录

训练时只读：

- `ir/`
- `vi/`

测试时会额外读：

- `irWarp/`

`irDisp/` 当前流程不参与训练。

### 7.3 单卡和双卡参数怎么选

建议起步：

- `train_Fu.py`
  - 单卡：`--batch_size 8`
  - 双卡：`--batch_size 8` 或 `16`
- `train_Reg.py`
  - 单卡：`--batch_size 2`
  - 双卡：`--batch_size 2` 或 `4`

如果显存不足：

- 先减小 `--batch_size`
- 再减小 `--nThreads`
- 必要时减小 `--crop_h`、`--crop_w`

补充：

- `train_Fu.py` 已经设置为 `drop_last=True`，会自动丢弃最后一个不足 batch 的小尾巴，避免 BatchNorm 在 `1x1` 特征图上因 batch 太小报错
- `train_Reg.py` 在多卡训练时也会自动 `drop_last=True`，避免最后一个 batch 的样本数少于 GPU 数量时触发 `DataParallel` 参数分发错误

### 7.4 训练过程有没有可视化

有。

当前版本已经补充了训练中的可视化保存：

- Phase I 保存重建图到 `result/train/<dataset>/recon/`
- Phase II 保存融合图到 `result/train/<dataset>/fu/`

### 7.5 权重保存在哪里

训练完成后，真正给后续脚本使用的共享权重放在：

```text
checkpoint/<dataset>/
```

其中：

- `RegNet.pth` 是给测试脚本直接加载的最新权重
- `RegNet_resume.pth` 是给 `train_Reg.py --resume` 使用的完整训练状态

而训练过程中按 epoch 保存的历史权重放在：

```text
result/train/<dataset>/weight/
```

其中：

- `RegNet_ep*.pth` 是历史纯权重
- `RegNet_train_state_ep*.pth` 是历史完整训练状态

### 7.6 推荐命令汇总

#### 单卡完整流程

```bash
cd /home/zh/Documents/22222/sota/C2RF

python3 train_Fu.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 8 \
  --gpu 0

python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu 0

python3 test.py \
  --dataset MSRS-wrap \
  --test_dataroot ../Datasets/MSRS-wrap \
  --gpu 0
```

#### 双卡完整流程

```bash
cd /home/zh/Documents/22222/sota/C2RF

python3 train_Fu.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 8 \
  --gpu_ids 0,1

python3 train_Reg.py \
  --dataset MSRS-wrap \
  --train_dataroot ../Datasets/MSRS-wrap \
  --batch_size 2 \
  --gpu_ids 0,1

python3 test.py \
  --dataset MSRS-wrap \
  --test_dataroot ../Datasets/MSRS-wrap \
  --gpu 0
```

## 8. 说明

本 README 说明的是当前工作区中已经修改后的版本，不完全等同于作者原始仓库。  
如果你后续还继续改了训练流程，建议同步更新这里的命令和注意事项。
