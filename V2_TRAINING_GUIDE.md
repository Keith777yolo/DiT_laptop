# Lite-Conv V2 训练改进总结

本文档总结当前 v2 版本相对原始 DiT 复现代码的主要改进、训练方式、checkpoint 保存规则和 FID 评估方法。

## 一、核心目标

v2 版本的目标是：

1. 降低笔记本训练时的算力和显存压力。
2. 尽量保留生成图像质量。
3. 用 FID 作为主要定量指标选择 checkpoint。
4. 避免 Windows 长时间训练中的 DataLoader 和 FID 中断问题。

## 二、模型结构改进

### 1. Lite-Conv DiT

新增配置：

```text
configs/lite_conv.yaml
```

该配置不是简单缩小 `dim/depth`，而是采用：

```text
patch_size = 4
local convolution branch = enabled
```

原始 `patch_size=2` 时，CIFAR-10 的 token 数为：

```text
16 x 16 = 256
```

v2 的 `patch_size=4` 后，token 数变为：

```text
8 x 8 = 64
```

这会显著降低 Transformer attention 的计算量。为了减少大 patch 带来的局部细节损失，v2 在每个 DiT block 中增加了一个轻量 depthwise convolution 分支：

- attention 负责全局关系建模
- local conv 负责局部纹理、边缘和空间细节
- local conv 只作用于图像 token，不作用于 register token

## 三、训练策略改进

### 1. Timestep 采样优化

v2 默认使用：

```bash
--time-sampler beta
```

使用 Beta(2,2) 分布采样 timestep，让训练更关注 flow 中间路径，减少端点样本占比。

### 2. Loss weighting

v2 默认使用：

```bash
--loss-weighting bell
```

该策略对中间 timestep 给予更高权重，和 `beta` timestep sampler 配合使用。

### 3. 学习率后期不归零

原先 cosine decay 到最后会接近 0，训练后期容易停滞。v2 使用：

```bash
--min-lr-ratio 0.1
```

即后期至少保留最大学习率的 10%。

### 4. EMA decay 调整

v2 使用：

```bash
--ema-decay 0.9995
```

相比过慢的 EMA，该设置对 50k-100k 级训练更灵敏。

### 5. Heun 采样器

v2 默认采样和 FID 使用二阶 Heun solver：

```bash
--sample-solver heun
--fid-solver heun
```

在相同步数下，Heun 通常比 Euler 更稳。

### 6. Windows 长时间训练稳定性

Windows 下 DataLoader 多 worker 容易触发共享内存错误。v2 推荐：

```bash
--num-workers 0
--no-pin-memory
```

这样速度可能略慢，但长时间训练更稳定。

## 四、推荐训练命令

正式训练 v2：

```bash
python train.py --config configs/lite_conv.yaml --run-name lite_conv_v2 --batch-size 32 --accum-steps 2 --n-steps 100000 --sample-every 5000 --sample-steps 25 --sample-n-per-class 5 --lr 2e-4 --weight-decay 0.01 --lr-schedule cosine --min-lr-ratio 0.1 --warmup-steps 2000 --grad-clip 1.0 --ema-decay 0.9995 --time-sampler beta --loss-weighting bell --sample-solver heun --fid-every 5000 --fid-samples 1000 --fid-cfg-scale 2.5 --fid-solver heun --channels-last --checkpoint-every 5000 --num-workers 0 --no-pin-memory --no-wandb --checkpoint-path checkpoints/lite_conv_v2_100k.pth
```

如果中途断掉，可以从最近的 checkpoint 恢复：

```bash
python train.py --config configs/lite_conv.yaml --run-name lite_conv_v2 --batch-size 32 --accum-steps 2 --n-steps 100000 --sample-every 5000 --sample-steps 25 --sample-n-per-class 5 --lr 2e-4 --weight-decay 0.01 --lr-schedule cosine --min-lr-ratio 0.1 --warmup-steps 2000 --grad-clip 1.0 --ema-decay 0.9995 --time-sampler beta --loss-weighting bell --sample-solver heun --fid-every 5000 --fid-samples 1000 --fid-cfg-scale 2.5 --fid-solver heun --channels-last --checkpoint-every 5000 --num-workers 0 --no-pin-memory --no-wandb --checkpoint-path checkpoints/lite_conv_v2_100k.pth --resume checkpoints/lite_conv_v2/step50000.pth
```

## 五、Checkpoint 规则

v2 会保存三类 checkpoint。

### 1. 周期 checkpoint

每 5000 step 保存一次：

```text
checkpoints/lite_conv_v2/step5000.pth
checkpoints/lite_conv_v2/step10000.pth
...
```

### 2. Best loss checkpoint

按最近一个 checkpoint 窗口的平均训练 loss 选择：

```text
checkpoints/lite_conv_v2/best_loss.pth
```

### 3. Best FID checkpoint

按训练过程中评估到的最低 FID 选择：

```text
checkpoints/lite_conv_v2/best_fid.pth
```

最终展示和汇报优先使用：

```text
checkpoints/lite_conv_v2/best_fid.pth
```

## 六、查看生成结果

训练过程中，采样图会保存在：

```text
images/lite_conv_v2/
```

文件名中的 `cfg1.0`、`cfg2.5`、`cfg5.0` 表示 classifier-free guidance scale，不表示模型大小。

文件名中的 `_ema` 表示使用 EMA 权重生成，一般优先展示 `_ema` 结果。

## 七、从 checkpoint 重新采样

使用 best FID checkpoint 重新生成样图：

```bash
python sample_checkpoint.py --checkpoint checkpoints/lite_conv_v2/best_fid.pth --sample-steps 25 --sample-solver heun --sample-n-per-class 5 --cfg-scales 1.0 2.5 5.0 --output-dir samples/lite_conv_v2_best_fid --use-ema
```

## 八、计算 FID

评估单个 checkpoint：

```bash
python eval_checkpoint_fid.py --checkpoint checkpoints/lite_conv_v2/best_fid.pth --batch-size 64 --num-fid-samples 5000 --sample-steps 25 --sample-solver heun --cfg-scale 2.5 --use-ema --output-csv results/lite_conv_v2_best_fid_5k.csv
```

比较所有周期 checkpoint：

```bash
python eval_checkpoint_fid.py --checkpoint-glob "checkpoints/lite_conv_v2/step*.pth" --batch-size 64 --num-fid-samples 5000 --sample-steps 25 --sample-solver heun --cfg-scale 2.5 --use-ema --output-csv results/lite_conv_v2_all_steps_fid_5k.csv
```

## 九、当前建议汇报表述

可以这样总结 v2 版本：

> 我们提出了 Lite-Conv DiT：通过增大 patch size 将 token 数从 256 降到 64，降低 attention 计算量；同时在每个 DiT block 中引入轻量局部卷积分支，以补偿大 patch 对局部细节建模的损失。训练上使用 Beta timestep sampling、bell-shaped loss weighting、非零尾部学习率、Heun solver 和 best-FID checkpoint selection，使模型在笔记本环境下获得更好的训练效率和生成质量。

## 十、推送说明

GitHub 普通仓库单文件限制为 100MB。v2 的最终模型 `best_fid.pth` 超过该限制，因此需要通过 Git LFS 管理。

本仓库只推送：

- v2 代码改动
- v2 配置文件
- 训练和评估脚本
- v2 使用说明
- `checkpoints/lite_conv_v2/best_fid.pth` 这一份最终模型权重

其他中间 checkpoint、训练数据、日志和生成图片不推送。
