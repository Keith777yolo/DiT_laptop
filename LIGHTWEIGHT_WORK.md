# 同学 A：模型轻量化与低算力适配

本文档记录本项目中“同学 A”负责的改进内容，目标是让 DiT 在笔记本环境下更容易训练和对比实验。

## 已实现内容

### 1. 三档模型配置

`train.py` 已支持通过 `--model-size` 选择不同规模模型：

| 配置 | dim | depth | heads | patch size | 说明 |
|---|---:|---:|---:|---:|---|
| tiny | 192 | 6 | 3 | 2 | 笔记本快速实验 |
| small | 256 | 8 | 4 | 2 | 速度和质量折中 |
| base | 384 | 12 | 6 | 2 | 原始复现配置 |
| lite_conv | 256 | 8 | 4 | 4 | patch4 + 局部卷积分支 |

示例：

```bash
python train.py --model-size tiny --batch-size 16 --accum-steps 4 --no-wandb
```

### 2. YAML 配置文件

新增 `configs/` 目录：

```text
configs/tiny.yaml
configs/small.yaml
configs/base.yaml
configs/patch4_tiny.yaml
configs/lite_conv.yaml
```

可以使用：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --no-wandb
python train.py --config configs/small.yaml --batch-size 16 --accum-steps 4 --no-wandb
python train.py --config configs/base.yaml --batch-size 8 --accum-steps 4 --no-wandb
python train.py --config configs/lite_conv.yaml --batch-size 32 --accum-steps 2 --no-wandb
```

### 3. Patch size + 局部卷积分支

单纯把 `patch_size` 从 `2` 增大到 `4` 可以把 token 数从 `256` 降到 `64`，attention 计算量显著下降，但容易损失局部细节。

因此新增了 `lite_conv` 结构：

- 使用 `patch_size=4` 降低 token 数
- 在每个 DiT block 内增加 depthwise separable convolution 分支
- 局部卷积分支只作用在图像 token 上，不作用在 register token 上
- attention 仍负责全局建模，conv 分支负责补充局部纹理和边缘信息

推荐训练：

```bash
python train.py --config configs/lite_conv.yaml --run-name lite_conv_v2 --batch-size 32 --accum-steps 2 --n-steps 100000 --sample-every 5000 --sample-steps 25 --sample-n-per-class 5 --lr 2e-4 --weight-decay 0.01 --lr-schedule cosine --min-lr-ratio 0.1 --warmup-steps 2000 --grad-clip 1.0 --ema-decay 0.9995 --time-sampler beta --loss-weighting bell --sample-solver heun --fid-every 5000 --fid-samples 1000 --fid-cfg-scale 2.5 --fid-solver heun --channels-last --checkpoint-every 5000 --no-wandb --checkpoint-path checkpoints/lite_conv_v2_100k.pth
```

这个结构比 `base` 的 token 数少 4 倍，比单纯 `patch4_tiny` 更有局部归纳偏置，适合作为“低算力但尽量保质量”的主要方案。

### 4. Patch size 对比

为了减少 token 数、提升训练速度，新增了 `patch4_tiny` 配置：

```bash
python train.py --config configs/patch4_tiny.yaml --batch-size 32 --accum-steps 2 --no-wandb
```

CIFAR-10 输入是 `32x32`：

- `patch_size=2` 时 token 数为 `16x16 = 256`
- `patch_size=4` 时 token 数为 `8x8 = 64`

因此 `patch_size=4` 理论上会显著降低 attention 计算量，但可能牺牲图像细节。

### 5. 梯度累积

新增参数：

```bash
--accum-steps
```

例如：

```bash
--batch-size 16 --accum-steps 4
```

表示显存里每次只放 16 张图，但每 4 个 micro-batch 更新一次参数，等效 batch size 为：

```text
16 * 4 = 64
```

这适合显存较小的笔记本 GPU。

### 6. 稳定训练策略

训练方式本身也做了改进，不只是调整模型配置：

- `--lr-schedule cosine`：默认使用 cosine 学习率衰减
- `--warmup-steps 1000`：训练初期进行 learning rate warmup
- `--grad-clip 1.0`：默认启用梯度裁剪，缓解梯度爆炸
- `--weight-decay`：支持调节 AdamW 权重衰减
- `--random-crop-padding 4`：加入 CIFAR-10 常用 RandomCrop 数据增强
- 非有限 loss 检测：遇到 NaN/Inf loss 时跳过该 step，避免污染模型权重

推荐笔记本训练命令：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --lr-schedule cosine --warmup-steps 1000 --grad-clip 1.0 --no-wandb
```

如果想做消融实验，可以对比：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --lr-schedule constant --grad-clip 0 --no-wandb
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --lr-schedule cosine --warmup-steps 1000 --grad-clip 1.0 --no-wandb
```

### 7. 参数量、速度和显存统计

训练开始时会打印：

- model size
- dim / depth / heads / patch size
- micro batch size
- accumulation steps
- effective batch size
- total parameters
- trainable parameters

训练过程中会记录 CSV：

```text
logs/train_stats.csv
```

字段包括：

```text
step, loss, lr, grad_norm, skipped_step, seconds_per_step,
micro_batch_size, accum_steps, effective_batch_size,
allocated_mb, reserved_mb, peak_allocated_mb
```

`logs/` 已加入 `.gitignore`，不会被提交到仓库。

### 8. 周期 checkpoint 与 best checkpoint

新增参数：

```bash
--checkpoint-every 5000
--checkpoint-dir checkpoints
```

训练时会每 `5000` step 保存一次权重：

```text
checkpoints/<run-name>/step5000.pth
checkpoints/<run-name>/step10000.pth
...
checkpoints/<run-name>/step50000.pth
```

同时，脚本会用最近一个 checkpoint 窗口内的平均训练 loss 作为定量指标，自动维护：

```text
checkpoints/<run-name>/best_loss.pth
```

`best_loss.pth` 是当前训练过程中窗口平均 loss 最低的 checkpoint，适合作为优先采样和展示的模型。

如果启用：

```bash
--fid-every 5000 --fid-samples 1000
```

脚本还会自动维护：

```text
checkpoints/<run-name>/best_fid.pth
```

这个 checkpoint 以 FID 作为选择指标，更适合作为最终生成质量展示模型。

### 9. v2 训练优化

针对 5w step 后 FID 仍然偏高、loss plateau 的问题，新增了几项训练侧优化：

- `--time-sampler beta`：使用 Beta(2,2) 采样，让训练更关注中间路径，而不是过多采到端点
- `--loss-weighting bell`：对中间 timestep 给予更高权重，和 Beta timestep 采样配合
- `--min-lr-ratio 0.1`：cosine 末期保留最大学习率的 10%，避免后期学习率降到 0 后无法继续优化
- `--ema-decay 0.9995`：对 50k-100k 级别训练更灵敏，避免 EMA 过慢
- `--sample-solver heun`：采样时使用二阶 Heun solver，通常比同步数 Euler 更稳
- `--fid-every 5000`：训练过程中定期计算 FID，并保存 `best_fid.pth`

建议把 `lite_conv_v2` 作为新的主实验，而不是继续沿用 50k 的 `lite_conv` 设置。

## 推荐实验

### 实验 1：模型规模对比

分别运行：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
python train.py --config configs/small.yaml --batch-size 16 --accum-steps 4 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
python train.py --config configs/base.yaml --batch-size 8 --accum-steps 4 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
python train.py --config configs/lite_conv.yaml --batch-size 32 --accum-steps 2 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --channels-last --no-wandb
```

记录：

| 模型 | 参数量 | micro batch | accum steps | effective batch | time/step | peak CUDA memory | loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny |  |  |  |  |  |  |  |
| small |  |  |  |  |  |  |  |
| base |  |  |  |  |  |  |  |
| lite_conv |  |  |  |  |  |  |  |

### 实验 2：Patch size 对比

分别运行：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
python train.py --config configs/patch4_tiny.yaml --batch-size 32 --accum-steps 2 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
```

记录：

| 配置 | patch size | token 数 | time/step | peak CUDA memory | 生成质量 |
|---|---:|---:|---:|---:|---|
| tiny | 2 | 256 |  |  |  |
| patch4_tiny | 4 | 64 |  |  |  |

### 实验 3：梯度累积对比

固定 tiny 模型，比较：

```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 1 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --n-steps 5000 --sample-every 5000 --lr-schedule cosine --warmup-steps 500 --grad-clip 1.0 --no-wandb
```

记录：

| micro batch | accum steps | effective batch | loss 曲线 | 是否稳定 |
|---:|---:|---:|---|---|
| 16 | 1 | 16 |  |  |
| 16 | 4 | 64 |  |  |

## 汇报时可以强调

1. 将模型结构参数化后，可以在同一代码框架下比较 Tiny / Small / Base。
2. 通过增大 patch size 减少 token 数，降低 attention 计算量。
3. 通过梯度累积，在显存较小的笔记本上获得更大的 effective batch size。
4. 通过 patch4 + 局部卷积分支，在降低 token 数的同时补充局部细节建模。
5. 通过 warmup + cosine、梯度裁剪和 NaN/Inf 跳步提升训练稳定性。
6. 自动记录参数量、显存、速度、学习率和梯度范数，方便进行低算力适配分析。
7. 这部分工作为后续训练稳定性和生成质量评估提供了可复现实验基础。
