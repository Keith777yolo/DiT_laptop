# DiT 后续改进计划

本文档整理了本项目在完成 CIFAR-10 上 DiT 复现之后，可以继续推进的改进点。整体目标不是单纯追求更高指标，而是围绕“低算力可运行、训练更稳定、生成质量可量化、实验更可复现”形成一套完整的课程项目后续工作。

## 一、推荐总体方向

项目可以包装为：

> 基于 CIFAR-10 的 DiT 轻量化训练、稳定性优化与生成质量评估

这个方向比单纯“复现 DiT”更完整，也方便体现三个人的独立贡献。建议将改进分成三个主线：

1. 模型轻量化与笔记本适配
2. 训练稳定性与优化策略
3. 采样、评估与实验可视化

## 二、优先级最高的改进点

### 1. 模型配置可调化

将当前写死在代码中的模型参数改成命令行参数或配置文件参数，例如：

- `dim`
- `depth`
- `num_heads`
- `patch_size`
- `batch_size`
- `lr`
- `n_steps`
- `class_dropout_prob`

这样可以方便地对比不同规模的 DiT 模型。

建议设计三档模型：

| 模型 | dim | depth | heads | 适用场景 |
|---|---:|---:|---:|---|
| Tiny | 192 | 6 | 3 | 笔记本快速实验 |
| Small | 256 | 8 | 4 | 平衡速度和质量 |
| Base | 384 | 12 | 6 | 接近原始复现配置 |

可展示内容：

- 参数量
- 显存占用
- 单 step 时间
- loss 曲线
- 生成样例
- FID 或其他指标

### 2. 梯度裁剪

针对训练到一定轮数后可能出现的梯度爆炸或 loss 异常，可以加入 gradient clipping：

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

可尝试的 `max_norm`：

- `0.5`
- `1.0`
- `5.0`

可展示内容：

- 加入前后的 loss 曲线
- 加入前后的 gradient norm 曲线
- 是否仍然出现 NaN/Inf loss

### 3. 学习率 warmup + cosine decay

训练初期直接使用较大学习率可能导致不稳定。建议加入：

- 前 `1000` 或 `2000` step 的 warmup
- 后续使用 cosine decay

可对比策略：

- constant learning rate
- warmup + cosine decay
- step decay

可展示内容：

- 学习率曲线
- loss 曲线
- gradient norm 曲线
- 生成图像质量变化

### 4. 梯度累积

笔记本显存有限时，batch size 可能只能设为 `8`、`16` 或 `32`。可以加入 gradient accumulation：

```text
batch_size = 16
accum_steps = 4
effective_batch_size = 64
```

这样可以在显存不变的情况下模拟更大的 batch。

可展示内容：

- 不同 effective batch size 的训练稳定性
- 显存占用
- 单 step 时间
- 生成质量

### 5. NaN/Inf 防护

当前训练中如果 loss 已经异常，再继续反向传播和更新参数会污染模型权重。建议在 backward 前检查：

```python
if not torch.isfinite(loss):
    optimizer.zero_grad()
    continue
```

可展示内容：

- 异常 step 数量统计
- 是否能避免训练彻底崩坏
- 与 gradient clipping 搭配后的效果

### 6. FID 小样本评估

FID 是生成模型常见指标，但完整 FID 计算成本较高。课程项目中可以使用较小样本数：

- `1000` samples
- `5000` samples
- `10000` samples

重点是用于不同实验之间的相对比较，而不是追求论文级绝对数值。

可展示内容：

- baseline FID
- lightweight model FID
- stable training FID
- 不同 CFG scale 下的 FID

## 三、模型结构方向的改进

### 1. Patch size 对比

CIFAR-10 图像大小为 `32x32`。DiT 的 patch size 会直接影响 token 数和训练速度。

可尝试：

- `patch_size = 2`
- `patch_size = 4`
- `patch_size = 8`

影响：

- patch size 越小，token 越多，细节表达能力更强，但训练更慢
- patch size 越大，token 越少，训练更快，但可能损失细节

这是非常适合本项目的结构消融实验。

### 2. Transformer 深度和宽度对比

可分别调整：

- `dim`
- `depth`
- `num_heads`
- MLP hidden ratio 如果代码中支持

建议不要一开始尝试复杂 attention 机制，先做小规模、可控的结构对比。

### 3. Class dropout 对比

项目中使用了 classifier-free guidance，因此 `class_dropout_prob` 会影响 CFG 效果。

可尝试：

- `0.0`
- `0.1`
- `0.2`
- `0.3`

可观察：

- 类别条件是否更明显
- CFG scale 是否更有效
- 是否影响图像多样性

### 4. 位置编码消融

如果时间充足，可以尝试：

- 固定 sin-cos position embedding
- learnable position embedding

这个不一定明显提升效果，但作为模型结构消融比较合理。

## 四、训练策略方向的改进

### 1. 不同优化器对比

当前项目优先使用 `AdamW8bit`，不可用时可回退到 `AdamW`。

可以比较：

- AdamW
- AdamW8bit
- AdamW with different weight decay

可展示：

- 显存差异
- 训练速度
- loss 曲线

### 2. 学习率敏感性实验

可尝试：

- `2e-4`
- `1e-4`
- `5e-5`
- `1e-5`

观察：

- 是否更容易梯度崩坏
- 收敛速度
- 生成质量

### 3. 数据增强实验

当前基础增强可以进一步完善。

推荐增强：

```python
T.RandomCrop(32, padding=4)
T.RandomHorizontalFlip()
T.ToTensor()
```

可选增强：

- ColorJitter
- Cutout
- RandAugment

建议从 `RandomCrop + RandomHorizontalFlip` 开始，比较稳。

### 4. EMA 消融实验

项目已经使用 EMA，可以进一步实验：

- 不使用 EMA
- `decay = 0.999`
- `decay = 0.9999`

可展示：

- 普通模型采样结果
- EMA 模型采样结果
- FID 差异
- loss 曲线是否更稳定

## 五、采样和推理方向的改进

### 1. Sampling steps 对比

比较不同采样步数下的生成质量和速度：

- `10` steps
- `25` steps
- `50` steps
- `100` steps

可展示：

- 每种步数的生成图像
- 推理耗时
- FID 或分类一致性

这个改动成本低，展示效果很好。

### 2. CFG scale 对比

系统比较 classifier-free guidance scale：

- `1.0`
- `2.0`
- `3.0`
- `5.0`
- `7.5`

观察：

- 类别是否更明确
- 图像是否更清晰
- 是否出现过饱和、重复或模式坍缩

### 3. 固定随机种子采样

为了公平比较不同实验，应固定：

- random seed
- class labels
- noise initialization

这样可以让不同实验的采样图具有可比性。

### 4. 自动保存训练过程图像

每隔固定 step 保存一组图像：

```text
images/step_5000.png
images/step_10000.png
images/step_15000.png
```

最终可以拼成训练过程对比图，用于报告和答辩。

## 六、生成质量量化方向的改进

### 1. FID

FID 用于衡量生成图像分布和真实图像分布之间的差异。

建议：

- 先使用 `1000` 或 `5000` samples
- 不同实验统一 sample 数量
- 主要用于横向对比

### 2. Inception Score

Inception Score 可作为辅助指标，用于衡量图像清晰度和类别多样性。

注意：

- CIFAR-10 上可解释性较好
- 不应单独作为唯一指标

### 3. 类别一致性准确率

因为项目是 class-conditional generation，可以训练或使用一个 CIFAR-10 分类器，判断生成图像是否符合指定类别。

指标示例：

```text
class consistency accuracy
```

例如指定生成 `airplane`，分类器判断为 `airplane` 的比例越高，说明类别控制越有效。

这个指标比 FID 更容易向老师解释。

### 4. 多样性指标

可以对同一类别生成多张图，计算图像之间的差异。

可选方法：

- LPIPS
- Inception feature distance
- 简化版像素方差或特征方差

课程项目中不一定要做得很复杂，但可以作为补充分析。

## 七、工程化和可复现方向的改进

### 1. 配置文件管理

新增 `configs/` 目录：

```text
configs/tiny.yaml
configs/small.yaml
configs/base.yaml
configs/laptop.yaml
```

好处：

- 方便复现实验
- 方便三个人并行跑不同设置
- 报告中可以清楚列出实验配置

### 2. 断点续训

笔记本训练容易中断，建议保存完整 checkpoint：

- model
- EMA
- optimizer
- scheduler
- current step
- args/config

支持：

```bash
python train.py --resume checkpoints/latest.pth
```

### 3. 自动保存 best checkpoint

可保存：

- `latest.pth`
- `best_loss.pth`
- `best_fid.pth`

这样可以避免只保存最后一步模型。

### 4. CSV 日志

即使不用 wandb，也可以保存：

```text
logs/train_log.csv
```

字段建议：

```text
step,loss,lr,grad_norm,time_per_step,gpu_memory,fid
```

这对写实验报告非常有帮助。

### 5. 参数量和速度统计脚本

可以单独写一个脚本或函数统计：

- 模型参数量
- 可训练参数量
- 每 step 时间
- GPU memory allocated
- GPU memory reserved

最终报告可以用表格展示。

## 八、三人分工建议

### 同学 A：模型轻量化与低算力适配

负责内容：

- Tiny / Small / Base 三档模型配置
- patch size 对比
- gradient accumulation
- 参数量统计
- 显存占用和训练速度统计

主要产出：

- 模型规模对比表
- 不同模型生成图像对比
- 训练速度和显存占用分析

### 同学 B：训练稳定性与优化策略

负责内容：

- gradient clipping
- warmup + cosine scheduler
- NaN/Inf 防护
- 学习率敏感性实验
- EMA 消融实验

主要产出：

- loss 曲线
- gradient norm 曲线
- 不同学习率下的稳定性对比
- 训练崩坏前后对比分析

### 同学 C：采样、评估与可视化

负责内容：

- FID 小样本评估
- Inception Score
- 类别一致性准确率
- CFG scale 对比
- sampling steps 对比
- 固定 seed 采样图

主要产出：

- 生成图像网格
- FID / IS / 类别一致性表格
- 采样速度和质量对比
- 最终实验图表整理

## 九、最推荐的最终实验组合

如果时间有限，建议优先完成以下组合：

1. 模型参数可配置
2. Tiny / Small / Base 三档模型
3. gradient clipping
4. warmup + cosine scheduler
5. gradient accumulation
6. patch size 对比
7. CFG scale 对比
8. sampling steps 对比
9. FID 小样本评估
10. 固定 seed 图像对比

这组实验覆盖面较完整，难度也比较可控。

## 十、最终汇报可以强调的亮点

可以从以下角度组织汇报：

1. 原始项目完成了 DiT 在 CIFAR-10 上的复现。
2. 后续工作将模型配置化，使其适配笔记本等低算力环境。
3. 针对训练中可能出现的梯度不稳定问题，加入了梯度裁剪、学习率调度和异常 loss 防护。
4. 通过 FID、类别一致性、采样速度和固定 seed 图像对比，对生成质量进行量化。
5. 通过配置文件、断点续训和 CSV 日志提升实验可复现性。

最终可以形成一个完整结论：

> 我们不仅复现了 DiT，而且围绕低算力训练、稳定性优化和生成质量评估，对模型进行了面向实际课程实验环境的系统改进。
