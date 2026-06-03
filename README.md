## Diffusion Transformer

![DiT CIFAR10 Samples](assets/step199999_cfg5.0_ema.png)

This repo contains the Diffusion Transformer from the paper **Scalable Diffusion Models with Transformers (DiT)**. [[arxiv](https://arxiv.org/abs/2212.09748)] [[code](https://github.com/facebookresearch/DiT)]. It is a repo created with interest in the combination of diffusion model and transformer model. The code for the network is mostly based on the official implementation from MetaAI. I made several changes to the model with new techniques and tricks.

## Setup
You can recreate the conda environment using the provided environment.yml.
```
conda env create -f environment.yml
conda activate dit
```

## Sampling
You can sample from the model using the `Sampler` class in `sampler.py`.
```python
from sampler import Sampler
sampler = Sampler(model) # A trained DiT model
samples = sampler.sample(10) # Sample 10 images
# [10, C, H, W]
```
For visualization, I use `moviepy` to generate gifs from the intermediate steps of samples.

![CIFAR10 Gif](assets/step199999_cfg5.0_ema.gif)

## Training
To train a DiT, you can use the `train.py` script.
```bash
python train.py
```
By default the script downloads CIFAR-10 into `./data` and uses a laptop-friendly
Tiny DiT preset:
```bash
python train.py --data-dir ./data --model-size tiny --batch-size 32 --num-workers 2 --n-steps 50000 --no-wandb
```
You can lower `--batch-size` further, for example to `16`, if your GPU memory is
limited. FID evaluation is disabled by default; enable it with `--fid-every 50000`
when you want a slower evaluation run.

For laptop experiments, use the lightweight configs and gradient accumulation:
```bash
python train.py --config configs/tiny.yaml --batch-size 16 --accum-steps 4 --lr-schedule cosine --warmup-steps 1000 --grad-clip 1.0 --no-wandb
python train.py --config configs/small.yaml --batch-size 16 --accum-steps 4 --lr-schedule cosine --warmup-steps 1000 --grad-clip 1.0 --no-wandb
python train.py --config configs/patch4_tiny.yaml --batch-size 32 --accum-steps 2 --lr-schedule cosine --warmup-steps 1000 --grad-clip 1.0 --no-wandb
python train.py --config configs/lite_conv.yaml --run-name lite_conv_v2 --batch-size 32 --accum-steps 2 --n-steps 100000 --lr 2e-4 --weight-decay 0.01 --lr-schedule cosine --min-lr-ratio 0.1 --warmup-steps 2000 --grad-clip 1.0 --ema-decay 0.9995 --time-sampler beta --loss-weighting bell --sample-solver heun --fid-every 5000 --fid-samples 1000 --fid-cfg-scale 2.5 --fid-solver heun --channels-last --checkpoint-every 5000 --no-wandb --checkpoint-path checkpoints/lite_conv_v2_100k.pth
```
The training loop uses CIFAR-style random crop augmentation, cosine learning-rate
decay with warmup, optional gradient clipping, non-finite loss skipping, and
gradient accumulation. The `lite_conv` config reduces DiT token count with
`patch_size=4` and adds a lightweight local convolution branch inside each
Transformer block to preserve local image detail. Training speed, gradient norm,
learning rate, and CUDA memory statistics are written to `logs/train_stats.csv`.
Periodic checkpoints are saved under `checkpoints/<run-name>/step*.pth`, and the
lowest window-loss checkpoint is saved as `checkpoints/<run-name>/best_loss.pth`.
When FID evaluation is enabled, the lowest FID checkpoint is saved as
`checkpoints/<run-name>/best_fid.pth`.

I use `wandb` for logging. If you don't want to use it, you can remove the logger in `train.py`. You can also check the log of the latest training on wandb [here](https://wandb.ai/archimickey/dit-cfm/runs/19ylvvzr?nw=nwuserarchimickey). I have trained the model on CIFAR10 dataset for 200k steps. The model is not converged yet by looking at the FID, more training may lead to better results.


## Techniques and Tricks
### Flow Matching
Instead of using the standard Gaussian Diffusion, I use the Flow Matching technique from the paper [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) by using the [torchcfm](https://github.com/atong01/conditional-flow-matching/tree/main). This technique helps to sample the images faster and more efficiently.
### Tailored SNR Samplers
I implement the Logit-Normal Sampling for the timesteps. The technique is used in the Research Paper of [Stable Diffusion 3](https://arxiv.org/pdf/2403.03206). This is useful for biasing the intermediate steps during the training of the diffusion model.
### ViT with registers
I add register tokens to the Transformer Model which is from the paper [Vision Transformers need registers](https://arxiv.org/pdf/2309.16588). The paper shows that adding additional register tokens can improve the performance of the model.
### Classifier-Free Guidance
For the DiT model, I implement another forward function for classifier-free guidance. This is useful for sampling from the model.
Samples with 1.0 and 2.5 cfg scale:

![CIFAR10 cfg=1.0](assets/step199999_cfg1.0_ema.png)

![CIFAR10 cfg=2.5](assets/step199999_cfg2.5_ema.png)

### EMA
I use the Exponential Moving Average (EMA) for the model weights. This helps to stabilize the training and improve the performance of the model.
