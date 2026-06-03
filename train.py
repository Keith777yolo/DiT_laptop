from dit import DiT
import argparse
import csv
import math
import os
import time
import torch
import torchvision
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from ema import LitEma

from model import RectifiedFlow

try:
    import wandb
except ImportError:
    wandb = None


MODEL_PRESETS = {
    "tiny": {
        "dim": 192,
        "depth": 6,
        "num_heads": 3,
        "patch_size": 2,
        "mlp_ratio": 4.0,
        "num_register_tokens": 4,
        "use_local_conv": False,
    },
    "small": {
        "dim": 256,
        "depth": 8,
        "num_heads": 4,
        "patch_size": 2,
        "mlp_ratio": 4.0,
        "num_register_tokens": 4,
        "use_local_conv": False,
    },
    "base": {
        "dim": 384,
        "depth": 12,
        "num_heads": 6,
        "patch_size": 2,
        "mlp_ratio": 4.0,
        "num_register_tokens": 4,
        "use_local_conv": False,
    },
    "lite": {
        "dim": 256,
        "depth": 8,
        "num_heads": 4,
        "patch_size": 4,
        "mlp_ratio": 4.0,
        "num_register_tokens": 4,
        "use_local_conv": True,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train DiT on CIFAR-10.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model-size", choices=MODEL_PRESETS.keys(), default="tiny")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--mlp-ratio", type=float, default=None)
    parser.add_argument("--num-register-tokens", type=int, default=None)
    parser.add_argument("--use-local-conv", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--class-dropout-prob", type=float, default=0.1)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--n-steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--time-sampler", choices=["logit_normal", "uniform", "beta"], default="beta")
    parser.add_argument("--logit-normal-mu", type=float, default=0.0)
    parser.add_argument("--logit-normal-sigma", type=float, default=1.0)
    parser.add_argument("--loss-weighting", choices=["none", "bell", "edge"], default="bell")
    parser.add_argument("--random-crop-padding", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--stats-file", type=str, default="./logs/train_stats.csv")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--image-dir", type=str, default=None)
    parser.add_argument("--sample-every", type=int, default=5000)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--sample-n-per-class", type=int, default=10)
    parser.add_argument("--sample-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--fid-every", type=int, default=0)
    parser.add_argument("--fid-samples", type=int, default=1000)
    parser.add_argument("--fid-cfg-scale", type=float, default=2.5)
    parser.add_argument("--fid-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--checkpoint-path", type=str, default="model.pth")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--best-checkpoint-path", type=str, default=None)
    parser.add_argument("--best-fid-checkpoint-path", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--save-gifs", action="store_true")
    return parser.parse_args()


def load_config(path):
    if path is None:
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Using --config requires PyYAML to be installed.") from exc

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_training_config(args):
    config = load_config(args.config)
    preset_name = config.get("model_size", args.model_size)
    if preset_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset: {preset_name}")

    resolved = {**MODEL_PRESETS[preset_name], **config}
    cli_overrides = {
        "dim": args.dim,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "patch_size": args.patch_size,
        "mlp_ratio": args.mlp_ratio,
        "num_register_tokens": args.num_register_tokens,
        "use_local_conv": args.use_local_conv,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            resolved[key] = value

    resolved["model_size"] = preset_name
    resolved["class_dropout_prob"] = args.class_dropout_prob
    return resolved


def count_parameters(model, trainable_only=False):
    parameters = model.parameters()
    if trainable_only:
        parameters = (p for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


def format_number(value):
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return str(value)


def cuda_memory_stats(device):
    if device != "cuda":
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
        "reserved_mb": torch.cuda.memory_reserved() / 1024**2,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }


def build_lr_scheduler(optimizer, schedule, n_steps, warmup_steps, min_lr_ratio):
    if schedule == "constant":
        return None

    warmup_steps = max(warmup_steps, 0)
    n_steps = max(n_steps, 1)

    def lr_lambda(step):
        step = step + 1
        if warmup_steps > 0 and step <= warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(n_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class CsvLogger:
    fieldnames = [
        "step",
        "loss",
        "lr",
        "grad_norm",
        "skipped_step",
        "seconds_per_step",
        "micro_batch_size",
        "accum_steps",
        "effective_batch_size",
        "allocated_mb",
        "reserved_mb",
        "peak_allocated_mb",
    ]

    def __init__(self, path):
        self.path = path
        log_dir = os.path.dirname(path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, values):
        row = {key: values.get(key) for key in self.fieldnames}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


class PrintLogger:
    def log(self, values):
        return None


def save_checkpoint(
    path,
    model,
    model_ema,
    metadata=None,
    optimizer=None,
    scheduler=None,
    scaler=None,
):
    checkpoint_dir = os.path.dirname(path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    state_dict = {
        "model": model.state_dict(),
        "ema": model_ema.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        state_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state_dict["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state_dict["scaler"] = scaler.state_dict()
    torch.save(state_dict, path)


def checkpoint_paths(args, run_name, step):
    periodic_path = os.path.join(args.checkpoint_dir, run_name, f"step{step}.pth")
    best_path = args.best_checkpoint_path or os.path.join(
        args.checkpoint_dir, run_name, "best_loss.pth"
    )
    return periodic_path, best_path


def load_training_checkpoint(path, model, model_ema, optimizer, scheduler, scaler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if "ema" in checkpoint:
        model_ema.load_state_dict(checkpoint["ema"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    has_scheduler = "scheduler" in checkpoint
    if scheduler is not None and has_scheduler:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    metadata = checkpoint.get("metadata", {})
    start_step = int(metadata.get("step", 0) or 0)
    best_loss = float(metadata.get("best_loss", float("inf")))
    best_fid = float(metadata.get("best_fid", float("inf")))
    return start_step, best_loss, best_fid, has_scheduler


def main():
    args = parse_args()
    model_config = resolve_training_config(args)
    run_name = args.run_name or model_config["model_size"]
    image_dir = args.image_dir or os.path.join("images", run_name)
    n_steps = args.n_steps
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size
    accum_steps = max(args.accum_steps, 1)
    effective_batch_size = batch_size * accum_steps
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    if os.path.dirname(args.stats_file):
        os.makedirs(os.path.dirname(args.stats_file), exist_ok=True)

    dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=T.Compose(
            [
                T.RandomCrop(32, padding=args.random_crop_padding),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
            ]
        ),
    )

    def cycle(iterable):
        while True:
            for i in iterable:
                yield i

    train_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device == "cuda",
        persistent_workers=args.persistent_workers and args.num_workers > 0,
    )
    train_dataloader = cycle(train_dataloader)

    model = DiT(
        input_size=32,
        patch_size=model_config["patch_size"],
        in_channels=3,
        dim=model_config["dim"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        mlp_ratio=model_config["mlp_ratio"],
        num_register_tokens=model_config["num_register_tokens"],
        use_local_conv=model_config["use_local_conv"],
        use_checkpoint=args.grad_checkpointing,
        num_classes=10,
        learn_sigma=False,
        class_dropout_prob=model_config["class_dropout_prob"],
    ).to(device)
    if args.channels_last and device == "cuda":
        model = model.to(memory_format=torch.channels_last)
    param_count = count_parameters(model)
    trainable_param_count = count_parameters(model, trainable_only=True)
    print(
        "Model config: "
        f"size={model_config['model_size']}, "
        f"dim={model_config['dim']}, depth={model_config['depth']}, "
        f"heads={model_config['num_heads']}, patch={model_config['patch_size']}, "
        f"mlp_ratio={model_config['mlp_ratio']}, registers={model_config['num_register_tokens']}, "
        f"local_conv={model_config['use_local_conv']}"
    )
    print(
        "Training config: "
        f"micro_batch={batch_size}, accum_steps={accum_steps}, "
        f"effective_batch={effective_batch_size}, device={device}, "
        f"lr_schedule={args.lr_schedule}, min_lr_ratio={args.min_lr_ratio}, "
        f"warmup={args.warmup_steps}, "
        f"grad_clip={args.grad_clip}, checkpointing={args.grad_checkpointing}, "
        f"channels_last={args.channels_last}"
    )
    print(
        f"Parameters: total={format_number(param_count)}, "
        f"trainable={format_number(trainable_param_count)}"
    )
    model_ema = LitEma(model, decay=args.ema_decay)
    try:
        from bitsandbytes.optim import AdamW8bit

        optimizer = AdamW8bit(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    except Exception:
        print("bitsandbytes is unavailable; falling back to torch.optim.AdamW.")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    scheduler = build_lr_scheduler(
        optimizer, args.lr_schedule, n_steps, args.warmup_steps, args.min_lr_ratio
    )
    
    sampler = RectifiedFlow(
        model,
        device=device,
        time_sampler=args.time_sampler,
        logit_normal_mu=args.logit_normal_mu,
        logit_normal_sigma=args.logit_normal_sigma,
        loss_weighting=args.loss_weighting,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    start_step = 0
    best_loss = float("inf")
    best_fid = float("inf")
    if args.resume is not None:
        start_step, best_loss, best_fid, has_scheduler = load_training_checkpoint(
            args.resume,
            model,
            model_ema,
            optimizer,
            scheduler,
            scaler,
            device,
        )
        if scheduler is not None and not has_scheduler:
            for _ in range(start_step):
                scheduler.step()
        print(
            f"Resumed from {args.resume} at step {start_step}. "
            f"best_loss={best_loss}, best_fid={best_fid}"
        )

    use_wandb = wandb is not None and not args.no_wandb
    logger = wandb.init(project="dit-cfm") if use_wandb else PrintLogger()
    csv_logger = CsvLogger(args.stats_file)
    fid_eval = None
    if args.fid_every > 0:
        from fid_evaluation import FIDEvaluation

        fid_dataset = torchvision.datasets.CIFAR10(
            root=args.data_dir,
            train=True,
            download=True,
            transform=T.ToTensor(),
        )
        fid_dataloader = torch.utils.data.DataLoader(
            fid_dataset,
            batch_size=batch_size * 2,
            shuffle=True,
            drop_last=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory and device == "cuda",
            persistent_workers=args.persistent_workers and args.num_workers > 0,
        )

        fid_eval = FIDEvaluation(
            batch_size * 2,
            cycle(fid_dataloader),
            sampler,
            device=device,
            num_fid_samples=args.fid_samples,
        )
    
    def sample_and_log_images():
        log_imgs = []
        log_gifs = []
        for cfg_scale in [1.0, 2.5, 5.0]:
            print(
                f"Sampling images at step {step} with cfg_scale {cfg_scale}..."
            )
            samples, traj = sampler.sample_each_class(
                args.sample_n_per_class,
                cfg_scale=cfg_scale,
                sample_steps=args.sample_steps,
                solver=args.sample_solver,
                return_all_steps=True,
            )
            log_img = make_grid(samples, nrow=args.sample_n_per_class)
            img_save_path = os.path.join(image_dir, f"step{step}_cfg{cfg_scale}.png")
            save_image(log_img, img_save_path)
            if use_wandb:
                log_imgs.append(
                    wandb.Image(img_save_path, caption=f"cfg_scale: {cfg_scale}")
                )
            if args.save_gifs:
                import moviepy.editor as mpy

                images_list = [
                    make_grid(frame.clamp(-1, 1) * 0.5 + 0.5, nrow=args.sample_n_per_class)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    * 255
                    for frame in traj
                ]
                gif_save_path = os.path.join(image_dir, f"step{step}_cfg{cfg_scale}.gif")
                clip = mpy.ImageSequenceClip(images_list, fps=10)
                clip.write_gif(gif_save_path)
                if use_wandb:
                    log_gifs.append(
                        wandb.Video(gif_save_path, caption=f"cfg_scale: {cfg_scale}")
                    )

            print("Copying EMA to model...")
            model_ema.store(model.parameters())
            model_ema.copy_to(model)
            print(
                f"Sampling images with ema model at step {step} with cfg_scale {cfg_scale}..."
            )
            samples, traj = sampler.sample_each_class(
                args.sample_n_per_class,
                cfg_scale=cfg_scale,
                sample_steps=args.sample_steps,
                solver=args.sample_solver,
                return_all_steps=True,
            )
            log_img = make_grid(samples, nrow=args.sample_n_per_class)
            img_save_path = os.path.join(image_dir, f"step{step}_cfg{cfg_scale}_ema.png")
            save_image(log_img, img_save_path)
            if use_wandb:
                log_imgs.append(
                    wandb.Image(
                        img_save_path, caption=f"EMA with cfg_scale: {cfg_scale}"
                    )
                )
            
            if args.save_gifs:
                import moviepy.editor as mpy

                images_list = [
                    make_grid(frame.clamp(-1, 1) * 0.5 + 0.5, nrow=args.sample_n_per_class)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    * 255
                    for frame in traj
                ]
                gif_save_path = os.path.join(image_dir, f"step{step}_cfg{cfg_scale}_ema.gif")
                clip = mpy.ImageSequenceClip(images_list, fps=10)
                clip.write_gif(gif_save_path)
                if use_wandb:
                    log_gifs.append(
                        wandb.Video(
                            gif_save_path,
                            caption=f"EMA with cfg_scale: {cfg_scale}",
                        )
                    )
            model_ema.restore(model.parameters())
        if use_wandb:
            logger.log({"Images": log_imgs, "Gifs": log_gifs, "step": step})
    
    losses = []
    checkpoint_losses = []
    last_log_time = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with tqdm(range(start_step, n_steps), dynamic_ncols=True) as pbar:
        pbar.set_description("Training")
        for step in pbar:
            optimizer.zero_grad()
            step_loss = 0.0
            skipped_step = False
            for _ in range(accum_steps):
                data = next(train_dataloader)
                x1 = data[0].to(device, non_blocking=device == "cuda")
                if args.channels_last and device == "cuda":
                    x1 = x1.contiguous(memory_format=torch.channels_last)
                y = data[1].to(device, non_blocking=device == "cuda")
                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = sampler(x1, y)
                    if not torch.isfinite(loss):
                        skipped_step = True
                        break
                    scaled_loss = loss / accum_steps

                scaler.scale(scaled_loss).backward()
                step_loss += loss.detach().item()
            if skipped_step:
                optimizer.zero_grad()
                pbar.set_postfix({"loss": "non-finite"})
                logger.log({"skipped_step": 1, "step": step})
                continue
            grad_norm = None
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
                grad_norm = float(grad_norm.detach().cpu())
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            model_ema(model)
            avg_loss = step_loss / accum_steps

            losses.append(avg_loss)
            checkpoint_losses.append(avg_loss)
            pbar.set_postfix({"loss": avg_loss, "lr": optimizer.param_groups[0]["lr"]})
            logger.log(
                {
                    "loss": avg_loss,
                    "lr": optimizer.param_groups[0]["lr"],
                    "grad_norm": grad_norm,
                    "step": step,
                }
            )

            if args.log_every > 0 and ((step + 1) % args.log_every == 0 or step == 0):
                now = time.perf_counter()
                steps_since_log = 1 if step == 0 else args.log_every
                seconds_per_step = (now - last_log_time) / steps_since_log
                last_log_time = now
                memory = cuda_memory_stats(device)
                csv_logger.log(
                    {
                        "step": step + 1,
                        "loss": avg_loss,
                        "lr": optimizer.param_groups[0]["lr"],
                        "grad_norm": grad_norm,
                        "skipped_step": 0,
                        "seconds_per_step": seconds_per_step,
                        "micro_batch_size": batch_size,
                        "accum_steps": accum_steps,
                        "effective_batch_size": effective_batch_size,
                        **memory,
                    }
                )
                print(
                    f"Step {step + 1}: loss={avg_loss:.4f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}, "
                    f"grad_norm={grad_norm if grad_norm is not None else 0.0:.3f}, "
                    f"time/step={seconds_per_step:.3f}s, "
                    f"peak_cuda={memory['peak_allocated_mb']:.1f}MB"
                )

            
            if (
                args.checkpoint_every > 0
                and ((step + 1) % args.checkpoint_every == 0 or step == n_steps - 1)
            ):
                window_loss = sum(checkpoint_losses) / len(checkpoint_losses)
                metadata = {
                    "step": step + 1,
                    "window_loss": window_loss,
                    "best_loss": min(best_loss, window_loss),
                    "run_name": run_name,
                    "model_config": model_config,
                    "micro_batch_size": batch_size,
                    "accum_steps": accum_steps,
                    "effective_batch_size": effective_batch_size,
                    "lr": optimizer.param_groups[0]["lr"],
                    "lr_schedule": args.lr_schedule,
                    "min_lr_ratio": args.min_lr_ratio,
                    "warmup_steps": args.warmup_steps,
                    "grad_clip": args.grad_clip,
                    "ema_decay": args.ema_decay,
                    "time_sampler": args.time_sampler,
                    "loss_weighting": args.loss_weighting,
                }
                periodic_path, best_path = checkpoint_paths(args, run_name, step + 1)
                save_checkpoint(
                    periodic_path,
                    model,
                    model_ema,
                    metadata,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                )
                print(
                    f"Checkpoint saved to {periodic_path} "
                    f"(window_loss={window_loss:.4f})"
                )
                if window_loss < best_loss:
                    best_loss = window_loss
                    metadata["best_loss"] = best_loss
                    save_checkpoint(
                        best_path,
                        model,
                        model_ema,
                        metadata,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                    )
                    print(f"Best-loss checkpoint updated: {best_path}")
                checkpoint_losses.clear()

            if (
                args.sample_every > 0
                and ((step + 1) % args.sample_every == 0 or step == n_steps - 1)
            ):
                print(
                    f"Step: {step+1}/{n_steps} | loss: {sum(losses) / len(losses):.4f}"
                )
                save_checkpoint(
                    args.checkpoint_path,
                    model,
                    model_ema,
                    {
                        "step": step + 1,
                        "sample_loss": sum(losses) / len(losses),
                        "run_name": run_name,
                        "model_config": model_config,
                    },
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                )
                print(f"Checkpoint saved to {args.checkpoint_path}")
                losses.clear()
                model.eval()
                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=device == "cuda"):
                    sample_and_log_images()
                model.train()
                

            if (
                fid_eval is not None
                and ((step + 1) % args.fid_every == 0 or step == n_steps - 1)
            ):
                model.eval()
                model_ema.store(model.parameters())
                model_ema.copy_to(model)
                
                fid_score = fid_eval.fid_score(
                    cfg_scale=args.fid_cfg_scale,
                    sample_steps=args.sample_steps,
                    solver=args.fid_solver,
                )
                print(f"FID score with EMA at step {step}: {fid_score}")
                if fid_score < best_fid:
                    best_fid = fid_score
                    best_fid_path = args.best_fid_checkpoint_path or os.path.join(
                        args.checkpoint_dir, run_name, "best_fid.pth"
                    )
                    save_checkpoint(
                        best_fid_path,
                        model,
                        model_ema,
                        {
                            "step": step + 1,
                            "fid": fid_score,
                            "best_fid": best_fid,
                            "fid_cfg_scale": args.fid_cfg_scale,
                            "fid_samples": args.fid_samples,
                            "sample_steps": args.sample_steps,
                            "fid_solver": args.fid_solver,
                            "run_name": run_name,
                            "model_config": model_config,
                        },
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                    )
                    print(f"Best-FID checkpoint updated: {best_fid_path}")
                
                model_ema.restore(model.parameters())
                model.train()
                
                logger.log({"FID": fid_score, "step": step})

    save_checkpoint(
        args.checkpoint_path,
        model,
        model_ema,
        {"step": n_steps, "run_name": run_name, "model_config": model_config},
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )


if __name__ == "__main__":
    main()
