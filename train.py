from dit import DiT
import argparse
import os
import torch
import torchvision
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from ema import LitEma

from model import RectifiedFlow
from fid_evaluation import FIDEvaluation

try:
    import wandb
except ImportError:
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train DiT on CIFAR-10.")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sample-every", type=int, default=5000)
    parser.add_argument("--fid-every", type=int, default=0)
    parser.add_argument("--fid-samples", type=int, default=1000)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--save-gifs", action="store_true")
    return parser.parse_args()


class PrintLogger:
    def log(self, values):
        return None


def main():
    args = parse_args()
    n_steps = args.n_steps
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size
    os.makedirs("images", exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=T.Compose([T.ToTensor(), T.RandomHorizontalFlip()]),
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
        pin_memory=device == "cuda",
    )
    train_dataloader = cycle(train_dataloader)

    model = DiT(
        input_size=32,
        patch_size=2,
        in_channels=3,
        dim=384,
        depth=12,
        num_heads=6,
        num_classes=10,
        learn_sigma=False,
        class_dropout_prob=0.1,
    ).to(device)
    model_ema = LitEma(model)
    try:
        from bitsandbytes.optim import AdamW8bit

        optimizer = AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.0)
    except Exception:
        print("bitsandbytes is unavailable; falling back to torch.optim.AdamW.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    
    sampler = RectifiedFlow(model)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")

    use_wandb = wandb is not None and not args.no_wandb
    logger = wandb.init(project="dit-cfm") if use_wandb else PrintLogger()
    fid_eval = None
    if args.fid_every > 0:
        fid_eval = FIDEvaluation(
            batch_size * 2,
            train_dataloader,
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
            traj = sampler.sample_each_class(10, cfg_scale=cfg_scale, return_all_steps=True)
            log_img = make_grid(traj[-1], nrow=10)
            img_save_path = f"images/step{step}_cfg{cfg_scale}.png"
            save_image(log_img, img_save_path)
            if use_wandb:
                log_imgs.append(
                    wandb.Image(img_save_path, caption=f"cfg_scale: {cfg_scale}")
                )
            if args.save_gifs:
                import moviepy.editor as mpy

                images_list = [
                    make_grid(frame, nrow=10).permute(1, 2, 0).cpu().numpy() * 255
                    for frame in traj
                ]
                gif_save_path = f"images/step{step}_cfg{cfg_scale}.gif"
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
            traj = sampler.sample_each_class(10, cfg_scale=cfg_scale, return_all_steps=True)
            log_img = make_grid(traj[-1], nrow=10)
            img_save_path = f"images/step{step}_cfg{cfg_scale}_ema.png"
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
                    make_grid(frame, nrow=10).permute(1, 2, 0).cpu().numpy() * 255
                    for frame in traj
                ]
                gif_save_path = f"images/step{step}_cfg{cfg_scale}_ema.gif"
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
    with tqdm(range(n_steps), dynamic_ncols=True) as pbar:
        pbar.set_description("Training")
        for step in pbar:
            data = next(train_dataloader)
            optimizer.zero_grad()
            x1 = data[0].to(device)
            y = data[1].to(device)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = sampler(x1, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model_ema(model)

            if not torch.isnan(loss):
                losses.append(loss.item())
                pbar.set_postfix({"loss": loss.item()})
                logger.log({"loss": loss.item(), "step": step})

            
            if (
                args.sample_every > 0
                and ((step + 1) % args.sample_every == 0 or step == n_steps - 1)
            ):
                print(
                    f"Step: {step+1}/{n_steps} | loss: {sum(losses) / len(losses):.4f}"
                )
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
                
                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=device == "cuda"):
                    fid_score = fid_eval.fid_score()
                print(f"FID score with EMA at step {step}: {fid_score}")
                
                model_ema.restore(model.parameters())
                model.train()
                
                logger.log({"FID": fid_score, "step": step})

    state_dict = {
        "model": model.state_dict(),
        "ema": model_ema.state_dict(),
    }
    torch.save(state_dict, "model.pth")


if __name__ == "__main__":
    main()
