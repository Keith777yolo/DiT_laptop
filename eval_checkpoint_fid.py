import argparse
import csv
import glob
import os

import torch
import torchvision
from torchvision import transforms as T

from dit import DiT
from ema import LitEma
from fid_evaluation import FIDEvaluation
from model import RectifiedFlow
from sample_checkpoint import infer_model_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint FID on CIFAR-10.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--checkpoint-glob", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-fid-samples", type=int, default=5000)
    parser.add_argument("--sample-steps", type=int, default=25)
    parser.add_argument("--sample-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--stats-dir", type=str, default="./results/fid_stats")
    parser.add_argument("--output-csv", type=str, default="./results/checkpoint_fid.csv")
    parser.add_argument("--use-ema", action="store_true")
    return parser.parse_args()


def cycle(iterable):
    while True:
        for item in iterable:
            yield item


def build_model_from_checkpoint(checkpoint, device, use_ema):
    config = infer_model_config(checkpoint["model"])
    model = DiT(
        input_size=32,
        patch_size=config["patch_size"],
        in_channels=3,
        dim=config["dim"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        mlp_ratio=config["mlp_ratio"],
        num_register_tokens=config["num_register_tokens"],
        use_local_conv=config.get("use_local_conv", False),
        num_classes=10,
        learn_sigma=False,
        class_dropout_prob=0.1,
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    weight_type = "model"
    if use_ema and "ema" in checkpoint:
        model_ema = LitEma(model)
        model_ema.load_state_dict(checkpoint["ema"])
        model_ema.copy_to(model)
        weight_type = "ema"
    model.eval()
    return model, config, weight_type


def checkpoint_paths(args):
    paths = []
    if args.checkpoint:
        paths.append(args.checkpoint)
    if args.checkpoint_glob:
        paths.extend(glob.glob(args.checkpoint_glob))
    return sorted(dict.fromkeys(paths))


def main():
    args = parse_args()
    paths = checkpoint_paths(args)
    if not paths:
        raise ValueError("Provide --checkpoint or --checkpoint-glob.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=T.ToTensor(),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
    )
    real_dl = cycle(dataloader)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    rows = []
    for path in paths:
        print(f"Evaluating {path}")
        checkpoint = torch.load(path, map_location=device)
        model, config, weight_type = build_model_from_checkpoint(
            checkpoint, device, args.use_ema
        )
        sampler = RectifiedFlow(model, device=device)
        fid_eval = FIDEvaluation(
            args.batch_size,
            real_dl,
            sampler,
            stats_dir=args.stats_dir,
            device=device,
            num_fid_samples=args.num_fid_samples,
        )
        fid = fid_eval.fid_score(
            cfg_scale=args.cfg_scale,
            sample_steps=args.sample_steps,
            solver=args.sample_solver,
        )
        metadata = checkpoint.get("metadata", {})
        row = {
            "checkpoint": path,
            "fid": fid,
            "weight_type": weight_type,
            "cfg_scale": args.cfg_scale,
            "sample_steps": args.sample_steps,
            "sample_solver": args.sample_solver,
            "num_fid_samples": args.num_fid_samples,
            "model_size": config.get("model_size"),
            "dim": config.get("dim"),
            "depth": config.get("depth"),
            "patch_size": config.get("patch_size"),
            "use_local_conv": config.get("use_local_conv", False),
            "step": metadata.get("step"),
            "window_loss": metadata.get("window_loss"),
        }
        rows.append(row)
        print(f"FID={fid:.4f} for {path}")

    fieldnames = list(rows[0].keys())
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    best = min(rows, key=lambda row: row["fid"])
    print(f"Best FID checkpoint: {best['checkpoint']} | FID={best['fid']:.4f}")
    print(f"Saved results to {args.output_csv}")


if __name__ == "__main__":
    main()
