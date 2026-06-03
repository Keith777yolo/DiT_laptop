import argparse
import os

import torch
from torchvision.utils import make_grid, save_image

from dit import DiT
from ema import LitEma
from model import RectifiedFlow
from train import MODEL_PRESETS, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Sample CIFAR-10 images from a DiT checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model-size", choices=MODEL_PRESETS.keys(), default="tiny")
    parser.add_argument("--cfg-scales", type=float, nargs="+", default=[1.0, 2.5, 5.0])
    parser.add_argument("--sample-steps", type=int, default=25)
    parser.add_argument("--sample-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--sample-n-per-class", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="samples")
    parser.add_argument("--use-ema", action="store_true")
    return parser.parse_args()


def resolve_model_config(args):
    config = load_config(args.config)
    preset_name = config.get("model_size", args.model_size)
    if preset_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset: {preset_name}")
    resolved = {**MODEL_PRESETS[preset_name], **config}
    resolved["model_size"] = preset_name
    return resolved


def infer_model_config(state_dict):
    dim = state_dict["register_tokens"].shape[1]
    depth = max(
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("blocks.") and key.split(".")[1].isdigit()
    ) + 1
    patch_size = state_dict["x_embedder.proj.weight"].shape[-1]
    num_register_tokens = state_dict["register_tokens"].shape[0]
    use_local_conv = any(".local_conv." in key for key in state_dict)

    matched_preset = None
    for name, preset in MODEL_PRESETS.items():
        if (
            preset["dim"] == dim
            and preset["depth"] == depth
            and preset["patch_size"] == patch_size
            and preset["num_register_tokens"] == num_register_tokens
            and preset.get("use_local_conv", False) == use_local_conv
        ):
            matched_preset = name
            break

    if matched_preset is not None:
        return {**MODEL_PRESETS[matched_preset], "model_size": matched_preset}

    return {
        "model_size": "custom",
        "dim": dim,
        "depth": depth,
        "num_heads": max(dim // 64, 1),
        "patch_size": patch_size,
        "mlp_ratio": 4.0,
        "num_register_tokens": num_register_tokens,
        "use_local_conv": use_local_conv,
    }


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device)
    checkpoint_config = infer_model_config(checkpoint["model"])
    requested_config = resolve_model_config(args)
    config = checkpoint_config
    if requested_config["model_size"] != checkpoint_config["model_size"]:
        print(
            "Requested config does not match checkpoint; "
            f"using inferred checkpoint config: {checkpoint_config}"
        )
    os.makedirs(args.output_dir, exist_ok=True)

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

    key = "model"
    model.load_state_dict(checkpoint["model"])
    if args.use_ema and "ema" in checkpoint:
        model_ema = LitEma(model)
        model_ema.load_state_dict(checkpoint["ema"])
        model_ema.copy_to(model)
        key = "ema"
    model.eval()

    sampler = RectifiedFlow(model, device=device)
    for cfg_scale in args.cfg_scales:
        samples = sampler.sample_each_class(
            args.sample_n_per_class,
            cfg_scale=cfg_scale,
            sample_steps=args.sample_steps,
            solver=args.sample_solver,
            return_all_steps=False,
        )
        grid = make_grid(samples, nrow=args.sample_n_per_class)
        path = os.path.join(args.output_dir, f"cfg{cfg_scale}_{key}.png")
        save_image(grid, path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
