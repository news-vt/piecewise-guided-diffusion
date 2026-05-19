"""
Unified entry point for all inverse-problem experiments.
Run from the `src` directory (same as the original main_*.py scripts).

Example:
  python main.py --problem inp1 --model uncond --t0 200
  python main.py --problem sr8 --model cond
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision.transforms.functional import to_pil_image

_SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SRC)

_cfg = OmegaConf.load(os.path.join(_SRC, "config", "config.yaml"))
for _key in ("guided_diff", "functions_inv", "functions_res", "utils", "results", "dataset"):
    sys.path.append(os.path.join(_SRC, _cfg.paths[_key]))

from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults
from Functions_inv import inverse_deg, deg_utils
from Functions_res import res_algos
from utils import util

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def resolve_input_dir(input_dir: str) -> str:
    return os.path.normpath(input_dir if os.path.isabs(input_dir) else os.path.join(_SRC, input_dir))


def discover_image_paths(input_dir: str) -> list[str]:
    """All supported images in ``input_dir``, sorted (1.jpg, 2.jpg, … then other names)."""
    d = resolve_input_dir(input_dir)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Input directory not found: {d}")
    names: list[str] = []
    for name in os.listdir(d):
        low = name.lower()
        if any(low.endswith(suf) for suf in _IMAGE_SUFFIXES):
            names.append(name)

    if not names:
        raise FileNotFoundError(
            f"No images (.jpg, .jpeg, .png, .webp) in {d}. Add files or set --input-dir."
        )

    def sort_key(n: str) -> tuple:
        stem, _ = os.path.splitext(n)
        return (0, int(stem)) if stem.isdigit() else (1, stem.lower())

    names.sort(key=sort_key)
    return [os.path.join(d, n) for n in names]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Piecewise-guided diffusion: one script for all problems and model types.")
    p.add_argument(
        "--problem",
        choices=("inp1", "inp2", "sr4", "sr8"),
        required=True,
        help="Inverse problem: inp1 / inp2 (inpainting), sr4 / sr8 (super-resolution).",
    )
    p.add_argument(
        "--model",
        choices=("uncond", "cond"),
        required=True,
        help="uncond: unconditional diffusion (class_uncond). cond: class-conditional (class_cond).",
    )
    p.add_argument(
        "--t0",
        type=int,
        default=None,
        help="Piecewise threshold T0. If omitted, you will be prompted (same as the original scripts).",
    )
    p.add_argument(
        "--input-dir",
        default="dataset/reference/dataset",
        help="Folder containing input images; all .jpg/.jpeg/.png/.webp files are used (sorted).",
    )
    p.add_argument(
        "--num-images",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N images after sorting (default: all files in the folder).",
    )
    return p.parse_args()


def load_diffusion_model(cfg, model: str, device: torch.device):
    model_config = model_and_diffusion_defaults()
    if model == "uncond":
        model_config.update(OmegaConf.to_container(cfg.model_setup, resolve=True))
        ckpt = os.path.join(_SRC, "models", "256x256_diffusion_uncond.pt")
    else:
        model_config.update(OmegaConf.to_container(cfg.model_setup_cc, resolve=True))
        ckpt = os.path.join(_SRC, "models", "256x256_diffusion.pt")

    m, diffusion = create_model_and_diffusion(**model_config)
    m.load_state_dict(dist_util.load_state_dict(ckpt, map_location="cpu"))
    m.to(device)
    return m, diffusion


def main():
    args = parse_args()
    cfg = _cfg

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    T_start = args.t0 if args.t0 is not None else int(input("Input the value of T0: "))
    print(f"problem={args.problem} model={args.model} T0={T_start} device={device}")

    result_subdir = "class_uncond" if args.model == "uncond" else "class_cond"
    output_dir = os.path.join(_SRC, "results", result_subdir, f"T{T_start}", args.problem)
    os.makedirs(output_dir, exist_ok=True)

    dist_util.setup_dist()
    logger.configure()

    model, diffusion = load_diffusion_model(cfg, args.model, device)
    print("model successfully loaded")

    scale = 0.01
    elapsed_time = 0.0

    label_tensor = None
    if args.model == "cond":
        label_path = os.path.join(_SRC, "dataset", "reference", "Info", "label_tensor.pt")
        label_tensor = torch.load(label_path, map_location="cpu").to(device)

    mask = None
    if args.problem == "inp1":
        mask = deg_utils.center_mask(256, 256, 128, device)
    elif args.problem == "inp2":
        mask = torch.load(os.path.join(_SRC, "Functions_inv", "random_mask.pt"), map_location="cpu")
        mask = torch.stack([mask, mask, mask], dim=0).to(device)

    image_paths = discover_image_paths(args.input_dir)
    if args.num_images is not None:
        image_paths = image_paths[: args.num_images]
    n = len(image_paths)
    if n == 0:
        raise RuntimeError("No images to process after applying --num-images.")

    print(f"Processing {n} image(s) from {resolve_input_dir(args.input_dir)}")

    if args.model == "cond" and label_tensor is not None and n > label_tensor.shape[0]:
        raise ValueError(
            f"Found {n} images but label_tensor has only {label_tensor.shape[0]} entries; "
            "add labels or use fewer images."
        )

    for idx, input_path in enumerate(tqdm(image_paths, unit="img")):
        output_path = os.path.join(output_dir, os.path.basename(input_path))

        x = util.image_load(input_path, device)

        if args.problem == "inp1":
            y = inverse_deg.inp1_deg(x, scale, device).reshape(1, -1)
        elif args.problem == "inp2":
            y = inverse_deg.inp2_deg(x, mask, scale, device).reshape(1, -1)
        elif args.problem == "sr4":
            y = inverse_deg.sr4_deg(x.reshape(-1), device)
            y = inverse_deg.add_noise(y, scale).reshape(1, -1)
        else:
            y = inverse_deg.sr8_deg(x.reshape(-1), device)
            y = inverse_deg.add_noise(y, scale).reshape(1, -1)

        label = None
        if args.model == "cond":
            label = torch.tensor([label_tensor[idx]], device=device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        if args.problem in ("inp1", "inp2"):
            if args.model == "uncond":
                x_recovered = res_algos.our_method_inp(
                    model, diffusion, 256, scale, y, 1, T_start, mask, device
                )
            else:
                x_recovered = res_algos.our_method_inp_cc(
                    model, diffusion, 256, scale, y, 1, T_start, mask, label, device
                )
        elif args.problem == "sr4":
            if args.model == "uncond":
                x_recovered = res_algos.our_method_sr(
                    model, diffusion, 256, scale, y, 1, T_start, 4, device
                )
            else:
                x_recovered = res_algos.our_method_sr_cc(
                    model, diffusion, 256, scale, y, 1, T_start, 4, label, device
                )
        else:
            if args.model == "uncond":
                x_recovered = res_algos.our_method_sr(
                    model, diffusion, 256, scale, y, 1, T_start, 8, device
                )
            else:
                x_recovered = res_algos.our_method_sr_cc(
                    model, diffusion, 256, scale, y, 1, T_start, 8, label, device
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_time += time.perf_counter() - start

        x_recovered = ((x_recovered + 1) / 2).clamp(0, 1)
        x_recovered = (x_recovered * 255).byte()
        to_pil_image(x_recovered.squeeze(0)).save(output_path)

    timing_path = os.path.join(output_dir, "elapsed_time.txt")
    with open(timing_path, "w") as f:
        f.write(str(elapsed_time / n))
    print(f"Saved outputs under {output_dir}")


if __name__ == "__main__":
    main()
