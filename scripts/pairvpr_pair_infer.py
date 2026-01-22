#!/usr/bin/env python3

import argparse
import os
from pathlib import Path
import sys
from typing import Optional

import torch
from PIL import Image
import torchvision.transforms as T
from omegaconf import OmegaConf

root_dir = Path(__file__).resolve().parents[1]
sys.path.append(str(root_dir))

def build_cfg(default_cfg, config_path: Optional[str]):
    default_cfg = OmegaConf.create(default_cfg)
    if config_path:
        loaded_cfg = OmegaConf.load(config_path)
        return OmegaConf.merge(default_cfg, loaded_cfg)
    return default_cfg


def build_transform(img_res: int):
    return T.Compose([
        T.Resize((img_res, img_res), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_image(path: str, transform: T.Compose):
    image = Image.open(path).convert("RGB")
    return transform(image)


def load_state_dict(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            return checkpoint["model"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def main():
    parser = argparse.ArgumentParser("PairVPR pair inference")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (.pth)")
    parser.add_argument("--image-a", required=True, help="Path to first image")
    parser.add_argument("--image-b", required=True, help="Path to second image")
    parser.add_argument("--config-file", default=None, help="Optional config yaml to override defaults")
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:N (default: auto)")
    parser.add_argument(
        "--disable-xformers",
        action="store_true",
        help="Disable xFormers attention (workaround for unsupported GPUs)",
    )
    args = parser.parse_args()

    if args.disable_xformers:
        os.environ["XFORMERS_DISABLED"] = "1"

    from pairvpr.configs import pairvpr_speed
    from pairvpr.models.pairvpr import PairVPRNet
    from pairvpr.models.tools.pos_embed import interpolate_pos_embed

    cfg = build_cfg(pairvpr_speed, args.config_file)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    state_dict = load_state_dict(args.checkpoint)
    model = PairVPRNet(cfg)
    interpolate_pos_embed(cfg, model, state_dict)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    transform = build_transform(cfg.augmentation.img_res)
    img_a = load_image(args.image_a, transform).unsqueeze(0).to(device)
    img_b = load_image(args.image_b, transform).unsqueeze(0).to(device)

    with torch.no_grad():
        feat_a, _ = model(img_a, None, mode="global")
        feat_b, _ = model(img_b, None, mode="global")
        score_ab = model(feat_a, feat_b, mode="pairvpr")
        score_ba = model(feat_b, feat_a, mode="pairvpr")
        score = (score_ab + score_ba) / 2.0

    logit_ab = score_ab.item()
    logit_ba = score_ba.item()
    logit_sym = score.item()
    similarity = torch.sigmoid(score).item()
    difference = 1.0 - similarity

    print(f"logit_ab: {logit_ab:.6f}")
    print(f"logit_ba: {logit_ba:.6f}")
    print(f"logit_sym: {logit_sym:.6f}")
    print(f"similarity_prob: {similarity:.6f}")
    print(f"difference: {difference:.6f}")


if __name__ == "__main__":
    main()
