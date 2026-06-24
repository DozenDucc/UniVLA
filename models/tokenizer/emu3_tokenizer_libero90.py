"""Emu3 VQ token extraction for the libero_90 processed dataset.

Adapted from `emu3_tokenizer.py` to:
  - point at our local Emu3-VisionTokenizer checkpoint and libero_90 paths
  - take (rank, world_size, view) on the command line so a launcher can shard
    across whatever GPUs are free
  - encode in real batches (not 1 frame at a time) for throughput
  - skip episodes whose token folder already exists, so it's resumable

Output format matches what `tools/pickle_gen/pickle_generation_libero.py`
expects: one `.npy` file per frame, sorted numerically, each of shape
`[1, H_tok, W_tok]` (the leading batch dim is preserved because the dataset
loader stacks frames along that dimension).
"""

import argparse
import os
import os.path as osp
import re
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel


VISION_TOKENIZER = "/home/ubuntu/UniVLA_assets/checkpoints/Emu3-VisionTokenizer"
DATA_ROOT = "/home/ubuntu/UniVLA_assets/processed_data/libero_90"
OUT_AGENT = "/home/ubuntu/UniVLA_assets/processed_data/libero_90_codes_200"
OUT_WRIST = "/home/ubuntu/UniVLA_assets/processed_data/libero_90_gripper_codes_200"
SIZE = (200, 200)
MIN_PIXELS = 128 * 128
ENCODE_BATCH = 16


def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def encode_episode(image_dir, out_dir, model, processor, batch_size=ENCODE_BATCH):
    os.makedirs(out_dir, exist_ok=True)
    frame_files = sorted(os.listdir(image_dir), key=natural_sort_key)
    todo = []
    for fname in frame_files:
        stem = osp.splitext(fname)[0]
        out_path = osp.join(out_dir, f"{stem}.npy")
        if not osp.exists(out_path):
            todo.append((fname, out_path))
    if not todo:
        return 0

    written = 0
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        imgs = [Image.open(osp.join(image_dir, f)).resize(SIZE) for f, _ in chunk]
        pixels = processor(imgs, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            codes = model.encode(pixels)  # [B, H_tok, W_tok]
        codes_np = codes.detach().cpu().numpy()
        for i, (_, out_path) in enumerate(chunk):
            np.save(out_path, codes_np[i : i + 1])
            written += 1
    return written


def main(rank, world_size, view):
    assert view in ("images", "gripper_images"), view
    out_root = OUT_AGENT if view == "images" else OUT_WRIST
    os.makedirs(out_root, exist_ok=True)

    model = AutoModel.from_pretrained(VISION_TOKENIZER, trust_remote_code=True).eval().cuda()
    processor = AutoImageProcessor.from_pretrained(VISION_TOKENIZER, trust_remote_code=True)
    processor.min_pixels = MIN_PIXELS

    episodes = sorted(os.listdir(DATA_ROOT))
    shard = episodes[rank::world_size]
    print(
        f"[rank {rank}/{world_size}] view={view} processing {len(shard)} episodes "
        f"(of {len(episodes)} total)",
        flush=True,
    )

    for ep in tqdm(shard, desc=f"rank{rank}/{view}"):
        in_dir = osp.join(DATA_ROOT, ep, view)
        out_dir = osp.join(out_root, ep)
        if not osp.isdir(in_dir):
            continue
        # Resumability: full skip if target frame count matches input frame count.
        if osp.isdir(out_dir):
            n_in = len(os.listdir(in_dir))
            n_out = len(os.listdir(out_dir))
            if n_out >= n_in:
                continue
        encode_episode(in_dir, out_dir, model, processor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world_size", type=int, required=True)
    parser.add_argument("--view", required=True, choices=["images", "gripper_images"])
    args = parser.parse_args()
    main(args.rank, args.world_size, args.view)
