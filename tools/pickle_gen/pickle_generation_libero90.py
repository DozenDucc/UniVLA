"""Build the training pickle for UniVLA SFT on libero_90.

Adapted from `pickle_generation_libero.py`:
  - reads from our libero_90 paths
  - writes a single pickle and matching norm_stats.json
  - same per-scene record schema: {text, image, action, gripper_image}
    where image/gripper_image are lists of paths to per-frame VQ token .npy files
"""

import argparse
import os
import os.path as osp
import pickle
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, "/home/ubuntu/UniVLA")
from train.dataset.normalize_pi0 import RunningStats, save  # noqa: E402


def sort_by_int(filename):
    return int(osp.splitext(filename)[0])


def main(scenes_root, agent_codes_root, wrist_codes_root, output_pickle, normalizer_dir, min_frames):
    os.makedirs(osp.dirname(output_pickle), exist_ok=True)
    os.makedirs(normalizer_dir, exist_ok=True)

    records = []
    skipped = []
    for scene in tqdm(sorted(os.listdir(scenes_root))):
        scene_dir = osp.join(scenes_root, scene)
        instr_path = osp.join(scene_dir, "instruction.txt")
        action_dir = osp.join(scene_dir, "actions")
        agent_dir = osp.join(agent_codes_root, scene)
        wrist_dir = osp.join(wrist_codes_root, scene)
        if not (osp.exists(instr_path) and osp.isdir(action_dir) and osp.isdir(agent_dir) and osp.isdir(wrist_dir)):
            skipped.append((scene, "missing dirs"))
            continue

        with open(instr_path, "r") as f:
            text = f.read().strip()

        action_files = sorted(os.listdir(action_dir), key=sort_by_int)
        agent_files = sorted(os.listdir(agent_dir), key=sort_by_int)
        wrist_files = sorted(os.listdir(wrist_dir), key=sort_by_int)
        n = min(len(action_files), len(agent_files), len(wrist_files))
        if n < min_frames:
            skipped.append((scene, f"too short ({n})"))
            continue
        # Truncate any straggler frames so the three arrays align 1:1.
        if not (len(action_files) == len(agent_files) == len(wrist_files)):
            action_files = action_files[:n]
            agent_files = agent_files[:n]
            wrist_files = wrist_files[:n]

        actions = np.stack([np.load(osp.join(action_dir, f)) for f in action_files], axis=0).astype(np.float32)

        records.append({
            "text": text,
            "image": [osp.join(agent_dir, f) for f in agent_files],
            "action": actions,
            "gripper_image": [osp.join(wrist_dir, f) for f in wrist_files],
        })

    print(f"kept {len(records)} scenes, skipped {len(skipped)}")
    if skipped:
        print("first 5 skipped:", skipped[:5])
    if not records:
        raise SystemExit("no scenes survived filtering")

    # Action normalization (q01/q99 → [-1, 1]).
    normalizer = RunningStats()
    all_actions = np.concatenate([r["action"] for r in records], axis=0)
    normalizer.update(all_actions)
    stats = normalizer.get_statistics()
    print("action mean :", np.round(stats.mean, 4))
    print("action std  :", np.round(stats.std, 4))
    print("action q01  :", np.round(stats.q01, 4))
    print("action q99  :", np.round(stats.q99, 4))

    span = (stats.q99 - stats.q01)
    span = np.where(np.abs(span) < 1e-8, 1.0, span)
    for r in records:
        r["action"] = np.clip(2 * (r["action"] - stats.q01) / span - 1, -1, 1).astype(np.float32)

    with open(output_pickle, "wb") as f:
        pickle.dump(records, f)
    print(f"wrote pickle → {output_pickle}  ({len(records)} scenes)")

    # Save under key "libero" — matches what evaluate_libero_emu.py expects so we can
    # reuse the eval script's denormalization path without modification.
    save(normalizer_dir, {"libero": stats})
    print(f"wrote norm_stats.json → {normalizer_dir}/norm_stats.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes_root", default="/home/ubuntu/UniVLA_assets/processed_data/libero_90")
    parser.add_argument("--agent_codes_root", default="/home/ubuntu/UniVLA_assets/processed_data/libero_90_codes_200")
    parser.add_argument("--wrist_codes_root", default="/home/ubuntu/UniVLA_assets/processed_data/libero_90_gripper_codes_200")
    parser.add_argument("--output_pickle", default="/home/ubuntu/UniVLA_assets/meta/libero_90_norm.pkl")
    parser.add_argument("--normalizer_dir", default="/home/ubuntu/UniVLA_assets/normalizer/libero_90")
    parser.add_argument("--min_frames", type=int, default=8)
    args = parser.parse_args()
    main(
        args.scenes_root,
        args.agent_codes_root,
        args.wrist_codes_root,
        args.output_pickle,
        args.normalizer_dir,
        args.min_frames,
    )
