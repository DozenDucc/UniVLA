"""Convert raw LIBERO HDF5 demos to UniVLA's per-episode directory layout.

Input:  /home/ubuntu/main/data/libero_data/libero_90/*.hdf5  (one HDF5 per task,
        many demos per file with `data/demo_<i>/{actions,obs/agentview_rgb,
        obs/eye_in_hand_rgb}` and 128x128 RGB).

Output: /home/ubuntu/UniVLA_assets/processed_data/libero_90/<scene_dir>/
            images/<frame>.jpg            (agentview, third-person)
            gripper_images/<frame>.jpg    (eye_in_hand, wrist)
            actions/<frame>.npy           (7-D action)
            instruction.txt               (task language string)

This mirrors the per-episode layout produced by tools/process/libero_process.py
from the openvla TFDS dataset, so downstream VQ extraction and pickle generation
work unchanged.
"""

import argparse
import json
import os
import os.path as osp
import re

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


def task_instruction_from_hdf5(f):
    """Pull the language instruction from `data` group attrs.

    LIBERO HDF5 stores it under `data.attrs['problem_info']` as a JSON string
    with key `language_instruction` — this matches what openvla's
    modified_libero_rlds exposes as `step['language_instruction']`.
    """
    info = json.loads(f["data"].attrs["problem_info"])
    return info["language_instruction"]


def main(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    hdf5_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".hdf5"))
    assert hdf5_files, f"no .hdf5 files under {input_dir}"

    print(f"Found {len(hdf5_files)} HDF5 task files in {input_dir}")
    total_episodes = 0

    for fname in tqdm(hdf5_files, desc="Tasks", unit="task"):
        task_path = osp.join(input_dir, fname)
        task_id = fname[: -len("_demo.hdf5")] if fname.endswith("_demo.hdf5") else fname[:-5]

        with h5py.File(task_path, "r") as f:
            instr = task_instruction_from_hdf5(f)
            data = f["data"]
            demo_keys = sorted(data.keys(), key=lambda s: int(re.findall(r"\d+", s)[0]))
            for demo_key in demo_keys:
                demo = data[demo_key]
                actions = np.asarray(demo["actions"])
                agent = np.asarray(demo["obs/agentview_rgb"])
                wrist = np.asarray(demo["obs/eye_in_hand_rgb"])
                T = actions.shape[0]
                assert agent.shape[0] == T == wrist.shape[0], (
                    f"frame count mismatch in {fname}/{demo_key}"
                )

                scene_name = f"{task_id}__{demo_key}"
                scene_dir = osp.join(output_dir, scene_name)
                if osp.isdir(scene_dir) and osp.exists(osp.join(scene_dir, "instruction.txt")):
                    # already processed — skip for resumability
                    continue
                img_dir = osp.join(scene_dir, "images")
                wrist_dir = osp.join(scene_dir, "gripper_images")
                act_dir = osp.join(scene_dir, "actions")
                os.makedirs(img_dir, exist_ok=True)
                os.makedirs(wrist_dir, exist_ok=True)
                os.makedirs(act_dir, exist_ok=True)

                # LIBERO HDF5 uses opengl image convention (rotated 180 vs.
                # the simulator's runtime obs). modified_libero_rlds and
                # openpi/lerobot both apply both-axis flips so the policy
                # trains on upright frames matching what the simulator
                # produces at eval time.
                agent = agent[:, ::-1, ::-1, :]
                wrist = wrist[:, ::-1, ::-1, :]

                for i in range(T):
                    Image.fromarray(agent[i]).save(osp.join(img_dir, f"{i}.jpg"))
                    Image.fromarray(wrist[i]).save(osp.join(wrist_dir, f"{i}.jpg"))
                    np.save(osp.join(act_dir, f"{i}.npy"), actions[i].astype(np.float32))

                with open(osp.join(scene_dir, "instruction.txt"), "w") as g:
                    g.write(instr)
                total_episodes += 1

    print(f"Wrote {total_episodes} new episodes to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="/home/ubuntu/main/data/libero_data/libero_90",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/ubuntu/UniVLA_assets/processed_data/libero_90",
    )
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)
