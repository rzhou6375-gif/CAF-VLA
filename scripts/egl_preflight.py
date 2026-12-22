import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np


def installed_git_commits(environment):
    package = {"train": "csdw", "rua": "sam3"}.get(environment)
    if not package:
        return {}
    metadata = importlib.metadata.distribution(package).read_text("direct_url.json")
    vcs = json.loads(metadata or "{}").get("vcs_info", {})
    commit = vcs.get("commit_id", "")
    project = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    if (vcs.get("vcs") != "git" or len(commit) != 40 or not any(
            f"{package} @ git+" in line and f".git@{commit}" in line for line in project.splitlines()
    )):
        raise ValueError(f"Unverified installed revision for {package}")
    return {package: commit}


def verify_torch_build(torch, torchvision):
    tag = os.environ.get("CAF_TORCH_CUDA", "cu129")
    if tag not in {"cu124", "cu126", "cu128", "cu129"}:
        raise ValueError("Unsupported CAF_TORCH_CUDA")
    versions = ("2.6.0", "0.21.0") if tag == "cu124" else ("2.8.0", "0.23.0")
    assert torch.__version__ == versions[0] + "+" + tag
    assert torchvision.__version__ == versions[1] + "+" + tag
    assert torch.version.cuda == "12." + tag[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["mg", "rc"], required=True)
    args = parser.parse_args()
    import torch
    import torchvision
    import mujoco

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    verify_torch_build(torch, torchvision)
    if args.suite == "mg":
        import robosuite
        import mimicgen

        assert mujoco.__version__ == "2.3.2"
        for robot in ("Panda", "Sawyer"):
            env = robosuite.make(
                "Lift", robots=robot, has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False
            )
            try:
                env.reset()
                rgb = env.sim.render(camera_name="agentview", height=64, width=64)
                assert rgb.shape == (64, 64, 3) and np.std(rgb) > 0
            finally:
                env.close()
    else:
        from caf_vla.robocasa_adapter import create_eval_env, RC_CAMERAS

        assert mujoco.__version__ == "3.2.6"
        env = create_eval_env("OpenDrawer", 42)
        try:
            env.reset()
            for view in RC_CAMERAS:
                rgb = env.sim.render(camera_name=view, height=256, width=256)
                assert rgb.shape == (256, 256, 3) and np.std(rgb) > 0
        finally:
            env.close()


if __name__ == "__main__":
    main()
