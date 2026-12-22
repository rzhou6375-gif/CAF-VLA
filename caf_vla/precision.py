import os


def enforce_strict_fp32_no_tf32():
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def peak10_milestones(total_steps: int) -> tuple[int, ...]:
    points = tuple(round((27 + 2 * j) * total_steps / 45) for j in range(10))
    if len(set(points)) != 10 or points[0] < 1:
        raise ValueError("Ten distinct checkpoints require a longer training schedule")
    return points
