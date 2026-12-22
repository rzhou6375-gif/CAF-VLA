from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from caf_vla.build_pack import MG12_TASKS, build_pack, score_pack
from caf_vla.robocasa_adapter import RC24_TASKS, tasks_for_mode


def materialize_task_pack(task, raw_dir, out_root, **options):
    if task not in MG12_TASKS:
        raise ValueError(task)
    return build_pack(raw_dir, Path(out_root) / task, [task], **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path)
    parser.add_argument("--out_root", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=MG12_TASKS)
    parser.add_argument("--rc-mode", choices=("rc24", "rc10"))
    parser.add_argument("--rc-task", choices=RC24_TASKS)
    parser.add_argument("--rc-action-mode", choices=("7d", "12d"), default="12d")
    parser.add_argument("--render_rgb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--num_egl_gpus", type=int, default=1)
    parser.add_argument("--defer_csdw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--score_pack", type=Path)
    args = parser.parse_args()
    if args.score_pack:
        score_pack(args.score_pack)
        return
    if not args.raw_dir or not args.out_root:
        parser.error("Materialization requires --raw_dir and --out_root")
    options = dict(
        render_rgb=args.render_rgb,
        workers=args.workers,
        num_egl_gpus=args.num_egl_gpus,
        defer_csdw=args.defer_csdw,
    )
    if sum(map(bool, (args.rc_mode, args.rc_task, args.tasks))) > 1:
        parser.error("Choose only one of --rc-mode, --rc-task and --tasks")
    targets = [args.rc_task or args.rc_mode] if args.rc_task or args.rc_mode else args.tasks or MG12_TASKS
    for name in targets:
        dest = args.out_root / name
        if args.rc_mode or args.rc_task:
            result = build_pack(
                args.raw_dir,
                dest,
                [args.rc_task] if args.rc_task else tasks_for_mode(args.rc_mode),
                kitchen=True,
                action_dim=int(args.rc_action_mode[:-1]),
                **options,
            )
        else:
            result = materialize_task_pack(name, args.raw_dir, args.out_root, **options)
        print(result, flush=True)
        if args.defer_csdw:
            print(f".venv_train/bin/python -m scripts.materialize_packs --score_pack {shlex.quote(str(dest))}", flush=True)


if __name__ == "__main__":
    main()
