"""Per-stage corruption distortion (encoder, projector, LLM states, actions) at each episode's first call, per model.

Run from stablevla/. `scene` divides by the clean distance to a neighboring initial state, so stages share one scale.
"""

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from libero.libero import benchmark

from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
from experiments.robot.libero.run_libero_eval_noise import (
    GenerateConfig,
    disable_ib_branch,
    initialize_model,
    prepare_observation,
)
from experiments.robot.robot_utils import get_action, get_image_resize_size, set_seed_everywhere
from prismatic.util.temporal_smoothing import SpatialMedian

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from run_evals import MODELS, SUITES  # noqa: E402

DEFAULT_CONDITIONS = ["clean", "impulse_noise-s5", "impulse_noise-s5+smed3", "gaussian_noise-s5", "defocus_blur-s5"]
STAGES = ["encoder", "projector", "llm", "action"]


class Capture:
    def __init__(self, model, action_head):
        self.out = {}
        model.vision_backbone.register_forward_hook(lambda m, i, o: self.out.__setitem__("encoder", o.float().cpu()))
        model.projector.register_forward_hook(lambda m, i, o: self.out.__setitem__("projector", o.float().cpu()))
        predict = action_head.predict_action

        def wrapped(hidden, *args, **kwargs):
            self.out["llm"] = hidden.float().cpu()
            return predict(hidden, *args, **kwargs)

        action_head.predict_action = wrapped


def parse_condition(cond: str):
    base, _, filt = cond.partition("+")
    if base == "clean":
        return "impulse_noise", 0, filt
    corruption, severity = base.rsplit("-s", 1)
    return corruption, int(severity), filt


def probe(model_name: str, suite: str, conditions: list[str], episodes: int, ib_off: bool, writer) -> None:
    cfg = GenerateConfig(
        pretrained_checkpoint=str(MODELS[model_name][suite]), task_suite_name=SUITES[suite],
        use_proprio=True, num_images_in_input=2, use_film=False, use_pro_version=True,
    )
    set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, _, processor = initialize_model(cfg)
    if ib_off:
        disable_ib_branch(model)
    label = model_name + ("-ib-off" if ib_off else "")
    cap = Capture(model, action_head)
    resize_size = get_image_resize_size(cfg)
    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()

    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)

        def forward(obs, cond):
            corruption, severity, filt = parse_condition(cond)
            window = SpatialMedian(int(filt.removeprefix("smed"))) if filt else None
            observation, _ = prepare_observation(obs, resize_size, severity, corruption, window)
            cap.out.clear()
            actions = get_action(cfg, model, observation, description, processor=processor, action_head=action_head,
                                 proprio_projector=proprio_projector, use_film=False, use_minivlm=cfg.use_minivlm)
            return {**cap.out, "action": torch.from_numpy(np.stack(actions)).float()}

        noise, scene, prev = [], {}, None
        for ep in range(episodes):
            env.reset()
            obs = env.set_init_state(initial_states[ep])
            for _ in range(cfg.num_steps_wait):
                obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            clean = forward(obs, "clean")
            if prev is not None:
                scene[ep] = {s: float((clean[s] - prev[s]).norm()) for s in STAGES}
                scene.setdefault(0, scene[1])
            for cond in conditions:
                out = forward(obs, cond)
                for s in STAGES:
                    d = float((out[s] - clean[s]).norm())
                    noise.append((ep, cond, s, d, d / float(clean[s].norm())))
            prev = clean
        env.close()
        for ep, cond, s, d, rel in noise:
            writer.writerow([label, suite, task_id, ep, cond, s, f"{rel:.6g}", f"{d / scene[ep][s]:.6g}"])
        print(f"{label} {suite} task {task_id}: {episodes} episodes", flush=True)

    del model, action_head, proprio_projector, processor, cap
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES))
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--episodes", type=int, default=20, help="initial states per task (>= 2)")
    parser.add_argument("--ib-off-too", action="store_true", help="also probe StableVLA with the IB branch off")
    parser.add_argument("--out", type=Path, default=ROOT / "results/probe/stage_distortion.csv")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("--episodes must be >= 2: scene distance needs a neighboring initial state")

    runs = [(m, s, False) for s in args.suites for m in args.models]
    if args.ib_off_too:
        runs += [("stablevla", s, True) for s in args.suites]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "suite", "task_id", "episode", "condition", "stage", "rel", "scene"])
        for model_name, suite, ib_off in runs:
            probe(model_name, suite, args.conditions, args.episodes, ib_off, writer)
            f.flush()
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
