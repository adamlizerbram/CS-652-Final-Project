"""Gate shift vs. noise variance from repeated corruption draws on each episode's frozen first frame (StableVLA).

Run from stablevla/. Per frame: E0 = mean_k ||g_k - g_clean||^2 = shift^2 + var, with shift = mean_k g_k - g_clean.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
from libero.libero import benchmark

from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
from experiments.robot.libero.run_libero_eval_noise import GenerateConfig, initialize_model, prepare_observation
from experiments.robot.robot_utils import get_action, get_image_resize_size, set_seed_everywhere
from prismatic.util.temporal_gate import attach_gate_hook
from prismatic.util.temporal_smoothing import SpatialMedian

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from run_evals import MODELS, SUITES  # noqa: E402

DEFAULT_CONDITIONS = ["impulse_noise-s5", "impulse_noise-s5+smed3", "gaussian_noise-s5", "defocus_blur-s5"]


class GateReached(Exception):
    pass


def parse_condition(cond: str):
    base, _, filt = cond.partition("+")
    if base == "clean":
        return "impulse_noise", 0, filt
    corruption, severity = base.rsplit("-s", 1)
    return corruption, int(severity), filt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="spatial", choices=list(SUITES))
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--episodes", type=int, default=20, help="initial states per task")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "results/probe/gate_noise_draws.csv")
    args = parser.parse_args()

    cfg = GenerateConfig(
        pretrained_checkpoint=str(MODELS["stablevla"][args.suite]), task_suite_name=SUITES[args.suite],
        use_proprio=True, num_images_in_input=2, use_film=False, use_pro_version=True,
    )
    set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, _, processor = initialize_model(cfg)
    captured = {}

    def hook(gate):
        captured["gate"] = gate[0].float()
        raise GateReached  # the gate is all we need; skip the LLM and policy

    assert attach_gate_hook(model, hook) == 1
    resize_size = get_image_resize_size(cfg)
    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()

    def gate_of(obs, description, cond):
        corruption, severity, filt = parse_condition(cond)
        window = SpatialMedian(int(filt.removeprefix("smed"))) if filt else None
        observation, _ = prepare_observation(obs, resize_size, severity, corruption, window)
        try:
            get_action(cfg, model, observation, description, processor=processor, action_head=action_head,
                       proprio_projector=proprio_projector, use_film=False, use_minivlm=cfg.use_minivlm)
        except GateReached:
            return captured.pop("gate")
        raise RuntimeError("gate hook never fired")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    totals = {c: torch.zeros(3, dtype=torch.float64) for c in args.conditions}
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["suite", "task_id", "episode", "condition", "draws", "e0", "shift2", "var"])
        for task_id in range(task_suite.n_tasks):
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            env, description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            for ep in range(args.episodes):
                env.reset()
                obs = env.set_init_state(initial_states[ep])
                for _ in range(cfg.num_steps_wait):
                    obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
                clean = gate_of(obs, description, "clean")
                for cond in args.conditions:
                    g = torch.stack([gate_of(obs, description, cond) for _ in range(args.draws)])
                    e0 = float(((g - clean) ** 2).mean())
                    shift2 = float(((g.mean(0) - clean) ** 2).mean())
                    var = float(g.var(0, unbiased=False).mean())
                    totals[cond] += torch.tensor([e0, shift2, var], dtype=torch.float64)
                    writer.writerow([args.suite, task_id, ep, cond, args.draws, f"{e0:.6g}", f"{shift2:.6g}", f"{var:.6g}"])
            env.close()
            f.flush()
            print(f"task {task_id}: {args.episodes} frames", flush=True)

    for cond, (e0, shift2, var) in totals.items():
        print(f"{cond:28s} E0 {e0 / (10 * args.episodes):.3e}  shift share {shift2 / e0:.1%}  noise share {var / e0:.1%}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
