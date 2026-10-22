"""Run LIBERO evals (model x suite x condition) as parallel processes on one GPU.

Run inside the stablevla env, in tmux. Finished jobs are skipped on rerun, so a crash only loses in-flight jobs.
Extra eval flags go after `--`, e.g. `-- --seed 8`. Several variants share one runner (and its job cap) via repeated
`--variant TAG "FLAGS"`, e.g. `--variant pix-k4 "--pixel_smooth_k 4" --variant fema-k4 "--feature_ema_k 4"`.
"""

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = "experiments/robot/libero/run_libero_eval_noise.py"
CKPT = ROOT / "checkpoints"
MODELS = {
    "stablevla": {"spatial": CKPT / "stablevla/spatial", "long": CKPT / "stablevla/long"},
    "vla-adapter-pro": {
        "spatial": CKPT / "vla-adapter/LIBERO-Spatial-Pro",
        "long": CKPT / "vla-adapter/LIBERO-Long-Pro",
    },
}
SUITES = {"spatial": "libero_spatial", "long": "libero_10"}
TASKS_PER_SUITE = 10
# Two resampled per frame (noise), two fixed given the image; imagecorruptions' fog is resampled too.
CORRUPTIONS = ["gaussian_noise", "impulse_noise", "defocus_blur", "jpeg_compression"]
DEFAULT_CONDITIONS = ["clean"] + [f"{c}-s{s}" for c in CORRUPTIONS for s in (3, 5)]
EPISODE_RE = re.compile(r"EPISODE_RESULT task_id=(\d+) episode=(\d+) success=(\d) steps=(\d+)")
GATE_RE = re.compile(r"GATE_STATS task_id=(\d+) episode=(\d+) calls=(\d+) openness=(\S+) variation=(\S+)")
META_FIELDS = ["model", "suite", "condition", "trials", "tag"]


@dataclass
class Job:
    model: str
    suite: str
    condition: str
    trials: int
    tag: str
    flags: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return "_".join(filter(None, [self.model, self.suite, self.condition, f"n{self.trials}", self.tag]))

    @property
    def log_dir(self) -> Path:
        return ROOT / "logs/eval" / self.name

    @property
    def result_csv(self) -> Path:
        return ROOT / "results/eval" / f"{self.name}.csv"

    def command(self, passthrough: list[str]) -> list[str]:
        corruption, severity = ("impulse_noise", 0) if self.condition == "clean" else self.condition.rsplit("-s", 1)
        videos = [] if "--save_rollout_videos" in (*self.flags, *passthrough) else ["--save_rollout_videos", "False"]
        return [
            sys.executable, EVAL_SCRIPT,
            "--pretrained_checkpoint", str(MODELS[self.model][self.suite]),
            "--task_suite_name", SUITES[self.suite],
            "--num_trials_per_task", str(self.trials),
            "--corruption_type", corruption,
            "--corruption_severity", str(severity),
            "--use_proprio", "True",
            "--num_images_in_input", "2",
            "--use_film", "False",
            "--use_pro_version", "True",
            *videos,
            "--local_log_dir", str(self.log_dir),
            "--run_id_note", self.name,
            *self.flags,
            *passthrough,
        ]


def parse_episodes(job: Job) -> list[dict]:
    # Newest eval log only: a rerun after a crash leaves the partial log behind.
    logs = sorted(job.log_dir.glob("EVAL-*.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return []
    text = logs[-1].read_text()
    meta = {f: getattr(job, f) for f in META_FIELDS}
    # Gate stats exist only for models with an IB gate (StableVLA); blank otherwise.
    gates = {(t, e): (c, o, v) for t, e, c, o, v in GATE_RE.findall(text)}
    return [
        {**meta, "task_id": int(t), "episode": int(e), "success": int(s), "steps": int(n),
         **dict(zip(["gate_calls", "gate_openness", "gate_variation"], gates.get((t, e), ("", "", ""))))}
        for t, e, s, n in EPISODE_RE.findall(text)
    ]


def finish(job: Job, returncode: int, minutes: float) -> bool:
    rows = parse_episodes(job)
    subset = "--episodes" in job.flags
    expected = len(job.flags[job.flags.index("--episodes") + 1].split(",")) if subset else TASKS_PER_SUITE * job.trials
    if returncode != 0 or len(rows) != expected:
        print(f"FAILED {job.name}: exit {returncode}, {len(rows)}/{expected} episodes; see {job.log_dir}/stdout.log")
        return False
    if subset:  # reruns of episodes already in a full CSV; keep them out of results/eval
        print(f"done   {job.name}: {len(rows)} episodes rerun, {minutes:.0f} min")
        return True
    job.result_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(job.result_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rate = sum(r["success"] for r in rows) / len(rows)
    print(f"done   {job.name}: {rate:.1%} ({len(rows)} episodes, {minutes:.0f} min)")
    return True


def detect_devices() -> list[str | None]:
    # One CUDA process can use only one MIG slice, so each job is pinned to one by UUID.
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return [None]
    mig = re.findall(r"UUID: (MIG-[^)]+)", listing)
    return mig or re.findall(r"UUID: (GPU-[^)]+)", listing) or [None]


def print_status(jobs: list[Job]) -> None:
    for job in jobs:
        expected = TASKS_PER_SUITE * job.trials
        if job.result_csv.exists():
            with open(job.result_csv) as f:
                s = [int(r["success"]) for r in csv.DictReader(f)]
            print(f"done     {job.name}: {sum(s) / len(s):.1%}")
            continue
        logs = sorted(job.log_dir.glob("EVAL-*.txt"), key=lambda p: p.stat().st_mtime)
        rows = parse_episodes(job)
        if not rows:
            print(f"pending  {job.name}")
            continue
        rate = sum(r["success"] for r in rows) / len(rows)
        idle = (time.time() - logs[-1].stat().st_mtime) / 60
        print(f"partial  {job.name}: {len(rows)}/{expected} episodes, {rate:.1%} so far, last update {idle:.0f} min ago")


def write_summary() -> None:
    groups: dict[tuple, list[int]] = {}
    for path in sorted((ROOT / "results/eval").glob("*.csv")):
        if path.name == "summary.csv":
            continue
        with open(path) as f:
            for row in csv.DictReader(f):
                groups.setdefault(tuple(row[k] for k in META_FIELDS), []).append(int(row["success"]))
    out = ROOT / "results/eval/summary.csv"
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*META_FIELDS, "n", "successes", "rate", "se"])
        for key, s in sorted(groups.items()):
            p = sum(s) / len(s)
            writer.writerow([*key, len(s), sum(s), f"{p:.4f}", f"{(p * (1 - p) / len(s)) ** 0.5:.4f}"])
    print(f"summary -> {out}")


def main() -> None:
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES))
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS, help="'clean' or '<corruption>-s<severity>'")
    parser.add_argument("--trials", type=int, default=20, help="episodes per task (paper: 50)")
    parser.add_argument("--tag", default="", help="suffix for variant runs, e.g. ema-k4")
    parser.add_argument("--variant", nargs=2, action="append", metavar=("TAG", "FLAGS"),
                        help="repeatable; replaces --tag; FLAGS go to the eval script for this variant only")
    parser.add_argument("--device-offset", type=int, default=0,
                        help="start on the Nth device; runners don't see each other's jobs, so give a second runner free slices")
    parser.add_argument("--jobs-per-device", type=int, default=2, help="~4.2 GB GPU memory per job; a 1g.10gb slice fits 2")
    parser.add_argument("--max-jobs", type=int, default=3, help="total cap; each job needs ~4 GB RAM, so 16 GB fits 3")
    parser.add_argument("--threads-per-job", type=int, default=2)
    parser.add_argument("--stagger", type=int, default=90, help="seconds between job starts")
    parser.add_argument("--force", action="store_true", help="rerun jobs that already have results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true", help="show progress of the selected jobs and exit")
    args = parser.parse_args(argv)

    if args.variant and args.tag:
        parser.error("use --tag or --variant, not both")
    variants = [(tag, tuple(shlex.split(flags))) for tag, flags in args.variant or [(args.tag, "")]]
    jobs = [
        Job(m, s, c, args.trials, tag, flags)
        for tag, flags in variants for m in args.models for s in args.suites for c in args.conditions
    ]
    if args.status:
        print_status(jobs)
        return
    pending = [j for j in jobs if args.force or not j.result_csv.exists()]
    devices = detect_devices()
    devices = devices[args.device_offset % len(devices):] + devices[: args.device_offset % len(devices)]
    parallel = min(args.jobs_per_device * len(devices), args.max_jobs or len(pending) or 1)
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, {len(pending)} to run")
    print(f"{len(devices)} device(s), up to {args.jobs_per_device} jobs each, {parallel} at a time")
    if args.dry_run:
        for j in pending:
            print(" ".join(j.command(passthrough)))
        return

    env = os.environ.copy()
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"]:
        env[var] = str(args.threads_per_job)

    running: dict[subprocess.Popen, tuple[Job, str | None, float]] = {}
    failed = 0
    last_start = 0.0
    try:
        while pending or running:
            # Staggered: first load rewrites files in the shared checkpoint dir, and loading is the memory peak.
            if pending and len(running) < parallel and time.time() - last_start >= args.stagger:
                last_start = time.time()
                job = pending.pop(0)
                device = min(devices, key=lambda d: sum(dev == d for _, dev, _ in running.values()))
                # robosuite parses CUDA_VISIBLE_DEVICES as ints for EGL unless MUJOCO_EGL_DEVICE_ID is set.
                job_env = env if device is None else {**env, "CUDA_VISIBLE_DEVICES": device, "MUJOCO_EGL_DEVICE_ID": "0"}
                job.log_dir.mkdir(parents=True, exist_ok=True)
                stdout = open(job.log_dir / "stdout.log", "w")
                proc = subprocess.Popen(
                    job.command(passthrough), cwd=ROOT / "stablevla", env=job_env, stdout=stdout, stderr=subprocess.STDOUT
                )
                running[proc] = (job, device, time.time())
                print(f"start  {job.name}" + (f" on {device}" if device else ""))
            time.sleep(10)
            for proc in [p for p in running if p.poll() is not None]:
                job, _, started = running.pop(proc)
                failed += not finish(job, proc.returncode, (time.time() - started) / 60)
    finally:
        for proc in running:
            proc.terminate()

    write_summary()
    if failed:
        sys.exit(f"{failed} job(s) failed")


if __name__ == "__main__":
    main()
