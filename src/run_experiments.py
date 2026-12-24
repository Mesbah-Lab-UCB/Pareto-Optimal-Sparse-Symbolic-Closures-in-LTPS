import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
NUM_TRIALS = 500
DISJOINT_ADAPTIVE_EXPERIMENTS = (
    ("run_MOBO_opt.py", "rev_block_a_adaptive_disjoint", "A"),
    ("run_MOBO_opt.py", "rev_block_b_adaptive_disjoint", "B"),
    ("run_MOBO_opt.py", "rev_block_c_adaptive_disjoint", "C"),
)
EXPERIMENTS = (
    *DISJOINT_ADAPTIVE_EXPERIMENTS,
    ("run_MOBO_full.py", "rev_block_a_full", "A"),
    ("run_MOBO_full.py", "rev_block_b_full", "B"),
    ("run_MOBO_full.py", "rev_block_c_full", "C"),
)


def run_queue(experiments, python, *, show_output=False):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    failed = False
    for runner, tag, block in experiments:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"[{timestamp}] Starting {tag}", flush=True)
        command = [
            python, "-B", "-u", f"src/{runner}",
            tag, str(NUM_TRIALS), "--holdout", block,
        ]
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=None if show_output else subprocess.DEVNULL,
            stderr=None if show_output else subprocess.STDOUT, check=False,
        )
        status = result.returncode if result.returncode >= 0 else 128 - result.returncode
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"[{timestamp}] {tag} exited with status {status}", flush=True)
        failed |= status != 0

    print(f"Queue exited with status {int(failed)}")
    return int(failed)


def show_progress(experiments):
    results_dir = PROJECT_ROOT / "data" / "rf" / "pic"
    for _, tag, _ in experiments:
        runs = sorted(path for path in (results_dir / tag).glob(f"{tag}_*") if path.is_dir())
        if not runs:
            print(f"{tag}: waiting for results")
        for run_dir in runs:
            count = sum(path.is_file() for path in run_dir.glob("*/metrics.json"))
            finished = (
                (run_dir / "ax_client_snapshot_after.json").is_file()
                and (run_dir / "summary_all.csv").is_file()
            )
            state = " (finished)" if finished else ""
            print(f"{run_dir.name}: {count}/{NUM_TRIALS} trial records{state}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-queue", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument(
        "--adaptive-disjoint", action="store_true",
        help="Run the three adaptive holdout experiments with disjoint fitting windows.",
    )
    args = parser.parse_args()
    experiments = DISJOINT_ADAPTIVE_EXPERIMENTS if args.adaptive_disjoint else EXPERIMENTS
    if args.progress:
        show_progress(experiments)
        return 0

    reg_proj_python = Path.home() / "anaconda3" / "envs" / "reg_proj" / "bin" / "python"
    python = str(reg_proj_python) if reg_proj_python.is_file() else sys.executable
    if args.adaptive_disjoint:
        return run_queue(experiments, python, show_output=True)
    if args.run_queue:
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return run_queue(experiments, python)

    log_dir = Path(mkdtemp(prefix="ltps-mobo-"))
    with (log_dir / "queue.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [python, "-B", "-u", str(SCRIPT_PATH), "--run-queue"],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Queue PID: {process.pid}\nLogs: {log_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
