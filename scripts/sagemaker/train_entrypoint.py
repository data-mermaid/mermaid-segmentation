"""In-container entrypoint of a SageMaker TrainingJob, the counterpart of slurm/train.sbatch.

Reads the one run YAML from the ``config`` channel and replaces itself, from the repo root,
with the same trainer command the Slurm job runs:

    python scripts/train.py --run-name RUN ... <train.args>

with ``python -m torch.distributed.run`` in front when the instance has more than one GPU.
When the checkpoint channel already holds the run's checkpoints, the trainer resumes from the
latest one with ``--checkpoint`` (see ``latest_checkpoint``).
Before the trainer starts, the data cache is checked or filled. A job launched with
``job.data_cache`` finds the prebuilt cache in the ``cache`` channel and checks it with
``scripts/check_cache.py``. Any other job syncs the cache with ``scripts/sync_data.py``, and
refuses to sync images that the cache directory's free space cannot hold.
The secret named by ``HF_TOKEN_SECRET_ID`` is fetched from Secrets Manager and exported as
``HF_TOKEN``.

    python -m scripts.sagemaker.train_entrypoint
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

from mermaidseg.checkpoint import checkpoint_dir
from mermaidseg.lineage import BUILD_GIT_SHA_ENV
from scripts.sagemaker.run_config import TrainConfig, load_run_config

CONFIG_DIR = Path("/opt/ml/input/data/config")
INIT_DIR = Path("/opt/ml/input/data/init")
OUTPUT_DIR = Path("/opt/ml/checkpoints")
CACHE_CHANNEL = "cache"
# File-mode channels land on the job's ML storage volume, which holds the full data config.
CHANNEL_CACHE_DIR = Path("/opt/ml/input/data") / CACHE_CHANNEL
# /opt/ml itself is on the container's root disk (about 120 GiB), not the ML storage volume.
CACHE_DIR = Path("/opt/ml/cache")

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_SCRIPT = "scripts/train.py"
SYNC_SCRIPT = "scripts/sync_data.py"
CHECK_SCRIPT = "scripts/check_cache.py"

# Space kept free on the cache's device for what the job writes after the sync: the Hugging
# Face encoder, library caches and logs.
CACHE_HEADROOM_BYTES = 10 * 1024**3
# Space also kept free for checkpoints (1.7 GB each with optimizer state) when they share the
# cache's device.
CHECKPOINT_HEADROOM_BYTES = 30 * 1024**3

OWNED_FLAGS = (
    "--run-name",
    "--num-workers",
    "--nccl-timeout-min",
    "--preempt-checkpoint-every-steps",
    "--output-dir",
    "--cache-dir",
    "--checkpoint",
    "--init-weights",
)

# Secret-id variable -> the variable the trainer reads.
SECRET_ENV = {
    "HF_TOKEN_SECRET_ID": "HF_TOKEN",
}

# Cores kept for the main processes; the rest are split over the ranks (as train.sbatch).
_RESERVED_CPUS = 4

# Updates between rolling model_preempt checkpoints, as slurm/train.sbatch: a resume loses at
# most this many updates.
PREEMPT_CHECKPOINT_EVERY_STEPS = 2000

FINAL_CHECKPOINT = "model_final"
# Interval and rolling preempt checkpoints; the number is the global step.
_STEP_CHECKPOINT_RE = re.compile(r"model_(?:step|preempt)(\d+)")


def checkpoint_step(name: str) -> int | None:
    """Return the global step of a ``model_step{N}`` or ``model_preempt{N}`` file name, else None."""
    match = _STEP_CHECKPOINT_RE.fullmatch(name)
    return int(match.group(1)) if match else None


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the checkpoint a run in ``run_dir`` resumes from, or None if it has none.

    ``model_final`` comes first; otherwise the step checkpoint with the largest step. Step
    numbers decide rather than file times, because SageMaker restores the checkpoint channel
    with new modification times. ``.partial`` files from an interrupted save never match.
    """
    if (run_dir / FINAL_CHECKPOINT).is_file():
        return run_dir / FINAL_CHECKPOINT
    steps = {
        step: path
        for path in run_dir.glob("model_*")
        if (step := checkpoint_step(path.name)) is not None and path.is_file()
    }
    return steps[max(steps)] if steps else None


def find_run_yaml(config_dir: Path) -> Path:
    """Return the one run YAML in a directory.

    Args:
        config_dir: Directory holding the run YAML.

    Returns:
        The path of the only ``*.yaml`` or ``*.yml`` file directly in ``config_dir``.

    Raises:
        ValueError: If ``config_dir`` holds no run YAML, or more than one.
    """
    found = sorted([*config_dir.glob("*.yaml"), *config_dir.glob("*.yml")])
    if len(found) != 1:
        raise ValueError(
            f"expected exactly one *.yaml or *.yml in {config_dir}, found {len(found)}: "
            f"{[path.name for path in found]}"
        )
    return found[0]


def resolve_secrets(environ: MutableMapping[str, str], client: Any) -> None:
    """Export each named Secrets Manager secret as the variable the trainer reads.

    Args:
        environ: Environment to read the secret ids from and write the values to.
        client: A boto3 Secrets Manager client.

    Raises:
        Exception: Whatever ``client.get_secret_value`` raises, with a note naming the id
            variable and the secret id; a run that needs a key must not start without it.
    """
    for id_var, var in SECRET_ENV.items():
        secret_id = environ.get(id_var)
        if secret_id:
            try:
                environ[var] = client.get_secret_value(SecretId=secret_id)["SecretString"]
            except Exception as exc:
                exc.add_note(f"fetching {id_var}={secret_id}")
                raise


def num_workers(cpus: int, ngpu: int) -> int:
    """Return the DataLoader workers per rank, as slurm/train.sbatch computes them.

    Args:
        cpus: CPUs on the instance.
        ngpu: GPUs on the instance, one rank each.

    Returns:
        ``(cpus - 4) // ngpu``.

    Raises:
        ValueError: If that is less than 1.
    """
    workers = (cpus - _RESERVED_CPUS) // ngpu
    if workers < 1:
        raise ValueError(f"{cpus} CPUs over {ngpu} GPU(s) leave {workers} workers per rank")
    return workers


def _owned_flags_in(args: Sequence[str]) -> list[str]:
    """Return the substrate-owned flags among ``args``, in either ``--flag`` or ``--flag=v`` form."""
    return [arg for arg in args if arg.split("=", 1)[0] in OWNED_FLAGS]


def build_trainer_argv(
    train: TrainConfig,
    ngpu: int,
    cpus: int,
    python: str,
    resume_from: Path | None = None,
    cache_dir: Path = CACHE_DIR,
) -> list[str]:
    """Build the trainer command for a run, as slurm/train.sbatch builds PIPELINE.

    Args:
        train: The run YAML's ``train`` block.
        ngpu: GPUs on the instance; more than one runs DDP under torchrun.
        cpus: CPUs on the instance.
        python: Python interpreter to run.
        resume_from: The run's own checkpoint to resume from. It replaces ``--init-weights``,
            as in slurm/train.sbatch.
        cache_dir: The data cache the trainer reads.

    Returns:
        The full argv, starting with ``python``.

    Raises:
        ValueError: If ``ngpu`` is less than 1, the CPUs leave no worker per rank, or
            ``train.args`` sets a flag the entrypoint owns.
    """
    if ngpu < 1:
        raise ValueError(f"training needs a GPU; found {ngpu}")
    owned = _owned_flags_in(train.args)
    if owned:
        raise ValueError(f"train.args must not set {owned}; the entrypoint sets them")
    pipeline = [
        TRAINER_SCRIPT,
        "--run-name",
        train.run_name,
        "--num-workers",
        str(num_workers(cpus, ngpu)),
        "--nccl-timeout-min",
        "30",
        "--preempt-checkpoint-every-steps",
        str(PREEMPT_CHECKPOINT_EVERY_STEPS),
        "--output-dir",
        str(OUTPUT_DIR),
        "--cache-dir",
        str(cache_dir),
    ]
    if resume_from is not None:
        pipeline += ["--checkpoint", str(resume_from)]
    elif train.init_weights is not None:
        pipeline += ["--init-weights", str(INIT_DIR / Path(train.init_weights).name)]
    pipeline += train.args
    if ngpu > 1:
        launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}"]
        return [python, *launcher, *pipeline]
    return [python, *pipeline]


def trainer_env(train: TrainConfig, ngpu: int) -> dict[str, str]:
    """Return the variables to add to the trainer's environment.

    Args:
        train: The run YAML's ``train`` block.
        ngpu: GPUs on the instance.

    Returns:
        The NCCL and OpenMP settings for more than one GPU; empty for one.
    """
    env: dict[str, str] = {}
    if ngpu > 1:
        env["OMP_NUM_THREADS"] = "1"
        # On a timeout, the NCCL flight recorder logs each rank's last collectives.
        env["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "2000"
        env["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "1"
        # Dumps land under the checkpoint channel so they outlive the container.
        env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] = str(
            OUTPUT_DIR / "nccl_trace" / f"{train.run_name}_rank_"
        )
    return env


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the entrypoint's command line, which takes no options."""
    parser = argparse.ArgumentParser(description="Run the trainer for a SageMaker TrainingJob.")
    return parser.parse_args(argv)


def _require_init_file(train: TrainConfig) -> None:
    """Raise ValueError when ``train.init_weights`` is set but absent from the init channel."""
    if train.init_weights is None:
        return
    # A single-object S3Prefix channel lands as INIT_DIR/<basename of the object>.
    expected = INIT_DIR / Path(train.init_weights).name
    if not expected.exists():
        found = sorted(path.name for path in INIT_DIR.iterdir()) if INIT_DIR.is_dir() else []
        raise ValueError(f"init weights {expected} not found; {INIT_DIR} holds {found}")


def data_config_arg(args: Sequence[str]) -> str:
    """Return the last ``--data-config`` value in ``args``, in ``--flag v`` or ``--flag=v`` form.

    The last occurrence wins, as it does for the trainer's argparse.

    Raises:
        ValueError: If ``args`` carries no ``--data-config``.
    """
    for index in reversed(range(len(args))):
        arg = args[index]
        if arg == "--data-config" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("--data-config="):
            return arg.split("=", 1)[1]
    raise ValueError("train.args must set --data-config; the cache is synced or checked against it")


def build_sync_argv(train: TrainConfig, python: str, tables_only: bool = False) -> list[str]:
    """Build the command that fills the cache the trainer reads, from the run's data config.

    With ``tables_only`` it syncs only the manifests, tables and taxonomy.
    """
    argv = [python, SYNC_SCRIPT, "--data-config", data_config_arg(train.args)]
    argv += ["--cache-dir", str(CACHE_DIR)]
    return [*argv, "--tables-only"] if tables_only else argv


def build_check_argv(train: TrainConfig, python: str) -> list[str]:
    """Build the command that checks the channel's prebuilt cache against the run's data config."""
    return [
        python,
        CHECK_SCRIPT,
        "--data-config",
        data_config_arg(train.args),
        "--cache-dir",
        str(CHANNEL_CACHE_DIR),
    ]


def estimate_cache_bytes(data_config: str, cache_dir: Path) -> int:
    """Estimate the image and mask bytes of ``data_config``'s selection, from the synced tables."""
    from mermaidseg.data.config import sync_plan
    from mermaidseg.data.sync import estimate_cache_bytes as estimate
    from mermaidseg.io import load_section, resolve_repo_path

    plan = sync_plan(load_section(resolve_repo_path(data_config), "data"), REPO_ROOT)
    return estimate(plan, cache_dir)


def space_problem(needed: int, cache_dir: Path, output_dir: Path) -> str | None:
    """Describe why ``cache_dir`` cannot hold ``needed`` more bytes, or return None.

    ``CACHE_HEADROOM_BYTES`` always stays free, and ``CHECKPOINT_HEADROOM_BYTES`` too when the
    checkpoints share the cache's device.
    """
    free = shutil.disk_usage(cache_dir).free
    shared = os.stat(cache_dir).st_dev == os.stat(output_dir).st_dev
    reserve = CACHE_HEADROOM_BYTES + (CHECKPOINT_HEADROOM_BYTES if shared else 0)
    if needed + reserve <= free:
        return None
    gib = 1024**3
    return (
        f"the data config needs about {needed / gib:.1f}GiB of images plus "
        f"{reserve / gib:.0f}GiB kept free, but {cache_dir} has {free / gib:.1f}GiB free; set "
        "job.data_cache in the run YAML to give the job a prebuilt cache as a channel"
    )


def _run_step(argv: list[str], what: str) -> int:
    """Run one cache step, logging its command; return its exit code."""
    print(f"[sagemaker] {shlex.join(argv)}", flush=True)
    code = subprocess.run(argv, check=False).returncode
    if code != 0:
        print(f"[sagemaker] {what} failed (exit {code}); not training", flush=True)
    return code


def prepare_cache(train: TrainConfig, python: str) -> int:
    """Check the channel's prebuilt cache, or sync the cache when the job has no channel.

    Runs from the repository root. Without a channel it syncs the tables, refuses to go on when
    the estimated images do not fit in ``CACHE_DIR``, then syncs the images.

    Returns:
        0 when the trainer can start; otherwise the failed step's exit code, or 1 when the
        images do not fit.
    """
    if CHANNEL_CACHE_DIR.is_dir():
        return _run_step(build_check_argv(train, python), "cache check")
    code = _run_step(build_sync_argv(train, python, tables_only=True), "table sync")
    if code != 0:
        return code
    needed = estimate_cache_bytes(data_config_arg(train.args), CACHE_DIR)
    problem = space_problem(needed, CACHE_DIR, OUTPUT_DIR)
    print(f"[sagemaker] images need about {needed / 1024**3:.1f}GiB", flush=True)
    if problem is not None:
        print(f"[sagemaker] {problem}; not training", flush=True)
        return 1
    return _run_step(build_sync_argv(train, python), "cache sync")


def _disk_report(path: Path) -> str:
    """One log line with a directory's capacity, free space, and filesystem device id."""
    usage = shutil.disk_usage(path)
    device = os.stat(path).st_dev
    gib = 1024**3
    return (
        f"[sagemaker] disk {path}: total={usage.total / gib:.1f}GiB "
        f"free={usage.free / gib:.1f}GiB dev={device}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the trainer for the run YAML in the config channel.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        The exit code of a failed cache step (see ``prepare_cache``); otherwise nothing, as the
        process is replaced by the trainer.

    Raises:
        ValueError: If the build git SHA variable is empty or unset, ``train.init_weights``
            is set and its file is not in the init channel, or ``train.args`` has no
            ``--data-config``.
    """
    _parse_args(argv)
    train = load_run_config(find_run_yaml(CONFIG_DIR)).train

    import torch

    ngpu = torch.cuda.device_count()
    # A job launched with --resume-from-job, or restarted by SageMaker, finds the run's
    # checkpoints already restored into the checkpoint channel.
    resume_from = latest_checkpoint(checkpoint_dir(OUTPUT_DIR, train.run_name))
    cache_dir = CHANNEL_CACHE_DIR if CHANNEL_CACHE_DIR.is_dir() else CACHE_DIR
    command = build_trainer_argv(
        train, ngpu, os.cpu_count() or 0, sys.executable, resume_from, cache_dir
    )

    if not os.environ.get(BUILD_GIT_SHA_ENV):
        raise ValueError(
            f"{BUILD_GIT_SHA_ENV} is not set: the image has no .git, so lineage would record "
            "an unknown or dirty tree and export would refuse the finished run"
        )
    if resume_from is None:
        _require_init_file(train)
    else:
        print(f"[sagemaker] resuming {train.run_name} from {resume_from}", flush=True)
    data_config_arg(train.args)  # raises before the secrets fetch when --data-config is absent
    env = trainer_env(train, ngpu)
    import boto3

    resolve_secrets(os.environ, boto3.client("secretsmanager"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ngpu > 1:
        Path(env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"]).parent.mkdir(parents=True, exist_ok=True)
    # A dev id that differs from the checkpoints' shows the cache is off the ML volume.
    for directory in (cache_dir, OUTPUT_DIR):
        print(_disk_report(directory), flush=True)
    os.environ.update(env)
    os.chdir(REPO_ROOT)
    code = prepare_cache(train, sys.executable)
    if code != 0:
        return code
    print(f"[sagemaker] {shlex.join(command)}", flush=True)
    # exec replaces this process, so tini (PID 1) delivers StopTrainingJob's SIGTERM
    # straight to the trainer (or torchrun).
    return os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
