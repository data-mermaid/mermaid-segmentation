"""SageMaker in-container training entrypoint."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from botocore.exceptions import ClientError

import scripts.sagemaker.train_entrypoint as entrypoint
from mermaidseg.data.config import DataSection, sync_plan
from mermaidseg.data.sync import run_table_sync
from mermaidseg.lineage import BUILD_GIT_SHA_ENV
from scripts.sagemaker.run_config import TrainConfig, load_run_config
from scripts.sagemaker.train_entrypoint import (
    OWNED_FLAGS,
    build_trainer_argv,
    find_run_yaml,
    num_workers,
    resolve_secrets,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.read import open_tables
from tests.mermaidseg.data.conftest import ImageSpec, publish_points, publish_taxonomy_version
from tests.slurm import test_launchers as launchers

repo = launchers.repo
job = launchers.job

_REPO = Path(__file__).resolve().parents[3]
_RUNS = _REPO / "sagemaker" / "runs"


def _train(init_weights: str | None = None, args: list[str] | None = None) -> TrainConfig:
    return TrainConfig(run_name="r", init_weights=init_weights, args=args or ["--batch-size", "8"])


def _without_owned(argv: list[str], *extra_flags: str) -> list[str]:
    """Trainer argv from scripts/train.py on, with owned and extra flag/value pairs removed."""
    tokens = argv[argv.index("scripts/train.py") :]
    kept: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
        elif token in (*OWNED_FLAGS, *extra_flags):
            skip = True
        else:
            kept.append(token)
    return kept


def _training_section(argv: list[str]) -> dict[str, Any]:
    path = _REPO / str(launchers._arg(argv, "--training-config"))
    return yaml.safe_load(path.read_text())["training"]


# ---------- same command as Slurm ----------


@pytest.mark.parametrize(("name", "ngpu"), [("cbm_final", 4), ("cbm_final_resmixed", 4)])
def test_trainer_argv_matches_the_slurm_launcher(repo, job, name, ngpu):
    _, jobs = launchers._launch(repo, "final")
    submitted = launchers._runs(jobs)[name]
    (job / "outputs" / "model_checkpoints" / name).mkdir(parents=True, exist_ok=True)
    slurm_init = launchers._arg(submitted, "--init-weights")
    if slurm_init is not None:
        (job / slurm_init).parent.mkdir(parents=True, exist_ok=True)
        (job / slurm_init).touch()
    result, slurm_argv = launchers._run_train(
        job, *submitted[submitted.index("slurm/train.sbatch") + 1 :]
    )
    assert result.returncode == 0, result.stderr

    config = load_run_config(_RUNS / f"{name}.yaml")
    ours = build_trainer_argv(config.train, ngpu=ngpu, cpus=48, python="py")

    # SageMaker alone swaps the tracker, so only it passes a logger config. The training configs
    # are compared by content, because cbm_final runs on 1 GPU on Slurm and 4 on SageMaker.
    assert _without_owned(ours, "--logger-config", "--training-config") == _without_owned(
        slurm_argv, "--training-config"
    )
    assert _training_section(ours) == {**_training_section(slurm_argv), "world_size": ngpu}
    # The Slurm harness runs 1 GPU and 32 CPUs; the values the substrate owns agree there.
    same_host = build_trainer_argv(config.train, ngpu=1, cpus=32, python="py")
    for flag in ("--nccl-timeout-min", "--num-workers", "--preempt-checkpoint-every-steps"):
        assert launchers._arg(same_host, flag) == launchers._arg(slurm_argv, flag) is not None
    ours_init = launchers._arg(ours, "--init-weights")
    if slurm_init is None:
        assert ours_init is None
    else:
        assert ours_init is not None
        assert Path(ours_init).name == Path(slurm_init).name == "model_final"


# ---------- build_trainer_argv ----------


def test_single_gpu_runs_train_py_without_torchrun():
    argv = build_trainer_argv(_train(), ngpu=1, cpus=32, python="py")

    assert argv[:2] == ["py", "scripts/train.py"]
    assert "torch.distributed.run" not in argv
    assert launchers._arg(argv, "--output-dir") == "/opt/ml/checkpoints"
    assert launchers._arg(argv, "--cache-dir") == "/opt/ml/cache"
    assert launchers._arg(argv, "--run-name") == "r"


def test_several_gpus_run_under_torchrun_with_one_process_per_gpu():
    argv = build_trainer_argv(_train(), ngpu=4, cpus=48, python="py")
    assert argv[:6] == [
        "py",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        "scripts/train.py",
    ]
    assert launchers._arg(argv, "--num-workers") == "11"


def test_no_gpu_raises():
    with pytest.raises(ValueError, match="GPU"):
        build_trainer_argv(_train(), ngpu=0, cpus=32, python="py")


def test_init_weights_point_into_the_init_channel():
    argv = build_trainer_argv(
        _train(init_weights="model_checkpoints/cbm_final/model_step300000"),
        ngpu=1,
        cpus=32,
        python="py",
    )
    assert launchers._arg(argv, "--init-weights") == "/opt/ml/input/data/init/model_step300000"
    assert argv.index("--init-weights") < argv.index("--batch-size")


def test_a_resume_checkpoint_replaces_the_init_weights():
    argv = build_trainer_argv(
        _train(init_weights="model_checkpoints/cbm_final/model_final"),
        ngpu=1,
        cpus=32,
        python="py",
        resume_from=Path("/opt/ml/checkpoints/model_checkpoints/r/model_step20000"),
    )
    assert launchers._arg(argv, "--checkpoint") == (
        "/opt/ml/checkpoints/model_checkpoints/r/model_step20000"
    )
    assert "--init-weights" not in argv


# ---------- latest_checkpoint ----------


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(["model.json", "config.yaml"], None, id="only-run-files"),
        pytest.param(
            ["model_step100", "model_step25", "model_preempt60"],
            "model_step100",
            id="largest-step-not-largest-name",
        ),
        pytest.param(
            ["model_step20000", "model_preempt22000"], "model_preempt22000", id="preempt-after-step"
        ),
        pytest.param(
            ["model_step100", "model_step200.partial", ".model_final.partial"],
            "model_step100",
            id="partial-files-ignored",
        ),
        pytest.param(["model_step300", "model_final"], "model_final", id="final-first"),
    ],
)
def test_latest_checkpoint_picks_final_then_the_largest_step(tmp_path, files, expected):
    for name in files:
        (tmp_path / name).touch()

    found = entrypoint.latest_checkpoint(tmp_path)

    assert found == (None if expected is None else tmp_path / expected)


def test_latest_checkpoint_of_a_missing_run_dir_is_none(tmp_path):
    assert entrypoint.latest_checkpoint(tmp_path / "model_checkpoints" / "r") is None


@pytest.mark.parametrize("flag", ["--num-workers", "--init-weights"])
def test_owned_flag_in_train_args_raises(flag):
    with pytest.raises(ValueError, match=flag):
        build_trainer_argv(_train(args=[flag, "x"]), ngpu=1, cpus=32, python="py")


def test_owned_flag_in_equals_form_raises():
    with pytest.raises(ValueError, match="--output-dir"):
        build_trainer_argv(_train(args=["--output-dir=/x"]), ngpu=1, cpus=32, python="py")


# ---------- num_workers ----------


@pytest.mark.parametrize(("cpus", "ngpu", "expected"), [(32, 1, 28), (48, 4, 11), (5, 1, 1)])
def test_num_workers_splits_spare_cpus_over_ranks(cpus, ngpu, expected):
    assert num_workers(cpus, ngpu) == expected


def test_num_workers_below_one_raises():
    with pytest.raises(ValueError):
        num_workers(4, 1)


# ---------- resolve_secrets ----------


class _FakeSecrets:
    def __init__(self, secrets: dict[str, str]) -> None:
        self.secrets = secrets
        self.requested: list[str] = []

    def get_secret_value(self, SecretId: str) -> dict[str, str]:  # noqa: N803 - boto3 name
        self.requested.append(SecretId)
        if SecretId not in self.secrets:
            raise ClientError({"Error": {"Code": "ResourceNotFoundException"}}, "GetSecretValue")
        return {"SecretString": self.secrets[SecretId]}


def test_resolve_secrets_sets_hf_token():
    environ = {"HF_TOKEN_SECRET_ID": "h-id"}
    resolve_secrets(environ, _FakeSecrets({"h-id": "hf-value"}))
    assert environ["HF_TOKEN"] == "hf-value"


def test_resolve_secrets_skips_unset_ids():
    environ = {"HF_TOKEN": "kept"}
    client = _FakeSecrets({})
    resolve_secrets(environ, client)
    assert environ == {"HF_TOKEN": "kept"}
    assert client.requested == []


def test_resolve_secrets_propagates_a_failed_fetch_naming_the_secret():
    with pytest.raises(ClientError) as exc_info:
        resolve_secrets({"HF_TOKEN_SECRET_ID": "missing"}, _FakeSecrets({}))
    assert "fetching HF_TOKEN_SECRET_ID=missing" in exc_info.value.__notes__


# ---------- trainer_env ----------


# ---------- find_run_yaml ----------


@pytest.mark.parametrize("names", [[], ["a.yaml", "b.yml"]])
def test_find_run_yaml_needs_exactly_one(tmp_path, names):
    for name in names:
        (tmp_path / name).write_text("")
    with pytest.raises(ValueError):
        find_run_yaml(tmp_path)


def test_find_run_yaml_returns_the_only_one(tmp_path):
    (tmp_path / "run.yml").write_text("")
    (tmp_path / "notes.txt").write_text("")
    assert find_run_yaml(tmp_path) == tmp_path / "run.yml"


# ---------- main ----------


_MAIN_WRITTEN_VARS = (
    "HF_TOKEN",
    "OMP_NUM_THREADS",
    "TORCH_NCCL_TRACE_BUFFER_SIZE",
    "TORCH_NCCL_DUMP_ON_TIMEOUT",
    "TORCH_NCCL_DEBUG_INFO_TEMP_FILE",
)


def _stub_main(
    tmp_path, monkeypatch, ngpu, run="cbm_final", events=None, sync_rc=0, channel=False, needed=0
):
    """Point main at a run YAML and stub every effect; return the execvp calls.

    ``channel`` creates the cache channel directory; ``needed`` is the estimated image bytes.
    Each cache step is logged as ``check``, ``tables`` or ``sync``, and exits with ``sync_rc``.
    """
    (tmp_path / "run.yaml").write_text((_RUNS / f"{run}.yaml").read_text())
    monkeypatch.setattr(entrypoint, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(entrypoint, "OUTPUT_DIR", tmp_path / "out")
    (tmp_path / "out").mkdir()  # SageMaker always creates the checkpoint dir
    monkeypatch.setattr(entrypoint, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(entrypoint, "CHANNEL_CACHE_DIR", tmp_path / "channel")
    if channel:
        (tmp_path / "channel").mkdir()
    monkeypatch.setattr(entrypoint, "estimate_cache_bytes", lambda *a: needed)
    monkeypatch.setattr("torch.cuda.device_count", lambda: ngpu)
    monkeypatch.setattr(os, "cpu_count", lambda: 48)
    monkeypatch.setattr(os, "chdir", lambda *a: None)
    # main writes these into the real environment; delenv makes teardown restore them.
    for var in _MAIN_WRITTEN_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("boto3.client", lambda *a, **k: object())
    monkeypatch.setattr(entrypoint, "resolve_secrets", lambda *a: None)
    execs: list[list[str]] = []
    log = events if events is not None else []

    def fake_run(argv, **kwargs):
        if entrypoint.CHECK_SCRIPT in argv:
            kind = "check"
        else:
            kind = "tables" if "--tables-only" in argv else "sync"
        log.append((kind, list(argv)))
        return SimpleNamespace(returncode=sync_rc)

    def fake_exec(file, argv):
        log.append(("train", list(argv)))
        execs.append(argv)
        return 0

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(os, "execvp", fake_exec)
    return execs


def test_main_without_git_sha_raises_before_secrets_or_exec(tmp_path, monkeypatch):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1)
    monkeypatch.delenv(BUILD_GIT_SHA_ENV, raising=False)
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no secrets fetch"))

    with pytest.raises(ValueError, match=BUILD_GIT_SHA_ENV):
        entrypoint.main([])

    assert execs == []


def test_main_syncs_the_cache_with_the_trainers_data_config_before_training(tmp_path, monkeypatch):
    events: list = []
    _stub_main(tmp_path, monkeypatch, ngpu=1, events=events)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    entrypoint.main([])

    assert [kind for kind, _ in events] == ["tables", "sync", "train"]
    sync_argv = events[1][1]
    assert sync_argv[1].endswith("scripts/sync_data.py")
    assert launchers._arg(sync_argv, "--data-config") == "configs/data_config.yaml"
    assert launchers._arg(sync_argv, "--cache-dir") == str(tmp_path / "cache")
    assert launchers._arg(events[1][1], "--data-config") == "configs/data_config.yaml"


@pytest.mark.parametrize(
    "args",
    [
        ["--data-config", "a.yaml", "--data-config", "b.yaml"],
        ["--data-config=a.yaml", "--data-config=b.yaml"],
    ],
)
def test_data_config_arg_returns_the_last_occurrence_as_argparse_does(args):
    assert entrypoint.data_config_arg(args) == "b.yaml"


def test_main_without_a_data_config_fails_before_the_secrets_are_fetched(tmp_path, monkeypatch):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    real = entrypoint.load_run_config

    def without_data_config(path):
        config = real(path)
        config.train.args = ["--batch-size", "8"]
        return config

    monkeypatch.setattr(entrypoint, "load_run_config", without_data_config)
    monkeypatch.setattr(entrypoint, "resolve_secrets", lambda *a: pytest.fail("secrets fetched"))

    with pytest.raises(ValueError, match="--data-config"):
        entrypoint.main([])

    assert execs == []


def test_main_does_not_train_when_the_sync_fails(tmp_path, monkeypatch):
    events: list = []
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1, events=events, sync_rc=3)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    assert entrypoint.main([]) == 3

    assert [kind for kind, _ in events] == ["tables"]
    assert execs == []


def test_main_checks_the_channel_cache_and_trains_on_it_without_a_sync(tmp_path, monkeypatch):
    events: list = []
    _stub_main(tmp_path, monkeypatch, ngpu=1, events=events, channel=True)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    entrypoint.main([])

    assert [kind for kind, _ in events] == ["check", "train"]
    check_argv = events[0][1]
    assert launchers._arg(check_argv, "--data-config") == "configs/data_config.yaml"
    assert launchers._arg(check_argv, "--cache-dir") == str(tmp_path / "channel")
    assert launchers._arg(events[1][1], "--cache-dir") == str(tmp_path / "channel")


def test_main_does_not_train_when_the_channel_check_fails(tmp_path, monkeypatch):
    events: list = []
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1, events=events, sync_rc=1, channel=True)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    assert entrypoint.main([]) == 1

    assert [kind for kind, _ in events] == ["check"]
    assert execs == []


def test_main_syncs_no_image_when_the_estimate_exceeds_the_free_space(
    tmp_path, monkeypatch, capsys
):
    events: list = []
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1, events=events, needed=10**18)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    assert entrypoint.main([]) == 1

    assert [kind for kind, _ in events] == ["tables"]
    assert execs == []
    assert "job.data_cache" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("shared", "needed", "fits"),
    [
        pytest.param(True, 60, True, id="shared-fits-with-both-headrooms"),
        pytest.param(True, 61, False, id="shared-one-byte-into-headroom"),
        pytest.param(False, 90, True, id="separate-fits-with-cache-headroom"),
        pytest.param(False, 91, False, id="separate-one-byte-into-headroom"),
    ],
)
def test_space_problem_keeps_checkpoint_headroom_only_on_a_shared_device(
    monkeypatch, tmp_path, shared, needed, fits
):
    monkeypatch.setattr(entrypoint, "CACHE_HEADROOM_BYTES", 10)
    monkeypatch.setattr(entrypoint, "CHECKPOINT_HEADROOM_BYTES", 30)
    monkeypatch.setattr(entrypoint.shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
    devices = {tmp_path / "cache": 1, tmp_path / "out": 1 if shared else 2}
    real_stat = os.stat
    monkeypatch.setattr(
        entrypoint.os,
        "stat",
        lambda p, *a, **k: (
            SimpleNamespace(st_dev=devices[p]) if p in devices else real_stat(p, *a, **k)
        ),
    )

    problem = entrypoint.space_problem(needed, tmp_path / "cache", tmp_path / "out")

    assert (problem is None) == fits


def test_main_creates_the_nccl_trace_dir_for_several_gpus(tmp_path, monkeypatch):
    _stub_main(tmp_path, monkeypatch, ngpu=4)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")

    entrypoint.main([])

    assert (tmp_path / "out" / "nccl_trace").is_dir()


def test_main_passes_the_init_channel_file_as_init_weights(tmp_path, monkeypatch):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=4, run="cbm_final_resmixed")
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    init_dir = tmp_path / "init"
    init_dir.mkdir()
    (init_dir / "model_final").touch()
    monkeypatch.setattr(entrypoint, "INIT_DIR", init_dir)

    entrypoint.main([])

    assert len(execs) == 1
    argv = execs[0]
    assert argv[argv.index("--init-weights") + 1] == str(init_dir / "model_final")


def test_main_without_the_init_file_raises_listing_the_init_channel(tmp_path, monkeypatch):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=4, run="cbm_final_resmixed")
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    init_dir = tmp_path / "init"
    (init_dir / "model_checkpoints").mkdir(parents=True)
    (init_dir / "other.pt").touch()
    monkeypatch.setattr(entrypoint, "INIT_DIR", init_dir)

    with pytest.raises(ValueError, match=r"model_final.*'model_checkpoints', 'other\.pt'"):
        entrypoint.main([])

    assert execs == []


def test_main_resumes_from_the_restored_checkpoint_without_the_init_file(tmp_path, monkeypatch):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=4, run="cbm_final_resmixed")
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    monkeypatch.setattr(entrypoint, "INIT_DIR", tmp_path / "no-init-channel")
    run_dir = tmp_path / "out" / "model_checkpoints" / "cbm_final_resmixed"
    run_dir.mkdir(parents=True)
    (run_dir / "model_step10000").touch()

    entrypoint.main([])

    assert len(execs) == 1
    assert launchers._arg(execs[0], "--checkpoint") == str(run_dir / "model_step10000")
    assert "--init-weights" not in execs[0]


def _record_exec_context(monkeypatch):
    """Record the working directory change and the environment seen at exec, in order."""
    events: list[Any] = []
    seen_env: dict[str, str | None] = {}

    def fake_execvp(file, argv):
        events.append("exec")
        seen_env.update({var: os.environ.get(var) for var in _MAIN_WRITTEN_VARS})
        return 0

    monkeypatch.setattr(os, "chdir", lambda path: events.append(("chdir", Path(path))))
    monkeypatch.setattr(os, "execvp", fake_execvp)
    return events, seen_env


def test_main_exports_the_nccl_and_omp_settings_before_exec_for_several_gpus(tmp_path, monkeypatch):
    _stub_main(tmp_path, monkeypatch, ngpu=4)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    _, seen_env = _record_exec_context(monkeypatch)

    entrypoint.main([])

    assert seen_env["OMP_NUM_THREADS"] == "1"
    assert seen_env["TORCH_NCCL_TRACE_BUFFER_SIZE"] == "2000"
    assert seen_env["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "1"
    assert seen_env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] == str(
        tmp_path / "out" / "nccl_trace" / "cbm_final_rank_"
    )


def test_main_exports_no_nccl_or_omp_settings_for_a_single_gpu(tmp_path, monkeypatch):
    _stub_main(tmp_path, monkeypatch, ngpu=1)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    _, seen_env = _record_exec_context(monkeypatch)

    entrypoint.main([])

    assert seen_env["OMP_NUM_THREADS"] is None
    assert seen_env["TORCH_NCCL_DUMP_ON_TIMEOUT"] is None


def test_main_changes_to_the_repository_root_right_before_exec(tmp_path, monkeypatch):
    _stub_main(tmp_path, monkeypatch, ngpu=1)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    events, _ = _record_exec_context(monkeypatch)

    entrypoint.main([])

    assert events == [("chdir", entrypoint.REPO_ROOT), "exec"]


def _wire_real_secrets(monkeypatch, client):
    monkeypatch.setattr(entrypoint, "resolve_secrets", resolve_secrets)
    monkeypatch.setattr("boto3.client", lambda *a, **k: client)
    monkeypatch.setenv("HF_TOKEN_SECRET_ID", "h-id")


def test_main_exports_the_fetched_secret_at_exec_without_leaking_it(tmp_path, monkeypatch, capsys):
    execs = _stub_main(tmp_path, monkeypatch, ngpu=1)
    monkeypatch.setenv(BUILD_GIT_SHA_ENV, "abc123")
    _wire_real_secrets(monkeypatch, _FakeSecrets({"h-id": "hf-sekret"}))
    seen: dict[str, str | None] = {}

    def fake_execvp(file, argv):
        execs.append(argv)
        seen["HF_TOKEN"] = os.environ.get("HF_TOKEN")
        return 0

    monkeypatch.setattr(os, "execvp", fake_execvp)

    entrypoint.main([])

    assert seen == {"HF_TOKEN": "hf-sekret"}
    assert len(execs) == 1
    assert not any("hf-sekret" in arg for arg in execs[0])
    assert "hf-sekret" not in capsys.readouterr().out


def test_estimate_cache_bytes_reads_the_data_config_and_the_synced_tables(tmp_path):
    fake, pin = publish_points(
        tmp_path / "pub",
        images=[ImageSpec("i1", group="g1"), ImageSpec("i2", group="g2")],
        labels={5: "five"},
        points=[("i1", 2, 3, 5), ("i2", 4, 4, 5)],
    )
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    data_cfg = {
        "taxonomy": {"version": taxonomy.version, "manifest_sha256": taxonomy.manifest_sha256},
        "datasets": {
            "ds": {
                "version": pin.version,
                "manifest_sha256": pin.manifest_sha256,
                "train": {"groups": ["g1"]},
            }
        },
    }
    config = tmp_path / "data_config.yaml"
    config.write_text(yaml.safe_dump({"data": data_cfg}))
    cache_dir = tmp_path / "cache"
    run_table_sync(sync_plan(DataSection.model_validate(data_cfg), tmp_path), cache_dir, fake)
    sizes = {
        row["image_id"]: row["size"]
        for row in open_tables(cache_dir, DATASET_BUCKET, pin).images.to_pylist()
    }

    assert entrypoint.estimate_cache_bytes(str(config), cache_dir) == sizes["i1"]
