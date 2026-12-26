"""Host-side SageMaker launcher: validation, request shape, dry-run and submit."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

import scripts.sagemaker.launch as launch
from scripts.sagemaker.run_config import RunConfig, load_run_config

_RUNS = Path(__file__).resolve().parents[3] / "sagemaker" / "runs"
_CBM = _RUNS / "cbm_final.yaml"
_RESMIXED = _RUNS / "cbm_final_resmixed.yaml"
_SOURCE_JOB = "mermaidseg-cbm-final-20260101T000000Z-abc123"
_DATA_CACHE = f"s3://fake-cache-bucket/{load_run_config(_CBM).job.data_cache}"
# Not the account's home region, so a hard-coded region fails these tests.
_REGION = "us-west-2"

_ENV_VARS = (
    "SM_ROLE_ARN",
    "SM_STAGING_BUCKET",
    "SM_DATA_CACHE_BUCKET",
    "SM_ECR_REGISTRY",
    "HF_TOKEN_SECRET_ID",
    "SM_MLFLOW_TRACKING_ARN",
)
_FAKE_ENV = {
    "SM_ROLE_ARN": "arn:fake:role",
    "SM_STAGING_BUCKET": "fake-bucket",
    "SM_DATA_CACHE_BUCKET": "fake-cache-bucket",
    "SM_ECR_REGISTRY": f"123.dkr.ecr.{_REGION}.amazonaws.com",
    "HF_TOKEN_SECRET_ID": "fake/hf",
    "SM_MLFLOW_TRACKING_ARN": "arn:fake:mlflow-app/app-x",
}


@pytest.fixture
def no_region(monkeypatch, tmp_path):
    """An environment in which boto3 finds no region: no variable, no profile, no config file."""
    for var in ("AWS_DEFAULT_REGION", "AWS_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))


@pytest.fixture
def no_sm_env(monkeypatch, no_region):
    for var in (*_ENV_VARS, "SM_AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def fake_env(monkeypatch, no_region):
    for var, value in _FAKE_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv("AWS_DEFAULT_REGION", _REGION)


def _config(path: Path = _CBM, **train: Any) -> RunConfig:
    cfg = load_run_config(path)
    return cfg.model_copy(update={"train": cfg.train.model_copy(update=train)})


def _write(tmp_path: Path, cfg: RunConfig) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(json.dumps(cfg.model_dump()))
    return path


# ---------- --check ----------


@pytest.mark.parametrize(
    ("path", "extra"),
    [(_CBM, []), (_RESMIXED, ["--init-from-job", _SOURCE_JOB])],
)
def test_committed_run_yamls_pass_check_without_env(no_sm_env, capsys, path, extra):
    assert launch.main(["--run-config", str(path), "--check", *extra]) == 0
    assert capsys.readouterr().out == f"OK: {path}\n"


# ---------- validate_run ----------


@pytest.mark.parametrize(
    ("run_yaml", "init_from_job"),
    [
        pytest.param(_RESMIXED, None, id="init_weights-without-job"),
        pytest.param(_CBM, _SOURCE_JOB, id="job-without-init_weights"),
    ],
)
def test_init_weights_and_init_from_job_must_be_given_together(run_yaml, init_from_job):
    with pytest.raises(ValueError, match=r"init_weights.*--init-from-job"):
        launch.validate_run(load_run_config(run_yaml), init_from_job)


def test_invalid_init_from_job_name_raises():
    with pytest.raises(ValueError, match="job name"):
        launch.validate_run(load_run_config(_RESMIXED), "-starts-with-dash")


def test_unknown_trainer_flag_fails_as_value_error():
    cfg = _config(args=["--no-such-flag", "1"])
    with pytest.raises(ValueError, match="--no-such-flag"):
        launch.validate_run(cfg, None)


def test_a_value_the_trainer_checks_fails_as_value_error(monkeypatch):
    real = launch.train_entrypoint.build_trainer_argv

    def _zero_workers(*args, **kwargs):
        argv = real(*args, **kwargs)
        argv[argv.index("--num-workers") + 1] = "0"
        return argv

    monkeypatch.setattr(launch.train_entrypoint, "build_trainer_argv", _zero_workers)
    with pytest.raises(ValueError, match=r"train\.args: --num-workers must be >= 1"):
        launch.validate_run(_config(), None)


def test_nonexistent_config_path_fails_naming_it():
    cfg = _config(args=["--data-config", "configs/missing.yaml", "--logger-config", "nope.yaml"])
    with pytest.raises(ValueError, match=r"configs/missing\.yaml.*nope\.yaml"):
        launch.validate_run(cfg, None)


# ---------- build_request ----------


def test_build_request_for_resmixed_points_the_channels_output_and_checkpoints_at_the_job():
    request = launch.build_request(
        load_run_config(_RESMIXED),
        "mermaidseg-cbm-final-resmixed-job",
        _FAKE_ENV,
        _REGION,
        _SOURCE_JOB,
    )

    uris = {
        channel["ChannelName"]: channel["DataSource"]["S3DataSource"]["S3Uri"]
        for channel in request["InputDataConfig"]
    }
    assert uris == {
        "config": "s3://fake-bucket/runs/mermaidseg-cbm-final-resmixed-job/config/",
        "init": (
            "s3://fake-bucket/runs/mermaidseg-cbm-final-20260101T000000Z-abc123/"
            "checkpoints/model_checkpoints/cbm_final/model_final"
        ),
        "cache": _DATA_CACHE,
    }
    assert request["OutputDataConfig"] == {
        "S3OutputPath": "s3://fake-bucket/runs/mermaidseg-cbm-final-resmixed-job/output/"
    }
    assert request["CheckpointConfig"] == {
        "S3Uri": "s3://fake-bucket/runs/mermaidseg-cbm-final-resmixed-job/checkpoints/",
        "LocalPath": "/opt/ml/checkpoints",
    }
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 216000}
    assert request["Environment"] == {
        "AWS_DEFAULT_REGION": _REGION,
        "HF_TOKEN_SECRET_ID": "fake/hf",
        "MLFLOW_TRACKING_URI": "arn:fake:mlflow-app/app-x",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "3",
    }


def test_build_request_without_init_weights_has_the_config_and_cache_channels():
    request = launch.build_request(load_run_config(_CBM), "job", _FAKE_ENV, _REGION, None)
    assert [ch["ChannelName"] for ch in request["InputDataConfig"]] == ["config", "cache"]


def test_a_run_without_data_cache_gets_no_cache_channel():
    cfg = load_run_config(_CBM)
    cfg = cfg.model_copy(update={"job": cfg.job.model_copy(update={"data_cache": None})})

    request = launch.build_request(cfg, "job", _FAKE_ENV, _REGION, None)

    assert [ch["ChannelName"] for ch in request["InputDataConfig"]] == ["config"]


def test_full_ecr_uri_in_job_image_raises():
    cfg = load_run_config(_CBM)
    job = cfg.job.model_copy(update={"image": "1.dkr.ecr.us-east-1.amazonaws.com/repo:tag"})
    with pytest.raises(ValueError, match="repository:tag|<repo>:<tag>"):
        launch.build_request(cfg.model_copy(update={"job": job}), "job", _FAKE_ENV, _REGION, None)


# ---------- env, dry-run, submit ----------


def test_missing_env_var_fails_naming_it(fake_env, monkeypatch):
    missing = "SM_ROLE_ARN"
    monkeypatch.setenv(missing, "")
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no AWS call"))
    with pytest.raises(SystemExit, match=f"^ERROR: .*{missing}"):
        launch.main(["--run-config", str(_CBM)])


def test_read_env_names_every_missing_or_empty_variable_at_once():
    environ = {**_FAKE_ENV, "SM_STAGING_BUCKET": "", "HF_TOKEN_SECRET_ID": ""}
    del environ["SM_ROLE_ARN"]

    with pytest.raises(ValueError) as error:
        launch.read_env(environ)

    assert str(error.value) == (
        "environment variables not set: SM_ROLE_ARN, SM_STAGING_BUCKET, HF_TOKEN_SECRET_ID"
    )


def test_dry_run_prints_the_request_without_boto3(fake_env, monkeypatch, capsys):
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no AWS call"))
    monkeypatch.setattr(launch, "make_run_id", lambda prefix: "fixed-job")

    assert launch.main(["--run-config", str(_CBM), "--dry-run"]) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["TrainingJobName"] == "fixed-job"
    assert printed["RoleArn"] == "arn:fake:role"
    assert printed["Environment"]["AWS_DEFAULT_REGION"] == _REGION


def test_a_launch_with_no_aws_region_exits_before_any_aws_call(fake_env, monkeypatch):
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no AWS call"))

    with pytest.raises(SystemExit, match="^ERROR: no AWS region"):
        launch.main(["--run-config", str(_CBM)])


@pytest.mark.parametrize(
    "registry",
    ["123.dkr.ecr.us-east-1.amazonaws.com", "registry.example.com"],
    ids=["other-region", "not-ecr"],
)
def test_a_registry_outside_the_launch_region_exits_before_any_aws_call(
    fake_env, monkeypatch, registry
):
    monkeypatch.setenv("SM_ECR_REGISTRY", registry)
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no AWS call"))

    with pytest.raises(
        SystemExit, match=rf"^ERROR: SM_ECR_REGISTRY {re.escape(registry)}.*{_REGION}"
    ):
        launch.main(["--run-config", str(_CBM)])


_DIGEST = "sha256:" + "a" * 64
_IMAGE_REPO = "mermaid-segmentation-jobs"


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "boom"}}, "Operation")


class _FakeECR:
    def __init__(self, calls: list[str], error: Exception | None = None) -> None:
        self.calls = calls
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def describe_images(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("ecr.describe_images")
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return {"imageDetails": [{"imageDigest": _DIGEST}]}


class _FakeS3:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.uploads: list[tuple[str, str, str]] = []
        self.heads: list[dict[str, Any]] = []
        self.head_error: Exception | None = None
        # Stored objects, by (bucket, key), for list_objects_v2 and get_object.
        self.objects: dict[tuple[str, str], bytes] = {}

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        s3 = self

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str) -> list[dict[str, Any]]:
                s3.calls.append("s3.list_objects_v2")
                keys = sorted(k for b, k in s3.objects if b == Bucket and k.startswith(Prefix))
                return [{"Contents": [{"Key": k} for k in keys]}] if keys else [{}]

        return _Paginator()

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append("s3.get_object")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("s3.head_object")
        self.heads.append(kwargs)
        if self.head_error is not None:
            raise self.head_error
        return {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.calls.append("s3.upload_file")
        self.uploads.append((filename, bucket, key))


class _FakeSageMaker:
    def __init__(self, calls: list[str], s3: _FakeS3) -> None:
        self.calls = calls
        self.s3 = s3
        self.source_status = "Completed"
        self.source_checkpoint_uri = f"s3://fake-bucket/runs/{_SOURCE_JOB}/checkpoints/"
        self.describe_error: Exception | None = None
        self.described: list[str] = []
        self.created: list[dict[str, Any]] = []

    def describe_training_job(self, TrainingJobName: str) -> dict[str, Any]:
        self.calls.append("sagemaker.describe_training_job")
        self.described.append(TrainingJobName)
        if self.describe_error is not None:
            raise self.describe_error
        return {
            "TrainingJobStatus": self.source_status,
            "CheckpointConfig": {
                "S3Uri": self.source_checkpoint_uri,
                "LocalPath": "/opt/ml/checkpoints",
            },
        }

    def create_training_job(self, **kwargs: Any) -> dict[str, str]:
        assert self.s3.uploads, "config must be uploaded before the job is created"
        self.calls.append("sagemaker.create_training_job")
        self.created.append(kwargs)
        return {"TrainingJobArn": "arn:fake:job"}


class _Aws:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.ecr = _FakeECR(self.calls)
        self.s3 = _FakeS3(self.calls)
        self.sm = _FakeSageMaker(self.calls, self.s3)
        self.regions: list[str] = []


@pytest.fixture
def aws(fake_env, monkeypatch):
    harness = _Aws()
    clients = {"ecr": harness.ecr, "s3": harness.s3, "sagemaker": harness.sm}

    def fake_client(service: str, *, region_name: str) -> object:
        harness.regions.append(region_name)
        return clients[service]

    monkeypatch.setattr("boto3.client", fake_client)
    monkeypatch.setattr(launch, "make_run_id", lambda prefix: "fixed-job")
    return harness


def _pinned_request(path: Path, init_from_job: str | None) -> dict[str, Any]:
    request = launch.build_request(
        load_run_config(path), "fixed-job", _FAKE_ENV, _REGION, init_from_job
    )
    request["AlgorithmSpecification"]["TrainingImage"] = (
        f"{_FAKE_ENV['SM_ECR_REGISTRY']}/{_IMAGE_REPO}@{_DIGEST}"
    )
    return request


def _assert_nothing_written(aws: _Aws) -> None:
    assert "s3.upload_file" not in aws.calls
    assert "sagemaker.create_training_job" not in aws.calls


def test_submit_pins_the_image_by_digest_then_uploads_then_creates(aws, capsys):
    assert launch.main(["--run-config", str(_CBM)]) == 0

    assert aws.ecr.requests == [
        {"repositoryName": _IMAGE_REPO, "imageIds": [{"imageTag": "training-latest"}]}
    ]
    assert aws.s3.uploads == [(str(_CBM), "fake-bucket", "runs/fixed-job/config/cbm_final.yaml")]
    assert aws.sm.created == [_pinned_request(_CBM, None)]
    assert aws.calls == ["ecr.describe_images", "s3.upload_file", "sagemaker.create_training_job"]
    assert set(aws.regions) == {_REGION}
    out = capsys.readouterr().out
    assert f"Image: {_IMAGE_REPO}:training-latest -> {_DIGEST}\n" in out
    assert "fixed-job" in out
    assert f"https://{_REGION}.console.aws.amazon.com/sagemaker/home?region={_REGION}#" in out
    assert f"https://{_REGION}.console.aws.amazon.com/cloudwatch/home?region={_REGION}#" in out


def test_digest_form_image_passes_through_without_an_ecr_call(aws, tmp_path):
    cfg = load_run_config(_CBM)
    job = cfg.job.model_copy(update={"image": f"{_IMAGE_REPO}@{_DIGEST}"})
    path = _write(tmp_path, cfg.model_copy(update={"job": job}))

    assert launch.main(["--run-config", str(path)]) == 0

    assert aws.ecr.requests == []
    image = aws.sm.created[0]["AlgorithmSpecification"]["TrainingImage"]
    assert image == f"{_FAKE_ENV['SM_ECR_REGISTRY']}/{_IMAGE_REPO}@{_DIGEST}"


def test_unknown_image_tag_exits_naming_the_image_before_any_write(aws):
    aws.ecr.error = _client_error("ImageNotFoundException")

    with pytest.raises(SystemExit, match=r"^ERROR: .*mermaid-segmentation-jobs:training-latest"):
        launch.main(["--run-config", str(_CBM)])

    _assert_nothing_written(aws)


def test_resmixed_with_a_completed_source_creates_the_job_with_the_init_channel(aws):
    args = ["--run-config", str(_RESMIXED), "--init-from-job", _SOURCE_JOB]

    assert launch.main(args) == 0

    assert aws.sm.described == [_SOURCE_JOB]
    assert aws.s3.heads == [
        {
            "Bucket": "fake-bucket",
            "Key": f"runs/{_SOURCE_JOB}/checkpoints/model_checkpoints/cbm_final/model_final",
        }
    ]
    assert aws.calls == [
        "ecr.describe_images",
        "sagemaker.describe_training_job",
        "s3.head_object",
        "s3.upload_file",
        "sagemaker.create_training_job",
    ]
    assert aws.sm.created == [_pinned_request(_RESMIXED, _SOURCE_JOB)]


def test_resmixed_from_a_resumed_source_reads_the_init_checkpoint_where_the_source_wrote_it(aws):
    """A resumed job writes to the first job's checkpoints, not to its own runs/<job>/."""
    first_job_uri = "s3://fake-bucket/runs/first-job/checkpoints/"
    aws.sm.source_checkpoint_uri = first_job_uri
    final = "model_checkpoints/cbm_final/model_final"

    assert launch.main(["--run-config", str(_RESMIXED), "--init-from-job", _SOURCE_JOB]) == 0

    assert aws.s3.heads == [{"Bucket": "fake-bucket", "Key": f"runs/first-job/checkpoints/{final}"}]
    channels = aws.sm.created[0]["InputDataConfig"]
    assert [ch["ChannelName"] for ch in channels] == ["config", "init", "cache"]
    assert channels[1]["DataSource"]["S3DataSource"]["S3Uri"] == first_job_uri + final


def test_source_job_not_completed_exits_naming_job_and_status(aws):
    status = "InProgress"
    aws.sm.source_status = status
    args = ["--run-config", str(_RESMIXED), "--init-from-job", _SOURCE_JOB]

    with pytest.raises(SystemExit, match=rf"^ERROR: .*{_SOURCE_JOB}.*{status}"):
        launch.main(args)

    _assert_nothing_written(aws)
    assert "s3.head_object" not in aws.calls


def test_undescribable_source_job_exits_naming_job_and_code(aws):
    code = "ValidationException"
    aws.sm.describe_error = _client_error(code)
    args = ["--run-config", str(_RESMIXED), "--init-from-job", _SOURCE_JOB]

    with pytest.raises(
        SystemExit, match=rf"^ERROR: cannot describe.*{_SOURCE_JOB}.*{code}.*in {_REGION}"
    ):
        launch.main(args)

    _assert_nothing_written(aws)
    assert "s3.head_object" not in aws.calls


def test_unreadable_init_checkpoint_exits_naming_uri_and_code(aws):
    code = "404"
    aws.s3.head_error = _client_error(code)
    args = ["--run-config", str(_RESMIXED), "--init-from-job", _SOURCE_JOB]
    uri = f"s3://fake-bucket/runs/{_SOURCE_JOB}/checkpoints/model_checkpoints/cbm_final/model_final"

    with pytest.raises(SystemExit, match=rf"^ERROR: .*{re.escape(uri)}.*{code}"):
        launch.main(args)

    _assert_nothing_written(aws)


# ---------- make_run_id ----------


def test_make_run_id_is_a_valid_job_name():
    prefix = "a" * 39
    run_id = launch.make_run_id(prefix)
    assert re.fullmatch(rf"{prefix}-\d{{8}}T\d{{6}}Z-[0-9a-f]{{6}}", run_id)
    assert len(run_id) <= 63


def test_make_run_id_with_too_long_prefix_raises():
    with pytest.raises(ValueError, match="39"):
        launch.make_run_id("a" * 40)


# ---------- --resume-from-job ----------

_RESUME_JOB = "mermaidseg-cbm-final-resmixed-20260102T000000Z-def456"
# The first job of the chain: a resumed job keeps writing to its checkpoint URI.
_FIRST_JOB = "mermaidseg-cbm-final-resmixed-20260101T000000Z-aaa111"
_CHAIN_URI = f"s3://fake-bucket/runs/{_FIRST_JOB}/checkpoints/"


def _stage_resume_source(
    aws: _Aws,
    status: str = "Stopped",
    launched: RunConfig | None = None,
    checkpoints: tuple[str, ...] = ("model.json", "model_step10000"),
    config_files: int = 1,
) -> None:
    """Make _RESUME_JOB a source job of the resmixed run, as the fakes return it."""
    aws.sm.source_status = status
    aws.sm.source_checkpoint_uri = _CHAIN_URI
    body = json.dumps((launched or load_run_config(_RESMIXED)).model_dump()).encode()
    for i in range(config_files):
        aws.s3.objects[("fake-bucket", f"runs/{_RESUME_JOB}/config/run{i}.yaml")] = body
    run_prefix = f"runs/{_FIRST_JOB}/checkpoints/model_checkpoints/cbm_final_resmixed/"
    for name in checkpoints:
        aws.s3.objects[("fake-bucket", run_prefix + name)] = b""


def _resume_args() -> list[str]:
    return ["--run-config", str(_RESMIXED), "--resume-from-job", _RESUME_JOB]


def test_a_resume_needs_no_init_from_job_for_a_run_with_init_weights():
    launch.validate_run(load_run_config(_RESMIXED), None, _RESUME_JOB)


def test_invalid_resume_from_job_name_raises():
    with pytest.raises(ValueError, match="--resume-from-job"):
        launch.validate_run(load_run_config(_RESMIXED), None, "-starts-with-dash")


def test_resume_and_init_from_job_together_are_rejected(no_sm_env):
    with pytest.raises(SystemExit):
        launch.main([*_resume_args(), "--init-from-job", _SOURCE_JOB, "--check"])


def test_dry_run_of_a_resume_writes_to_the_source_jobs_checkpoints_without_init(
    fake_env, monkeypatch, capsys
):
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("no AWS call"))

    assert launch.main([*_resume_args(), "--dry-run"]) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["CheckpointConfig"]["S3Uri"] == (
        f"s3://fake-bucket/runs/{_RESUME_JOB}/checkpoints/"
    )
    assert [ch["ChannelName"] for ch in printed["InputDataConfig"]] == ["config", "cache"]


@pytest.mark.parametrize("status", ["Stopped", "Failed"])
def test_resume_creates_the_job_on_the_sources_checkpoint_uri(aws, status):
    _stage_resume_source(aws, status=status)

    assert launch.main(_resume_args()) == 0

    created = aws.sm.created[0]
    assert created["CheckpointConfig"] == {"S3Uri": _CHAIN_URI, "LocalPath": "/opt/ml/checkpoints"}
    assert [ch["ChannelName"] for ch in created["InputDataConfig"]] == ["config", "cache"]
    assert aws.sm.described == [_RESUME_JOB]
    assert aws.calls[-2:] == ["s3.upload_file", "sagemaker.create_training_job"]


def test_resume_accepts_a_source_run_yaml_written_before_data_cache_existed(aws):
    _stage_resume_source(aws)
    older = load_run_config(_RESMIXED).model_dump()
    del older["job"]["data_cache"]
    aws.s3.objects[("fake-bucket", f"runs/{_RESUME_JOB}/config/run0.yaml")] = json.dumps(
        older
    ).encode()

    assert launch.main(_resume_args()) == 0

    assert aws.sm.created[0]["CheckpointConfig"]["S3Uri"] == _CHAIN_URI


@pytest.mark.parametrize("status", ["InProgress", "Stopping", "Completed"])
def test_resume_of_a_job_that_is_not_stopped_or_failed_exits_naming_the_status(aws, status):
    _stage_resume_source(aws, status=status)

    with pytest.raises(SystemExit, match=rf"^ERROR: .*{_RESUME_JOB}.*{status}"):
        launch.main(_resume_args())

    _assert_nothing_written(aws)


@pytest.mark.parametrize(
    ("field", "value"),
    [("run_name", "cbm_final_resmixed_b"), ("args", ["--batch-size", "4"])],
)
def test_resume_of_a_job_with_a_different_train_block_exits_naming_the_field(aws, field, value):
    _stage_resume_source(aws, launched=_config(_RESMIXED, **{field: value}))

    with pytest.raises(SystemExit, match=rf"^ERROR: .*train\.{field}="):
        launch.main(_resume_args())

    _assert_nothing_written(aws)


def test_resume_without_a_step_checkpoint_exits_naming_the_run_prefix(aws):
    _stage_resume_source(aws, checkpoints=("model.json", "model_step10000.partial"))
    prefix = f"s3://fake-bucket/runs/{_FIRST_JOB}/checkpoints/model_checkpoints/cbm_final_resmixed/"

    with pytest.raises(SystemExit, match=rf"^ERROR: {re.escape(prefix)} has no step checkpoint"):
        launch.main(_resume_args())

    _assert_nothing_written(aws)


def test_resume_without_the_sources_run_yaml_exits(aws):
    _stage_resume_source(aws, config_files=0)

    with pytest.raises(SystemExit, match=r"^ERROR: .*not one run YAML"):
        launch.main(_resume_args())

    _assert_nothing_written(aws)


def test_undescribable_resume_source_exits_naming_job_and_code(aws):
    aws.sm.describe_error = _client_error("ValidationException")

    with pytest.raises(
        SystemExit, match=rf"^ERROR: cannot describe.*{_RESUME_JOB}.*Validation.*in {_REGION}"
    ):
        launch.main(_resume_args())

    _assert_nothing_written(aws)
