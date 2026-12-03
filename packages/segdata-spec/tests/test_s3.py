import pytest
from botocore.exceptions import ClientError, ReadTimeoutError, ResponseStreamingError
from spec_helpers import FakeS3, FlakyBodyS3, _client_error

from segdata_spec.s3 import BODY_READ_ATTEMPTS, exists, get_bytes, is_not_found


def _error(code: str, status: int) -> ClientError:
    return _client_error(code, status, "HeadObject")


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [
        ("404", 404, True),
        ("NoSuchKey", 404, True),
        ("NotFound", 404, True),
        ("", 404, True),
        ("NoSuchBucket", 404, False),
        ("AccessDenied", 403, False),
        ("InternalError", 500, False),
    ],
)
def test_is_not_found_classifies_the_error_code_and_status(code, status, expected):
    assert is_not_found(_error(code, status)) is expected


def test_exists_is_true_for_a_present_key():
    client = FakeS3()
    client.put("b", "k", b"x")
    assert exists(client, "b", "k") is True


def test_exists_is_false_for_a_missing_key():
    assert exists(FakeS3(), "b", "k") is False


def test_exists_propagates_other_client_errors():
    class Denied:
        def head_object(self, **_):
            raise _error("AccessDenied", 403)

    with pytest.raises(ClientError):
        exists(Denied(), "b", "k")


@pytest.mark.parametrize(
    "error",
    [ReadTimeoutError(endpoint_url="https://s3"), ResponseStreamingError(error="reset")],
)
def test_get_bytes_retries_a_body_read_that_fails_in_transit(error):
    client = FlakyBodyS3(failures=BODY_READ_ATTEMPTS - 1, error=error)
    client.put("b", "k", b"data")

    assert get_bytes(client, "b", "k") == b"data"
    assert client.gets() == BODY_READ_ATTEMPTS


def test_get_bytes_raises_after_the_last_attempt_fails():
    client = FlakyBodyS3(failures=BODY_READ_ATTEMPTS, error=ReadTimeoutError(endpoint_url="x"))
    client.put("b", "k", b"data")

    with pytest.raises(ReadTimeoutError):
        get_bytes(client, "b", "k")
    assert client.gets() == BODY_READ_ATTEMPTS


def test_get_bytes_does_not_retry_a_client_error():
    client = FlakyBodyS3(failures=0, error=ReadTimeoutError(endpoint_url="x"))

    with pytest.raises(ClientError):
        get_bytes(client, "b", "missing")
    assert client.gets() == 1
