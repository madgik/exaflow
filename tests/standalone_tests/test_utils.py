import base64

import pytest

from exaflow import AttrDict
from exaflow.controller import _ensure_output_signing_key
from exaflow.utils import sign_output
from exaflow.utils import verify_output_signature

KEY = b"output-test-key-not-for-prod-12345"
PURPOSE = b"test.output\0"


def test_output_signature_authenticates_payload_key_and_purpose():
    payload = {"value": 12.5, "features": ["first", "second"]}
    signature = sign_output(payload, key=KEY, purpose=PURPOSE)
    assert len(signature) == 64
    assert verify_output_signature(payload, signature, key=KEY, purpose=PURPOSE)
    assert not verify_output_signature(
        dict(payload, value=13.0), signature, key=KEY, purpose=PURPOSE
    )
    assert not verify_output_signature(
        payload, signature, key=b"different-test-key" * 2, purpose=PURPOSE
    )
    assert not verify_output_signature(
        payload, signature, key=KEY, purpose=b"another.output\0"
    )


def test_output_signature_uses_canonical_json():
    first = {"b": {"second": 2, "first": 1}, "a": [1, 2]}
    reordered = {"a": [1, 2], "b": {"first": 1, "second": 2}}
    assert sign_output(first, key=KEY, purpose=PURPOSE) == sign_output(
        reordered, key=KEY, purpose=PURPOSE
    )


@pytest.mark.parametrize("signature", [None, "", "g" * 64, "a" * 63, "\u00e9" * 64])
def test_output_signature_rejects_malformed_digests(signature):
    assert not verify_output_signature({}, signature, key=KEY, purpose=PURPOSE)


def test_output_signing_rejects_missing_key():
    with pytest.raises(RuntimeError, match="OUTPUT_SIGNING_KEY"):
        sign_output({}, key=b"", purpose=PURPOSE)
    with pytest.raises(RuntimeError, match="OUTPUT_SIGNING_KEY"):
        verify_output_signature({}, "a" * 64, key=b"", purpose=PURPOSE)


def test_output_signing_key_decodes_once_and_survives_reload():
    encoded = base64.b64encode(KEY).decode()
    config = AttrDict({"output_signing_key": encoded})
    _ensure_output_signing_key(config)
    assert config.output_signing_key.get_secret_value() == KEY
    assert encoded not in repr(config)
    assert KEY.decode() not in repr(config)
    signature = sign_output(
        {}, key=config.output_signing_key.get_secret_value(), purpose=PURPOSE
    )
    reloaded = AttrDict({"output_signing_key": encoded})
    _ensure_output_signing_key(reloaded)
    assert verify_output_signature(
        {},
        signature,
        key=reloaded.output_signing_key.get_secret_value(),
        purpose=PURPOSE,
    )


def test_output_signing_key_is_optional_at_startup():
    config = AttrDict({})
    _ensure_output_signing_key(config)
    assert config.output_signing_key.get_secret_value() == b""


@pytest.mark.parametrize(
    "value", ["%%%", "\u00e9", base64.b64encode(b"short").decode(), 42]
)
def test_output_signing_key_rejects_invalid_configuration(value):
    with pytest.raises(ValueError, match="OUTPUT_SIGNING_KEY") as exc_info:
        _ensure_output_signing_key(AttrDict({"output_signing_key": value}))
    if isinstance(value, str):
        assert value not in str(exc_info.value)
