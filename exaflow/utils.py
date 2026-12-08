import hmac
import json
import re
from collections.abc import Mapping


def sign_output(payload: dict, *, key: bytes, purpose: bytes) -> str:
    """Authenticate canonical JSON in a namespace with an already validated key."""
    if not key:
        raise RuntimeError("Output signing is not configured. Set OUTPUT_SIGNING_KEY.")
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hmac.digest(key, purpose + encoded, "sha256").hex()


def verify_output_signature(
    payload: dict, signature: str, *, key: bytes, purpose: bytes
) -> bool:
    """Verify a signature without accepting malformed or non-ASCII digests."""
    if (
        not isinstance(signature, str)
        or re.fullmatch(r"[0-9a-f]{64}", signature) is None
    ):
        return False
    return hmac.compare_digest(
        signature, sign_output(payload, key=key, purpose=purpose)
    )


class AttrDict(dict):
    def __init__(self, dct: Mapping):
        recdict = {
            key: AttrDict(val) if isinstance(val, Mapping) else val
            for key, val in dct.items()
        }
        super(AttrDict, self).__init__(recdict)
        self.__dict__ = self


class Singleton(type):
    """
    Copied from https://stackoverflow.com/questions/6760685/creating-a-singleton-in-python
    """

    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]
