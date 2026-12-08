import pytest
from pydantic import SecretBytes

from exaflow.controller import config as controller_config
from exaflow.controller.services.controller_shutdown import reset_controller_shutdown


@pytest.fixture(autouse=True)
def _reset_controller_shutdown():
    """The shutdown flag is process-wide: it must not leak into the next test.

    Once it is set, every RPC registered afterwards is cancelled at once.
    """
    yield
    reset_controller_shutdown()


@pytest.fixture
def configured_output_signing_key(monkeypatch):
    # Public test-only key; production has no default signing key.
    monkeypatch.setattr(
        controller_config,
        "output_signing_key",
        SecretBytes(b"kmeans-test-key-not-for-prod-12345"),
    )
