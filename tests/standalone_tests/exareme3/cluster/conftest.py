import pytest


@pytest.fixture(autouse=True)
def _configure_kmeans_signing_key(configured_output_signing_key):
    """Enable the shared signing fixture for the cluster tests."""
