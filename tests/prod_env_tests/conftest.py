import asyncio
import os

import pytest

from tests.prod_env_tests.analysis_client import ready


@pytest.fixture(scope="session", autouse=True)
def require_rabbitmq_intake():
    if not os.environ.get("RABBITMQ_TEST_URL"):
        pytest.fail("Production tests require RABBITMQ_TEST_URL")
    asyncio.run(ready())
