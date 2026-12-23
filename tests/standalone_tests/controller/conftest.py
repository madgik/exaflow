import pytest

from exaflow.controller.http.app import app
from exaflow.controller.services.rabbitmq.consumer import AnalysisIntake
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings


@pytest.fixture(autouse=True)
def http_analysis_intake(monkeypatch):
    # In-process ASGI clients skip FastAPI's lifespan.
    intake = AnalysisIntake(RabbitMQSettings(), lambda: True)
    monkeypatch.setattr(app.state, "rabbitmq", intake, raising=False)
