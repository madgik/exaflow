"""Prepare worker-local Flower inputs without invoking a UDF."""

from datetime import datetime
from datetime import timezone

from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.worker import config
from exaflow.worker.exareme3 import data_preparation
from exaflow.worker.flower.export import export_inputs
from exaflow.worker.utils.logger import initialise_logger
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import FlowerPreparation


def reject_preparation(request_id: str, preparation: FlowerPreparation):
    raise RuntimeError("Flower preparation is disabled")


@initialise_logger
def prepare_flower(request_id: str, preparation: FlowerPreparation):
    if preparation.expires_at <= datetime.now(timezone.utc):
        raise BadUserInput("Flower preparation deadline expired.")
    roles = preparation.datasets_by_role
    if not roles:
        raise BadUserInput("No datasets assigned for Flower preparation.")

    client = data_preparation.create_aggregation_client_if_required(
        request_id=request_id,
        context_id=str(preparation.context_id),
        requires_aggregation=False,
        preprocessing=preparation.preprocessing,
    )
    frames = {}
    try:
        for role, datasets in roles.items():
            selection = preparation.inputdata.model_copy(
                update={"datasets": datasets, "validation_datasets": None}
            )
            frames[role], _ = data_preparation.prepare_data(
                inputdata=selection,
                metadata={
                    name: cde.model_dump()
                    for name, cde in preparation.source_metadata.items()
                },
                preprocessing=preparation.preprocessing,
                agg_client=client,
            )
    except Exception as exc:
        data_preparation.unregister_aggregation_client(client)
        if isinstance(exc, FedError):
            raise translate_fedloom_error(exc) from exc
        raise
    finally:
        if client:
            client.close()

    return export_inputs(
        frames=frames,
        config=config,
        context_id=str(preparation.context_id),
        algorithm=preparation.algorithm,
        metadata=preparation.metadata,
        expires_at=preparation.expires_at.isoformat(),
    )
