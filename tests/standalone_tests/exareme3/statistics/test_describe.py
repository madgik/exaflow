from copy import deepcopy

from exaflow.algorithms.exareme3.statistics.describe import Describe
from exaflow.algorithms.utils.inputdata_utils import Inputdata


def test_describe_returns_empty_and_masked_datasets_in_the_same_order(monkeypatch):
    algorithm = Describe(
        engine=None,
        logger=None,
        inputdata=Inputdata(
            data_model="dm:1",
            datasets=["observed", "small"],
            variables=["x"],
        ),
        y=["x"],
        metadata={"x": {"is_categorical": False}},
    )
    stats = {"num_dtps": 10, "num_na": 0, "num_total": 10}
    observed = {"variable": "x", "dataset": "observed", "data": stats}
    masked = {"variable": "x", "dataset": "small", "data": None}
    global_record = {"variable": "x", "dataset": "all datasets", "data": stats}

    def run_with_small_worker(records):
        monkeypatch.setattr(
            algorithm,
            "run_local_udf",
            lambda **_: deepcopy(
                [
                    {"recs": records, "global_recs": [global_record]},
                    {"recs": [observed], "global_recs": [global_record]},
                ]
            ),
        )
        return algorithm.run().featurewise

    empty = run_with_small_worker([])
    suppressed = run_with_small_worker([masked])

    assert empty == suppressed
    assert [record.dataset for record in empty] == ["observed", "small", "all datasets"]
    assert empty[1].data is None
