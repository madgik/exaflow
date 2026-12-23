from tests.local_run import run_local
from tests.reference import verify_result


def test_two_workers(tmp_path):
    result = run_local(tmp_path)
    verify_result(result)
    for worker in ["worker1", "worker2"]:
        assert not list((tmp_path / worker).glob("*/manifest.json"))
        assert not list((tmp_path / worker).glob("*/*.arrow"))
