"""Independent fixture references and HTTP helpers for derived missingness steps."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

from tests.prod_env_tests import analysis_url


def step(name, sources, outputs, **settings):
    return {
        "name": name,
        "parameters": {
            "source_variables": sources,
            "new_column_names": outputs,
            **settings,
        },
    }


def payload(steps, sources, outputs, datasets):
    return {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": datasets,
            "variables": sources,
            "filters": None,
        },
        "preprocessing": steps,
        "algorithm": {"name": "describe", "x": [], "y": outputs, "parameters": {}},
    }


def post(request):
    return requests.post(analysis_url, json=request, timeout=(5, 120))


def stats(result, variable):
    rows = [
        r
        for r in result["featurewise"]
        if r["variable"] == variable and r["dataset"] == "all datasets"
    ]
    assert len(rows) == 1
    return rows[0]["data"]


@lru_cache(maxsize=None)
def values(datasets, variable, categorical=False):
    root = Path(__file__).parents[1] / "test_data" / "dementia_v_0_1"
    data = pd.concat(
        [
            pd.read_csv(root / f"{name}.csv", usecols=[variable], dtype=str)[variable]
            for name in datasets
        ],
        ignore_index=True,
    )
    return data if categorical else pd.to_numeric(data).to_numpy(dtype=float)


@lru_cache(maxsize=None)
def enum_codes(variable):
    root = Path(__file__).parents[1] / "test_data" / "dementia_v_0_1"
    with (root / "CDEsMetadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)

    def find(node):
        if isinstance(node, dict):
            if node.get("code") == variable and "sql_type" in node:
                return [item["code"] for item in node.get("enumerations", [])]
            for value in node.values():
                result = find(value)
                if result is not None:
                    return result
        elif isinstance(node, list):
            for value in node:
                result = find(value)
                if result is not None:
                    return result

    return find(metadata)
