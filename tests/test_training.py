import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import GROUP, ROOT, residual_quantile, split_groups


def test_same_configuration_never_crosses_splits():
    rows = pd.DataFrame(
        [(f"Ford | Model{i % 8}", 2000 + i % 21, "Manual", "Petrol", 1.2, mileage)
         for i in range(120) for mileage in (10_000, 60_000)],
        columns=[*GROUP, "mileage"],
    )
    parts = split_groups(rows)
    assert sum(map(len, parts.values())) == len(rows)
    keys = [set(frame[GROUP].itertuples(index=False, name=None)) for frame in parts.values()]
    assert len(set.union(*keys)) == sum(map(len, keys))


def test_calibration_uses_finite_sample_rank():
    assert residual_quantile(np.arange(10), .8) == 8
    assert residual_quantile(np.array([17]), .8) == 17


def test_committed_metrics_reconcile():
    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    assert sum(metrics["splits"].values()) == metrics["flow"]["retainedRows"]
    assert sum(row["rows"] for row in metrics["byPrice"]) == metrics["splits"]["test"]
    assert metrics["selected"] == min(
        (name for name in metrics["validation"] if name != "Model median"),
        key=lambda name: metrics["validation"][name]["mae"],
    )
    assert np.isclose(1 - metrics["test"]["mae"] / metrics["baselineTest"]["mae"],
                      metrics["maeImprovement"], atol=.0001)
    assert 0 <= metrics["test"]["coverage"] <= 1
