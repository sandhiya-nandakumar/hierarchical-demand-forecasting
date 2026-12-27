import numpy as np
from src.evaluation.metrics import mae, rmse, wape


def test_metrics_zero_demand():
    assert mae([0, 0], [1, 2]) == 1.5
    assert rmse([0, 0], [1, 2]) == np.sqrt(2.5)
    assert wape([0, 0], [1, 2]) == 0.0
