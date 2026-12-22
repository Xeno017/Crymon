import numpy as np
import pandas as pd
import pytest

from net_alpha_pairs import interval
from net_alpha_report import RESULTS, reconcile


def test_bootstrap_keeps_remainder_and_direction():
    np.testing.assert_allclose(interval(np.full(91, -0.01), 28, draws=50), -.91)


def test_accounting_and_missing_days():
    rows = pd.read_csv(RESULTS / "unified_daily.csv.gz").query(
        "factor == 'persistent' and scenario == 'minute'"
    ).copy()
    totals = pd.read_csv(RESULTS / "unified.csv").query(
        "factor == 'persistent' and scenario == 'minute'"
    ).set_index("year")
    reconcile(rows, totals)
    with pytest.raises(ValueError):
        reconcile(rows.iloc[1:], totals)
    rows.iloc[10, rows.columns.get_loc("net")] += .001
    with pytest.raises(AssertionError):
        reconcile(rows, totals)
