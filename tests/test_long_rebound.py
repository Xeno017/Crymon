import pandas as pd
import pytest
from test_single_coin_shock import minutes

from crypto_alpha.long_rebound import long_rebound_study


def test_formed_downside_survives_missing_entry_and_exit():
    cases = [(126, "entry_proxy_unavailable"), (156, "exit_proxy_unavailable"),
             (129, "price_path_incomplete")]
    for missing, expected in cases:
        src = minutes()
        t = src.available_at.iloc[-1]
        a, = long_rebound_study(src, t)["events"]
        src.loc[missing, "usable"] = False
        b, = long_rebound_study(src, t)["events"]
        assert a["event_id"] == b["event_id"] and b["status"] == expected
        assert a["status"] == "observed_price_proxy"
        assert b["price_path"] is None and b["outcome_receipt_at"] is None


def test_latest_future_rows_do_not_change_formation():
    src = minutes()
    a, = long_rebound_study(src, src.available_at[124])["events"]
    b, = long_rebound_study(src, src.available_at[127])["events"]
    assert a["event_id"] == b["event_id"]
    assert a["status"] == "awaiting_entry_clock" and b["status"] == "awaiting_exit_clock"
    assert a["price_path"] is None and b["price_path"] is None


def test_upside_never_creates_short_and_ordinary_downside_is_control():
    src = minutes(1)
    z = long_rebound_study(src, src.available_at.iloc[-1])
    assert z["events"] == [] and z["when_no_event"] == "no_position_modeled"
    src = minutes()
    src.loc[28, "high"] = 103.
    evt, = long_rebound_study(src, src.available_at.iloc[-1])["events"]
    assert evt["research_arm"] == "long_non_calm_control"


def test_observed_path_and_intrabar_retest_cannot_be_lookahead():
    src = minutes()
    src.loc[130, ["high", "low", "close"]] = [101., 98., 100.]
    src.loc[131, ["high", "low", "close"]] = [100., 98., 99.]
    # The exit bar open is scheduled; its other readings are strictly after exit.
    src.loc[156, ["open", "high", "low", "close"]] = [99.5, 500., 0.9, 490.]
    evt, = long_rebound_study(src, src.available_at.iloc[-1])["events"]
    outcome = evt["price_path"]
    assert evt["status"] == "observed_price_proxy"
    assert outcome["mfe_bps"] == pytest.approx((101/99-1)*10_000)
    assert outcome["mae_bps_signed"] == pytest.approx((98/99-1)*10_000)
    assert outcome["first_10bp_close_minutes"] == 5
    assert outcome["first_prior_range_close_minutes"] == 5
    assert outcome["retest_shock_low_after_10bp_close"] is True
    assert outcome["net_proxy_by_one_way_bps"]["10"] == pytest.approx(
        (99.5/99-1)*10_000 - 10*(1+99.5/99),
    )
    src.loc[131,"low"] = pd.NA
    assert long_rebound_study(src, src.available_at.iloc[-1])["events"][0]["price_path"] is None
