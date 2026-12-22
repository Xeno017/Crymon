"""Freeze the 2026 probability model independently of any December input."""
import json

import numpy as np
import pandas as pd

from recovery_events import OUT, PLAN, RESULTS, digest
from recovery_forecast import BASE, features, fit_logit
from recovery_source import MINUTE

CARD = RESULTS / "risk_model.json"
DEC = PLAN.with_name("recovery_december.json")


def probability(frame, model):
    data = frame[model["fields"]].to_numpy(float)
    if not np.isfinite(data).all():
        raise ValueError("Require a complete signal")
    z = ((data - model["mean"])/model["scale"]).clip(-8, 8)
    return 1/(1+np.exp(-(z @ model["beta"][1:]+model["beta"][0]).clip(-35, 35)))


def freeze():
    x = features(pd.read_parquet(OUT / "minutes.parquet"), True)
    cols = BASE+["range_ratio", "recovery", "sell_share", "activity", "tail"]
    cols += list(json.loads(MINUTE.read_text())["conditions"])
    train = x.loc[(x.arm == "ordinary") & x.eligible & (x.label_end < "2026-01-01")
                  & np.isfinite(x[cols].to_numpy(float)).all(axis=1)]
    card = dict(id="UM-ordinary-risk-2026-v1", trained_before="2026-01-01T00:00:00Z",
                n=len(train), symbols=sorted(train.symbol.unique()), protocol=digest(DEC),
                training_input=digest(OUT / "minutes.parquet"),
                target="30min low or exit open at least 1% below +6m entry open",
                scope="Historical probability model for ordinary USD-M down-breaks only. No orders.")
    for name, fields in [("baseline", BASE), ("range", BASE+["range_ratio"])]:
        a = train[fields].to_numpy(float)
        model = fit_logit(a, train["tail"].to_numpy(), a[:0], export=True)
        card[name] = dict(fields=fields, **model)
    # Match the stored expanding-fold outputs before freezing.
    past = pd.read_parquet(OUT / "predictions.parquet")
    old = past[(past["sample"] == "minute_other") & (past.label == "tail") & (past.year == 2026)]
    check = old[["decision", "symbol", "ablation", "baseline"]].merge(
        x, on=["symbol", "decision"], validate="1:1")
    if len(check) == 0 or len(check) != len(old):
        raise ValueError("Incomplete training replay")
    for name, field in [("baseline", "baseline"), ("range", "ablation")]:
        np.testing.assert_allclose(probability(check, card[name]), check[field], atol=1e-12)
    CARD.write_text(json.dumps(card, indent=2, allow_nan=False))
    print("Model verified on", len(check), "scores. SHA256", digest(CARD))


if __name__ == "__main__":
    freeze()
