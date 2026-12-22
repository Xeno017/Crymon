"""UTC-matched controls for short-term reversal. Never replace missing basket members."""
import json

import numpy as np
import pandas as pd

from recovery_events import OUT, PLAN, RESULTS, inventory, load_bars, rms
from recovery_peers import build_panel
from recovery_screen import block_draws, read_events
from recovery_settlements import orders


def negative_control(b, times, plan):
    # t is the shock bar open. The last observable close is t+1.
    vol = rms(b, 168)
    q = b.quote_volume
    turn = q.shift().rolling(24).sum()
    loss = np.log(b.open/b.close)
    raw = (loss >= plan["shock_log_loss"]) & (loss >= plan["shock_rms_multiple"]*vol)
    active = ((turn >= plan["minimum_prior_24h_usdt"]) & (q >= plan["minimum_shock_usdt"])
              & (vol > 0) & b.close.shift(-1).notna())
    y = (b.open.shift(-27)/b.open.shift(-3)-1).where(b.low.rolling(24).min().shift(-26).notna())
    rows = pd.DataFrame(dict(pre_ret=np.log(b.close.shift()/b.close.shift(25)), turnover=turn,
                             vol=vol, loss=loss, recovery=np.log(b.close.shift(-1)/b.close),
                             ret_24=y))
    return rows.loc[active & ~raw & b.index.isin(times)]


def collect(events):
    plan = json.loads(PLAN.read_text())
    grid = pd.date_range(plan["start"], plan["end_exclusive"], freq="h", inclusive="left")
    data = inventory(plan["source"])
    targets = orders()
    by_symbol = {s: g for s, g in targets.groupby("symbol")}
    effects, marks = [], []
    times = pd.DatetimeIndex(events.shock_open.unique())
    for i, (symbol, group) in enumerate(data.groupby("symbol"), 1):
        b = load_bars(group, grid)
        c = negative_control(b, times, plan)
        if len(c):
            effects.append(c.assign(symbol=symbol, decision=c.index+pd.Timedelta(hours=2)))
        if symbol in by_symbol:
            z = by_symbol[symbol]
            price = pd.DataFrame({f"h{k}": b.open.reindex(z.start+pd.Timedelta(hours=k)).to_numpy()
                                  for k in range(25)}, index=z.index)
            np.testing.assert_allclose(price.h0, z.entry, equal_nan=True)
            trail = b.quote_volume.rolling(24).mean().shift().reindex(z.start)
            price["prior_mean"] = trail.to_numpy()
            marks.append(pd.concat([z[["decision", "start", "symbol", "side", "n", "ret_24"]], price], axis=1))
        if i % 200 == 0:
            print(i, flush=True)
    basket = pd.concat(marks, ignore_index=True)
    if len(basket) != len(targets):
        raise ValueError("Unmatched orders")
    basket.to_parquet(OUT / "peer_orders.parquet", index=False, compression="zstd")
    controls = pd.concat(effects, ignore_index=True)
    if len(controls.merge(events, on=["symbol", "decision"])):
        raise ValueError("Control contamination")
    return controls


def rank_corr(z):
    if len(z) < 10:
        return {}
    r = z[["pre_ret", "vol", "turnover", "loss", "recovery", "ret_24"]].copy()
    r["normalized"] = -r.pre_ret/r.vol
    r["plain"] = -r.pre_ret
    r = r.rank()
    a = r[["normalized", "plain", "ret_24"]].to_numpy()
    centered = a-a.mean(axis=0)
    controls = np.column_stack([np.ones(len(r)), r[["vol", "turnover", "loss", "recovery"]]])
    residual = a-controls @ np.linalg.lstsq(controls, a, rcond=None)[0]
    def corr(x, j):
        norm = np.linalg.norm(x[:, j])*np.linalg.norm(x[:, 2])
        return x[:, j] @ x[:, 2]/norm if norm > 1e-10 else np.nan
    return dict(ic=corr(centered, 0), plain=corr(centered, 1),
                partial=corr(residual, 0), residual_plain=corr(residual, 1))


def clocks(data, group):
    rows = []
    for time, z in data.groupby("decision"):
        valid = z[z.ret_24.notna()]
        result = rank_corr(valid)
        high = rank_corr(valid[valid.turnover >= 10_000_000])
        rows.append(dict(decision=time, group=group, total=len(z), complete=len(valid),
                         liquid=high.get("ic", np.nan), **result))
    return pd.DataFrame(rows)


def evaluate(details):
    x = details.pivot(index="decision", columns="group")
    stats = []
    for metric in ["ic", "plain", "partial", "residual_plain", "liquid"]:
        z = x[metric].dropna().copy()
        z["diff"] = z.shock-z.control
        for period, g in [*z.groupby(z.index.year), ("later", z)]:
            row = dict(metric=metric, period=period, n=len(g))
            boot = block_draws(g.index.floor("D"), np.column_stack([g, np.ones(len(g))]), draws=10000)
            for i, col in enumerate(g):
                row[col] = g[col].mean()
                row[col+"_lo"], row[col+"_hi"] = np.quantile(boot[:, i]/boot[:, -1], [.025, .975])
            stats.append(row)
    report = pd.DataFrame(stats)
    report.to_csv(RESULTS / "control.csv", index=False)
    print(report[report.period == "later"].round(5).to_string(index=False))


def main():
    x = build_panel(read_events())
    events = x[x.decision.dt.year >= 2025]
    negative = collect(events)
    details = pd.concat([clocks(events, "shock"), clocks(negative, "control")])
    details.to_csv(RESULTS / "control_clocks.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    evaluate(details)


if __name__ == "__main__":
    main()
