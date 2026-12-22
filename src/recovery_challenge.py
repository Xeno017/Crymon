"""Pre-specified transfer and adverse-move contrasts. Never fit to target assets."""
import numpy as np
import pandas as pd

from recovery_events import OUT, RESULTS
from recovery_forecast import features, forecasts
from recovery_screen import block_draws, contrast


def mean_ci(x, key, block=14):
    valid = x.dropna(subset=[key])
    if len(valid) < 30 or valid.day.nunique() < 20:
        return {}
    y = valid[key].to_numpy()
    boot = block_draws(valid.day, np.column_stack([y, np.ones(len(y))]), 10000, block=block)
    if np.mean(boot[:, 1] > 0) < .99:
        return {}
    dist = boot[boot[:, 1] > 0, 0]/boot[boot[:, 1] > 0, 1]
    p = (1+(abs(dist-y.mean()) >= abs(y.mean())).sum())/(1+len(dist))
    lo, hi = np.quantile(dist, [.025, .975])
    return dict(lo=lo, hi=hi, p3=min(1., 3*p))


def summarize(x, name):
    rows = []
    for period, z in [*x.groupby("year"), ("later", x)]:
        for bp in (5, 20):
            tag = (z.basis <= -bp/1e4).astype(float).where(z.basis.notna())
            group = z.assign(discount=tag)
            data = group.dropna(subset=["discount", "net10"])
            y = data[data.discount.eq(1)]
            if y.empty:
                continue
            base = dict(sample=name, period=period, threshold=bp, formed=len(group), tagged=tag.sum(),
                        n=len(y), days=y.day.nunique(), assets=y.symbol.nunique(), tail=y["tail"].mean(),
                        gross=y.ret_6.mean(), funding=y.funding_6.mean(), net=y.net10.mean(),
                        stress=y.net30.mean(), median=y.net10.median(), delay=y.pnl10_11.mean(),
                        delay_n=y.pnl10_11.count(), win=y.hit.mean(),
                        without_best3=y[~y.day.isin(y.groupby("day").net10.sum().nlargest(3).index)].net10.mean(),
                        positive_assets=int((y.groupby("symbol").net10.mean() > 0).sum()))
            for width in (14, 28):
                d = contrast(data, "discount", "net10", draws=10000, block=width)
                rows.append(dict(**base, block=width, delta=d.get("delta"), delta_lo=d.get("lo"),
                                 delta_hi=d.get("hi"), delta_p3=min(1., 3*d["p"]) if "p" in d else np.nan,
                                 **mean_ci(y, "net10", width)))
    return rows


def main():
    batches, rows, assets = [], [], []
    for key in ("minute", "replica", "challenge"):
        x = features(pd.read_parquet(OUT / f"{key}s.parquet"), True)
        x = x[(x.arm == "ordinary") & x.confirmed]
        batches.append(x)
        z = x[x.year >= 2025].copy()
        rows.extend(summarize(z, key))
        for sym, y in z.dropna(subset=["discount", "net10"]).groupby("symbol"):
            yes, no = y[y.discount.eq(1)], y[y.discount.eq(0)]
            assets.append(dict(sample=key, symbol=sym, triggered=len(yes), control=len(no),
                               delta_net=yes.net10.mean()-no.net10.mean(), net=yes.net10.mean(),
                               delta_tail=yes["tail"].mean()-no["tail"].mean()))
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "discount.csv", index=False)
    pd.DataFrame(assets).to_csv(RESULTS / "discount_asset.csv", index=False)
    print(result[(result.block == 14) & (result.period == "later")].round(6).to_string(index=False))
    first, replica, challenge = batches
    names = [set(b.symbol) for b in batches]
    if any(names[i] & names[j] for i in range(3) for j in range(i)):
        raise ValueError("Overlapping assets")
    diagnostics = []
    for sample, batch in [("minute", first), ("replica", replica), ("challenge", challenge)]:
        pred = forecasts(first, batch, sample, "tail", True)
        if sample == "challenge":
            pred.to_parquet(OUT / "transfer.parquet", index=False)
        pred["gain"] = (pred.baseline-pred["tail"])**2 - (pred.ablation-pred["tail"])**2
        for year, z in [*pred.groupby("year"), ("later", pred)]:
            retained = z[~z.ablation_high]
            rejected = z[z.ablation_high]
            for width in [14, 28]:
                diagnostics.append(dict(sample=sample, period=year, block=width, n=len(z),
                                        base_brier=((z.baseline-z["tail"])**2).mean(),
                                        brier=((z.ablation-z["tail"])**2).mean(), gain=z.gain.mean(),
                                        all_risk=z["tail"].mean(), kept_risk=retained["tail"].mean(),
                                        rejected_risk=rejected["tail"].mean(), kept=len(retained),
                                        all_net=z.net10.mean(), kept_net=retained.net10.mean(),
                                        **mean_ci(z, "gain", width)))
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(RESULTS / "transfer.csv", index=False)
    print(diag[diag.block == 14].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
