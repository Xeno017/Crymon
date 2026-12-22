"""Economic attribution for the annual rotation. No rank, trade or position is inferred."""
import pandas as pd

from recovery_challenge import mean_ci
from recovery_events import OUT, RESULTS
from recovery_forecast import features, forecasts
from recovery_screen import contrast


def row(g):
    y = g.dropna(subset=["net10"])
    if not len(y):
        return dict(n=len(g), observed=0)
    by_asset = y.groupby("symbol").net10.agg(["sum", "count"])
    best = y.groupby("day").net10.sum().nlargest(3).index
    paired = y.dropna(subset=["mark_return_6", "entry_basis_6"])
    return dict(n=len(g), observed=len(y), days=y.day.nunique(), assets=y.symbol.nunique(),
                entered_discount=float((-y.entry_basis_6.dropna() >= .002).mean()),
                median_basis=-y.basis.median(), median_entry_basis=-y.entry_basis_6.median(),
                marked_pairs=len(paired), mark_drift=paired.mark_return_6.mean(),
                convergence=(paired.ret_6-paired.mark_return_6).mean(),
                gross=y.ret_6.mean(), funding=y.funding_6.mean(), net10=y.net10.mean(),
                net30=y.net30.mean(), median=y.net10.median(), positive=y.hit.mean(),
                risk=y["tail"].mean(), equal_day=y.groupby("day").net10.mean().mean(),
                delayed=y.pnl10_11.mean(), delay_count=y.pnl10_11.count(),
                ex_best3=y.loc[~y.day.isin(best), "net10"].mean(),
                leave_one_out=((y.net10.sum()-by_asset["sum"])/(len(y)-by_asset["count"])).min(),
                missing_loss=(y.net10.sum() - (len(g)-len(y)))/len(g),
                **mean_ci(y, "net10"))


def main():
    x = pd.read_parquet(OUT / "rotation.parquet")
    x = x[(x.arm == "ordinary") & x.confirmed].copy()
    x["temporary"] = x.prior_basis - x.basis >= .002
    stats, effects, assets = [], [], []
    for period, z in [*x.groupby("year"), ("all", x)]:
        for rule, cond in {"all": z.basis.notna(), "d5": z.basis <= -.0005,
                           "d20": z.basis <= -.002,
                           "temporary20": (z.basis <= -.002) & z.temporary,
                           "persistent20": (z.basis <= -.002) & ~z.temporary & z.prior_basis.notna()}.items():
            stats.append(dict(period=period, rule=rule, **row(z[cond])))
        for bp in [5, 20]:
            valid = z.dropna(subset=["basis", "net10"]).copy()
            valid["tag"] = (valid.basis <= -bp/1e4).astype(float)
            for target in ["net10", "tail"]:
                effects.append(dict(period=period, threshold=bp, target=target,
                                    **contrast(valid, "tag", target)))
    for (year, sym), z in x.groupby(["year", "symbol"]):
        deep = z[z.basis <= -.002]
        assets.append(dict(year=year, symbol=sym, ordinary=len(z), formed=len(deep), observed=deep.net10.count(),
                           net10=deep.net10.mean(), net30=deep.net30.mean(), risk=deep["tail"].mean()))
    s = pd.DataFrame(stats)
    s.to_csv(RESULTS / "rotation_economics.csv", index=False)
    pd.DataFrame(effects).to_csv(RESULTS / "rotation_contrasts.csv", index=False)
    pd.DataFrame(assets).to_csv(RESULTS / "rotation_assets.csv", index=False)
    print(s[s.rule.isin(["d20", "d5"]) | (s.period == "all")].round(5).to_string(index=False))
    # Absolute separation of training and target names. 2024 remains descriptive here.
    first = features(pd.read_parquet(OUT / "minutes.parquet"), True)
    pred = forecasts(first[first.arm == "ordinary"], features(x, True), "rotation", "tail", True)
    pred["gain"] = (pred.baseline-pred["tail"])**2 - (pred.ablation-pred["tail"])**2
    records = []
    for yr, z in [*pred.groupby("year"), ("later", pred)]:
        records.append(dict(year=yr, n=len(z), gain=z.gain.mean(), **mean_ci(z, "gain"),
                            high_tail=z[z.ablation_high]["tail"].mean(),
                            low_tail=z[~z.ablation_high]["tail"].mean()))
    print(records)
    pd.DataFrame(records).to_csv(RESULTS / "rotation_forecast.csv", index=False)


if __name__ == "__main__":
    main()
