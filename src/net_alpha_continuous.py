"""Post-screen stability checks without year-end resets; no parameter search."""
import numpy as np
import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import Market, account
from net_alpha_screen import intervals


def continuous():
    blocks = [source(True), source()]
    x = pd.concat([a for a,b in blocks],ignore_index=True)
    y = pd.concat([b[b.lag==1] for a,b in blocks],ignore_index=True)
    # No overlap on actual exposure dates. Jan 1, 2023 feature formed on 2022-12-31.
    x = x.drop_duplicates(["day","symbol"],keep="last")
    days = pd.date_range("2021-01-01","2026-11-30",freq="D",tz="UTC")
    symbols = sorted(x.symbol.unique())
    def grid(data,col):
        return data.pivot(index="day",columns="symbol",values=col).reindex(
            index=days,columns=symbols).to_numpy(dtype=float)
    px = grid(y,"px")
    end = np.vstack([px[1:], np.full((1,len(symbols)),np.nan)])
    # Last 2022 settlement day may be unresolved across the two archive slices.
    m = Market(days,symbols,px,end,grid(y,"cash"),grid(y,"late_cash"),grid(y,"inactive")!=0,
               grid(x,"vol14"),grid(x,"volume_hour"),grid(x,"beta"))
    return m,x[x.eligible].sort_values(["day","symbol"])


def main():
    m,f = continuous()
    _, w = portfolio(m,f,"persistent")
    day, detail = account(m,w,detail=True)
    day["late"] = account(m,w,delay=1).net
    day["severe"] = account(m,w,gap_loss=1.,funding_reserve=60).net
    day["cost30"] = day.net-.002*day.turnover
    day["no_funding"] = day.net+day.paid
    day["no_receipts"] = day.net+np.minimum(detail["paid"],0.).sum(axis=1)
    day["capped"] = account(m,np.clip(w,-.01,.01)).net
    day["long_price"] = np.where(detail["notional"]>0,detail["price"],0.).sum(axis=1)
    day["short_price"] = np.where(detail["notional"]<0,detail["price"],0.).sum(axis=1)
    day["peak_name"] = abs(detail["notional"]).max(axis=1)
    day["rolling365"] = day.net.rolling(365).sum()
    day["rolling90"] = day.net.rolling(90).sum()
    day["drawdown"] = day.net.cumsum()-day.net.cumsum().cummax().clip(lower=0)
    day.to_csv(RESULTS/"continuous_daily.csv.gz",index_label="day",compression={"method":"gzip","mtime":0})
    estimates = []
    for yr, z in [*day.groupby(day.index.year), ("all",day), ("later",day[day.index.year>=2025])]:
        ix = m.days.get_indexer(z.index)
        contrib = detail["pnl"][ix].sum(axis=0)
        rank = np.argsort(-contrib)
        nav = np.r_[0.,z.net.cumsum().to_numpy()]
        monthly = z.net.groupby(z.index.strftime("%Y-%m")).sum()
        row = {k:z[k].sum() for k in ["net","gross","fee","slip","paid","reserve","late","cost30","stress",
                                        "severe","capped","no_funding","no_receipts","short_price","long_price"]}
        row.update(period=yr,days=len(z),live=(z.gross_exposure>0).sum(),max_gross=z.gross_exposure.max(),
                   sharpe=z.net.mean()/z.net.std()*np.sqrt(365),peak_name=z.peak_name.max(),
                   ex5=z.net.sum()-contrib[rank[:5]].sum(),top5=" ".join(m.symbols[i] for i in rank[:5]),
                   dd=(nav-np.maximum.accumulate(nav)).min(),worst_month=monthly.min(),wins=(monthly>0).sum(),
                   count=len(monthly),**intervals(z,35,draws=20000))
        estimates.append(row)
    report = pd.DataFrame(estimates)
    report.to_csv(RESULTS/"continuous.csv",index=False)
    print(report[["period","net","dd","stress","ex5","severe","no_funding","lo","adjusted"]].round(4).to_string(index=False))
    print("worst rolling year",day.rolling365.min(),day.rolling365.idxmin(), "worst rolling quarter",day.rolling90.min())


if __name__ == "__main__":
    main()