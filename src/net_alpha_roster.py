"""Independent spot-archive coverage check to limit traditional-asset contamination."""
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from net_alpha_data import BASE, RESULTS, ROOT, SOURCE, retrieve
from recovery_events import inventory
from recovery_source import LOCAL


def spot(record):
    s, m = record
    name = f"{s}-1h-{m}.zip"
    url = BASE.replace("/futures/um/", "/spot/")+f"/klines/{s}/1h/{name}.CHECKSUM"
    if not hasattr(LOCAL, "roster"):
        LOCAL.roster = requests.Session()
    for i in range(4):
        try:
            time.sleep(.2)
            r = LOCAL.roster.get(url, timeout=(6, 15))
            r.raise_for_status()
            sha, listed = r.text.split()
            if not re.fullmatch("[0-9a-f]{64}", sha) or listed.lstrip("*") != name:
                raise ValueError(name)
            return dict(symbol=s, month=m, spot_hash=sha)
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return dict(symbol=s, month=m, spot_hash="absent")
            if i == 3:
                raise
            time.sleep(2**i)


def first_months():
    src = ROOT/"data/inventory/binance_usdt_2023_2026"
    months = {}
    for path in src.glob("*.xml"):
        for s, d in re.findall(r"<Key>data/futures/um/monthly/klines/([A-Z0-9]+USDT)/1h/[^<]+-1h-(20\d\d-\d\d)\.zip</Key>",
                               path.read_text(encoding="utf-8")):
            months[s] = min(d, months.get(s,d))
    if not months:
        raise ValueError("No archive roster")
    return pd.Series(months, name="debut").rename_axis("symbol")


def populate(roster):
    inv = inventory("binance_usdt_2023_2026")
    selected = inv[inv.symbol.isin(roster.index[roster.spot_month.notna()])]
    items = [(s,m,k) for s,m in zip(selected.symbol,selected.month)
             for k in ["fundingRate","markPriceKlines"]]
    with sqlite3.connect(SOURCE, timeout=60) as db:
        done = set(db.execute("select symbol,month,kind from items"))
        with ThreadPoolExecutor(3) as pool:
            for row in pool.map(retrieve, [v for v in items if v not in done]):
                if row[3] == "retry":
                    raise ValueError(row[:3])
                db.execute("insert into items values(?,?,?,?,?)",row)
        db.commit()
        raw = pd.read_sql_query("select symbol,month,kind,sha from items",db)
        selected[["symbol","month","sha256"]].merge(raw,on=["symbol","month"],how="left").to_csv(
            RESULTS/"extra_sources.csv",index=False)


def main():
    debut = first_months()
    inv = inventory("binance_usdt_2023_2026")
    extra = inv[inv.symbol.isin(debut[debut >= "2025-11"].index) & (inv.month < "2026-11")]
    path = RESULTS/"additional_spot.csv"
    if not path.exists():
        with ThreadPoolExecutor(3) as pool:
            df = pd.DataFrame(pool.map(spot, zip(extra.symbol, extra.month)))
        df.to_csv(path,index=False)
    df = pd.read_csv(path)
    verified = df[~df.spot_hash.eq("absent") & ~df.symbol.isin(["XAUTUSDT","PAXGUSDT"])]
    roster = pd.concat([debut,verified.groupby("symbol").month.min().rename("spot_month")],axis=1)
    roster.to_csv(RESULTS/"debut.csv")
    print("archive months",len(roster),"extra",roster.spot_month.count(),flush=True)
    print(",".join(verified.symbol.unique()),flush=True)
    populate(roster)


if __name__ == "__main__":
    main()
