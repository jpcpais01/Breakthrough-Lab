"""Two quick looks at Polymarket as it is today (exploratory, not registered).

  books    live order books of the football match-result markets that kick off in the next 4 days:
           gap between best bid and best ask, and what buying $100 costs over the midpoint.
           Uses the events already in $FB_DATA/pm/events (fetch_data.py pm_events).
  census   the 2,000 biggest closed events of the last 30 days: money and fee rate by category.

    python pm_census.py                      both, writes results/pm_census.json
    python pm_census.py census 2026-12-03    the census alone, for the 30 days to that date
"""
import collections
import datetime as dt
import glob
import json
import os
import sys
import time
import urllib.parse

import numpy as np

import fetch_data as F
from pipeline import DATA, OUT

SPORTS = (("nba", "NBA"), ("basketball", "Other basketball"), ("soccer", "Football"), ("nfl", "NFL"),
          ("cfb", "College football"), ("tennis", "Tennis"), ("nhl", "NHL"), ("hockey", "NHL"), ("mlb", "MLB"),
          ("ufc", "UFC"), ("mma", "UFC"), ("cricket", "Cricket"), ("f1", "F1"), ("golf", "Golf"), ("boxing", "Boxing"))


def category(tags):
    t = set(x.lower() for x in tags)
    if "esports" in t:
        return "Esports"
    if "sports" in t or "games" in t:
        return next((n for k, n in SPORTS if k in t), "Other sports")
    if t & {"crypto", "crypto prices"}:
        return "Crypto"
    if t & {"politics", "elections", "us election", "midterms", "global elections", "world elections"}:
        return "Politics"
    if t & {"weather", "climate"}:
        return "Weather"
    if "mentions" in t:
        return "Mentions"
    if t & {"economy", "fed", "finance", "business", "stocks", "economics", "fed rates", "inflation"}:
        return "Economy and finance"
    if t & {"geopolitics", "world", "middle east", "ukraine", "war"}:
        return "Geopolitics"
    if t & {"tech", "ai"}:
        return "Tech and AI"
    if t & {"culture", "pop culture", "movies", "music", "celebrities", "entertainment"}:
        return "Culture"
    return "Other"


def books(days=4, limit=240, dollars=100.0):
    now = time.time()
    rows = []
    for fn in glob.glob(os.path.join(DATA, "pm", "events", "*.json")):
        code = os.path.basename(fn).split("_")[0]
        for ev in json.load(open(fn, encoding="utf-8")):
            for m in F._pm_moneyline(ev):
                if m.get("closed"):
                    continue
                gs = (m.get("gameStartTime") or ev.get("startTime") or "").replace("Z", "+00:00").replace(" ", "T")
                if gs.endswith("+00"):
                    gs += ":00"
                try:
                    t = dt.datetime.fromisoformat(gs).timestamp()
                except ValueError:
                    continue
                if 0 < t - now < days * 86400:
                    rows.append((t, code, json.loads(m["clobTokenIds"])[0], (m.get("feeSchedule") or {}).get("rate")))
    rows.sort()
    out = []
    for t, code, tok, rate in rows[:limit]:
        st, body = F.http_get(F.CLOB + "/book?" + urllib.parse.urlencode({"token_id": tok}), tries=2)
        if st != 200:
            continue
        b = json.loads(body)
        bids = sorted((float(x["price"]) for x in b.get("bids") or []), reverse=True)
        asks = sorted((float(x["price"]), float(x["size"])) for x in b.get("asks") or [])
        if not bids or not asks:
            continue
        paid = got = 0.0
        for p, s in asks:                                   # walk the asks until `dollars` are spent
            take = min(s, (dollars - paid) / p)
            paid += take * p
            got += take
            if paid >= dollars - 1e-9:
                break
        mid = (bids[0] + asks[0][0]) / 2
        out.append({"league": code, "hours_to_kickoff": (t - now) / 3600, "bid": bids[0], "ask": asks[0][0],
                    "spread": asks[0][0] - bids[0], "over_mid": paid / got - mid if paid >= dollars - 0.1 else np.nan, "fee_rate": rate})
        time.sleep(0.03)
    sp = np.array([r["spread"] for r in out])
    om = np.array([r["over_mid"] for r in out])
    print("live football books read: %d (of %d markets kicking off within %d days)" % (len(out), len(rows), days))
    print("  best bid to best ask: median %.3f, mean %.4f, 10%% %.3f, 90%% %.3f" % (np.median(sp), sp.mean(), np.quantile(sp, 0.1), np.quantile(sp, 0.9)))
    print("  buying $%d, price paid over the midpoint: median %.4f, 90%% %.4f" % (dollars, np.nanmedian(om), np.nanquantile(om, 0.9)))
    by = collections.defaultdict(list)
    for r in out:
        by[r["league"]].append(r)
    for lg, v in sorted(by.items()):
        print("  %-5s n=%3d  spread median %.3f  over midpoint median %.4f  fee rate %s" % (
            lg, len(v), np.median([r["spread"] for r in v]), np.nanmedian([r["over_mid"] for r in v]), v[0]["fee_rate"]))
    return {"n": len(out), "spread_median": float(np.median(sp)), "spread_mean": float(sp.mean()),
            "over_mid_median": float(np.nanmedian(om)), "rows": out}


def census(days=30, top=2000, end=None):
    end = (dt.datetime.fromisoformat(end).replace(tzinfo=dt.timezone.utc) if end
           else dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0))
    start = end - dt.timedelta(days=days)
    rows = []
    for off in range(0, top, 100):
        q = {"closed": "true", "end_date_min": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_date_max": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "limit": 100, "offset": off, "order": "volume", "ascending": "false"}
        st, body = F.http_get(F.GAMMA + "/events?" + urllib.parse.urlencode(q), headers={"Accept-Encoding": "gzip"}, tries=3)
        if st != 200:
            print("  HTTP", st, "at offset", off)
            break
        evs = json.loads(body)
        if not evs:
            break
        for e in evs:
            ms = e.get("markets") or []
            rows.append({"title": e.get("title"), "volume": float(e.get("volume") or 0), "tags": [t.get("label") for t in e.get("tags") or []],
                         "fee_rate": max([float((m.get("feeSchedule") or {}).get("rate") or 0) if m.get("feesEnabled") else 0.0 for m in ms] or [0.0])})
    tot = sum(r["volume"] for r in rows)
    agg = collections.defaultdict(lambda: {"events": 0, "volume": 0.0, "rates": collections.Counter()})
    for r in rows:
        a = agg[category(r["tags"])]
        a["events"] += 1
        a["volume"] += r["volume"]
        a["rates"][r["fee_rate"]] += 1
    print("\n%d biggest closed events, %s to %s: $%.0fM, smallest $%.0fk" % (
        len(rows), start.date(), end.date(), tot / 1e6, rows[-1]["volume"] / 1e3 if rows else 0))
    res = {}
    for c, a in sorted(agg.items(), key=lambda x: -x[1]["volume"]):
        rate = a["rates"].most_common(1)[0][0]
        print("  %-20s %5d events  $%7.1fM  %5.1f%%  usual fee rate %.2f" % (c, a["events"], a["volume"] / 1e6, 100 * a["volume"] / tot, rate))
        res[c] = {"events": a["events"], "volume": a["volume"], "share": a["volume"] / tot, "usual_fee_rate": rate}
    return {"from": str(start.date()), "to": str(end.date()), "n": len(rows), "volume": tot, "by_category": res}


def main():
    args = sys.argv[1:]
    end = next((a for a in args if a[:2] == "20"), None)          # optional last day of the census, 2026-12-03
    what = [a for a in args if a != end] or ["books", "census"]
    p = os.path.join(OUT, "pm_census.json")
    out = json.load(open(p)) if os.path.exists(p) else {}
    out["read_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if "books" in what:
        out["books"] = books()
    if "census" in what:
        out["census"] = census(end=end)
    json.dump(out, open(p, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
