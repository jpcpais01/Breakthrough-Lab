#!/usr/bin/env python3
"""Fetch the raw data for the football 1X2 predictor. Standard library only.

The cloud container is blocked from these hosts, so this runs on a machine with open
internet (a PC or a pod). It is resumable: a file that already exists is skipped, except
files of the running season, which are always fetched again.

    python fetch_data.py fd tm us --out DIR        results+odds, Transfermarkt tables, Understat xG
    python fetch_data.py pm_sports --out DIR       list Polymarket's sports (pick the football codes)
    python fetch_data.py pm_events --out DIR --pm-sports epl,lal,...
    python fetch_data.py pm_prices --out DIR [--limit 20]
    python fetch_data.py bundle --out DIR          zip everything into a few files for transfer

Sources
  fd  football-data.co.uk    results, match stats, pre-match and closing odds (free CSVs)
  tm  transfermarkt-datasets games, lineups, appearances, market values (public bucket, frozen July 2026)
  us  understat.com          expected goals per match, top 5 leagues and Russia, from 2014/15
  pm  Polymarket             match events (Gamma API) and price history (CLOB API)
"""
import argparse
import gzip
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

FD_DIVS = ["E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "D1", "D2", "I1", "I2", "SP1", "SP2",
           "F1", "F2", "N1", "B1", "P1", "T1", "G1"]
FD_FIRST_SEASON = 2005            # season 2005/06
FD_EXTRA = ["AUT", "DNK", "SWZ", "POL", "ROU", "RUS", "SWE", "NOR", "FIN", "IRL"]
TM_TABLES = ["competitions", "clubs", "players", "games", "appearances", "player_valuations",
             "club_games", "game_events", "game_lineups", "transfers"]
TM_BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
US_LEAGUES = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1", "RFPL"]
US_FIRST_SEASON = 2014


def current_season_start(now=None):
    t = time.gmtime(now)
    return t.tm_year if t.tm_mon >= 7 else t.tm_year - 1


def http_get(url, headers=None, timeout=60, tries=4, pause=2.0):
    """Return (status, bytes). Retries on network errors, 429 and 5xx. Never raises."""
    h = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        h.update(headers)
    last = (0, b"")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return r.status, body
        except urllib.error.HTTPError as e:
            last = (e.code, b"")
            if e.code not in (429, 500, 502, 503, 504):
                return last
        except Exception as e:  # timeouts, resets, DNS
            last = (0, str(e).encode())
        time.sleep(pause * (2 ** i))
    return last


def save(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(body)
    os.replace(tmp, path)


def have(path, min_bytes=200):
    return os.path.exists(path) and os.path.getsize(path) >= min_bytes


# ----------------------------------------------------------------------------- football-data
def fetch_fd(out, force=False):
    d = os.path.join(out, "fd")
    cur = current_season_start()
    ok = miss = skip = 0
    for y in range(FD_FIRST_SEASON, cur + 1):
        code = "%02d%02d" % (y % 100, (y + 1) % 100)
        for div in FD_DIVS:
            path = os.path.join(d, "%s_%s.csv" % (code, div))
            if have(path) and y < cur and not force:
                skip += 1
                continue
            st, body = http_get("https://www.football-data.co.uk/mmz4281/%s/%s.csv" % (code, div))
            if st == 200 and len(body) > 200 and b"<html" not in body[:300].lower():
                save(path, body)
                ok += 1
            else:
                miss += 1
                print("  fd miss", code, div, st, flush=True)
            time.sleep(0.25)
    for name in FD_EXTRA:
        st, body = http_get("https://www.football-data.co.uk/new/%s.csv" % name)
        if st == 200 and len(body) > 200:
            save(os.path.join(d, "extra_%s.csv" % name), body)
            ok += 1
        else:
            miss += 1
            print("  fd miss extra", name, st, flush=True)
        time.sleep(0.25)
    for name in ["notes.txt", "fixtures.csv"]:
        st, body = http_get("https://www.football-data.co.uk/" + name)
        if st == 200:
            save(os.path.join(d, name), body)
    print("fd: fetched %d, skipped %d, missing %d" % (ok, skip, miss), flush=True)


# ----------------------------------------------------------------------------- transfermarkt
def fetch_tm(out, force=False):
    d = os.path.join(out, "tm")
    for t in TM_TABLES:
        path = os.path.join(d, t + ".csv.gz")
        if have(path, 1000) and not force:
            print("  tm have", t, flush=True)
            continue
        st, body = http_get(TM_BASE + t + ".csv.gz", timeout=600)
        if st == 200 and len(body) > 1000:
            save(path, body)
            print("  tm ok %s %.1f MB" % (t, len(body) / 1e6), flush=True)
        else:
            print("  tm MISS", t, st, flush=True)


# ----------------------------------------------------------------------------- understat
def fetch_us(out, force=False):
    """Understat moved from JSON embedded in the page to an XHR endpoint in 2025. Try the
    endpoint first, then the page; keep whichever body holds the match list."""
    d = os.path.join(out, "us")
    cur = current_season_start()
    ok = miss = skip = 0
    for lg in US_LEAGUES:
        for y in range(US_FIRST_SEASON, cur + 1):
            path = os.path.join(d, "%s_%d.json" % (lg, y))
            if have(path, 5000) and y < cur and not force:
                skip += 1
                continue
            page = "https://understat.com/league/%s/%d" % (lg, y)
            st, body = http_get("https://understat.com/getLeagueData/%s/%d" % (lg, y),
                                headers={"X-Requested-With": "XMLHttpRequest", "Referer": page,
                                         "Accept": "application/json, text/javascript, */*; q=0.01"})
            good = False
            if st == 200 and len(body) > 5000:
                try:
                    j = json.loads(body)
                    good = isinstance(j, dict) and "dates" in j
                except Exception:
                    good = False
                if good:
                    save(path, json.dumps({"dates": j["dates"]}).encode())
            if not good:
                st, body = http_get(page)
                m = re.search(rb"datesData\s*=\s*JSON\.parse\('(.*?)'\)", body or b"", re.S)
                if st == 200 and m:
                    txt = m.group(1).decode("unicode_escape")
                    save(path, json.dumps({"dates": json.loads(txt)}).encode())
                    good = True
            if good:
                ok += 1
            else:
                miss += 1
                print("  us miss", lg, y, st, len(body or b""), flush=True)
            time.sleep(1.0)
    print("us: fetched %d, skipped %d, missing %d" % (ok, skip, miss), flush=True)


# ----------------------------------------------------------------------------- polymarket
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


def fetch_pm_sports(out):
    st, body = http_get(GAMMA + "/sports")
    if st != 200:
        print("pm sports: HTTP", st, body[:200])
        return []
    save(os.path.join(out, "pm", "sports.json"), body)
    sports = json.loads(body)
    for s in sports:
        print("  %-12s series=%s tags=%s" % (s.get("sport"), s.get("series"), s.get("tags")), flush=True)
    return sports


def fetch_pm_events(out, codes, force=False):
    d = os.path.join(out, "pm", "events")
    path = os.path.join(out, "pm", "sports.json")
    sports = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else fetch_pm_sports(out)
    by = {s.get("sport"): s for s in sports}
    save(os.path.join(out, "pm", "sports_selected.txt"), ",".join(codes).encode())
    for code in codes:
        s = by.get(code)
        if not s:
            print("  pm unknown sport", code, flush=True)
            continue
        for series in str(s.get("series", "")).split(","):
            series = series.strip()
            if not series:
                continue
            for closed in ("true", "false"):
                off, n = 0, 0
                while True:
                    p = os.path.join(d, "%s_%s_%s_%05d.json" % (code, series, closed, off))
                    if have(p, 2) and closed == "true" and not force:
                        page = json.load(open(p, encoding="utf-8"))
                    else:
                        q = urllib.parse.urlencode({"series_id": series, "closed": closed, "limit": 100,
                                                    "offset": off, "order": "id", "ascending": "true"})
                        st, body = http_get(GAMMA + "/events?" + q)
                        if st != 200:
                            print("  pm events HTTP", st, code, series, closed, off, flush=True)
                            break
                        page = json.loads(body)
                        # a short last page of closed events will grow, so do not cache it
                        if len(page) == 100 or closed == "false":
                            save(p, body)
                        else:
                            save(p + ".last", body)
                        time.sleep(0.2)
                    n += len(page)
                    if len(page) < 100:
                        break
                    off += 100
                print("  pm %s series %s closed=%s: %d events" % (code, series, closed, n), flush=True)


def _ts(s):
    """Parse the time formats Gamma uses ('2025-03-16 13:30:00+00', ISO with Z) to epoch seconds."""
    if not s:
        return None
    s = str(s).strip().replace("T", " ").replace("Z", "+00")
    m = re.match(r"(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d)(?::(\d\d))?", s)
    if not m:
        return None
    import calendar
    y, mo, dd, hh, mi, ss = (int(x) if x else 0 for x in m.groups())
    return calendar.timegm((y, mo, dd, hh, mi, ss))


def pm_iter_markets(out):
    """Yield one dict per moneyline market (home win, draw, away win) of every saved event."""
    d = os.path.join(out, "pm", "events")
    seen = set()
    for fn in sorted(os.listdir(d)):
        if not (fn.endswith(".json") or fn.endswith(".json.last")):
            continue
        for ev in json.load(open(os.path.join(d, fn), encoding="utf-8")):
            for m in ev.get("markets") or []:
                kind = (m.get("sportsMarketType") or "").lower()
                if kind not in ("", "moneyline"):
                    continue
                try:
                    tokens = json.loads(m.get("clobTokenIds") or "[]")
                except Exception:
                    tokens = []
                if not tokens or m.get("id") in seen:
                    continue
                seen.add(m.get("id"))
                kick = _ts(m.get("gameStartTime")) or _ts(ev.get("startTime")) or _ts(ev.get("endDate"))
                yield {"sport": fn.split("_")[0], "event_id": ev.get("id"), "event_slug": ev.get("slug"),
                       "event_title": ev.get("title"), "market_id": m.get("id"),
                       "condition_id": m.get("conditionId"), "question": m.get("question"),
                       "group": m.get("groupItemTitle"), "kind": kind, "kickoff": kick,
                       "token_yes": tokens[0], "volume": m.get("volume"),
                       "outcome_prices": m.get("outcomePrices"), "closed": m.get("closed")}


def _price_history(token, kick):
    """10-minute bars from 48 h before kickoff to 2.5 h after. Falls back to coarser bars."""
    tries = [("f10", {"market": token, "startTs": kick - 48 * 3600, "endTs": kick + 9000, "fidelity": 10}),
             ("f60", {"market": token, "startTs": kick - 48 * 3600, "endTs": kick + 9000, "fidelity": 60}),
             ("max720", {"market": token, "interval": "max", "fidelity": 720})]
    for mode, q in tries:
        st, body = http_get(CLOB + "/prices-history?" + urllib.parse.urlencode(q), tries=5)
        if st == 200:
            try:
                h = json.loads(body).get("history") or []
            except Exception:
                h = []
            if h:
                return mode, [[int(x["t"]), float(x["p"])] for x in h]
        elif st in (0, 429):
            time.sleep(5)
    return "none", []


def fetch_pm_prices(out, limit=0, workers=6):
    path = os.path.join(out, "pm", "prices.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["token_yes"])
            except Exception:
                pass
    todo = [m for m in pm_iter_markets(out) if m["token_yes"] not in done and m["kickoff"]
            and m["kickoff"] < time.time()]
    if limit:
        todo = todo[-limit:]
    print("pm prices: %d done, %d to fetch" % (len(done), len(todo)), flush=True)
    lock = threading.Lock()
    f = open(path, "a", encoding="utf-8")
    count = {"n": 0, "empty": 0}

    def work(m):
        mode, hist = _price_history(m["token_yes"], m["kickoff"])
        m = dict(m, mode=mode, history=hist)
        with lock:
            f.write(json.dumps(m) + "\n")
            count["n"] += 1
            count["empty"] += (mode == "none")
            if count["n"] % 500 == 0:
                f.flush()
                print("  %d / %d (empty %d)" % (count["n"], len(todo), count["empty"]), flush=True)
        time.sleep(0.05)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    f.close()
    print("pm prices: fetched %d, of which empty %d" % (count["n"], count["empty"]), flush=True)


# ----------------------------------------------------------------------------- bundle
def bundle(out):
    """Zip each source into one file under OUT/bundles (the transfer limit is 50 files a call)."""
    b = os.path.join(out, "bundles")
    os.makedirs(b, exist_ok=True)
    for name in ["fd", "us", "pm"]:
        src = os.path.join(out, name)
        if not os.path.isdir(src):
            continue
        z = os.path.join(b, name + ".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, _, files in os.walk(src):
                for fn in files:
                    full = os.path.join(root, fn)
                    zf.write(full, os.path.relpath(full, out))
        print("bundle %s %.1f MB" % (z, os.path.getsize(z) / 1e6), flush=True)
    tm = os.path.join(out, "tm")
    if os.path.isdir(tm):
        for fn in sorted(os.listdir(tm)):
            print("tm file %s %.1f MB" % (fn, os.path.getsize(os.path.join(tm, fn)) / 1e6), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["fd", "tm", "us", "pm_sports", "pm_events", "pm_prices", "bundle"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pm-sports", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for w in a.what:
        print("==", w, flush=True)
        if w == "fd":
            fetch_fd(a.out, a.force)
        elif w == "tm":
            fetch_tm(a.out, a.force)
        elif w == "us":
            fetch_us(a.out, a.force)
        elif w == "pm_sports":
            fetch_pm_sports(a.out)
        elif w == "pm_events":
            codes = [c for c in a.pm_sports.split(",") if c]
            if not codes:
                sys.exit("pass --pm-sports with the football codes printed by pm_sports")
            fetch_pm_events(a.out, codes, a.force)
        elif w == "pm_prices":
            fetch_pm_prices(a.out, a.limit, a.workers)
        elif w == "bundle":
            bundle(a.out)


if __name__ == "__main__":
    main()
