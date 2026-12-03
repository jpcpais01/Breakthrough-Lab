#!/usr/bin/env python3
"""Fetch the raw data for the football 1X2 predictor. Standard library only.

The cloud container is blocked from these hosts, so this runs on a machine with open
internet (a PC or a pod). It is resumable: a file that already exists is skipped, except
files of the running season, which are always fetched again.

    python fetch_data.py fd tm us --out DIR        results+odds, Transfermarkt tables, Understat xG
    python fetch_data.py pm_sports --out DIR       list Polymarket's sports (pick the football codes)
    python fetch_data.py pm_events --out DIR --pm-sports epl,lal,...
    python fetch_data.py pm_prices --out DIR [--limit 20]     (--limit -20: the 20 oldest markets)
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


# sports.json names only the series a league uses now (from season 2025/26). Older matches sit in an older
# series (EPL only, series 36, season 2024/25) or in no series at all, under the league tag with a
# "League: A vs. B" title (a few big matches of 2024/25). The title gates those, because the league tags also
# hold other things (the EPL tag has Euro 2024 and Copa America matches).
PM_LEGACY = {"epl": {"series": ["36"], "titles": ["EPL"]},
             "lal": {"titles": ["La Liga"]},
             "bun": {"titles": ["Bundesliga"]},
             "sea": {"titles": ["Serie A", "Italian Serie A"]},
             "fl1": {"titles": ["Ligue 1"]},
             "por": {"titles": ["Primeira Liga"]}}
PM_GENERIC_TAGS = {"1", "100639", "100350"}      # Sports, Games, Soccer


def _pm_moneyline(ev):
    """The markets of an event that can be match-result markets. Since 2026 a match has many side events
    (player props, exact score, corners...), all typed; the match-result ones are 'moneyline' or untyped."""
    return [m for m in ev.get("markets") or []
            if (m.get("sportsMarketType") or "moneyline") == "moneyline" and m.get("clobTokenIds")]


def _pm_crawl(params, keep):
    """All events of one /events/keyset stream that `keep` accepts, or None on an HTTP error.
    Offset paging on /events stops at offset 2000, and pages above 50 events are served gzipped only."""
    got, n, cursor = [], 0, None
    while True:
        q = dict(params, limit=100)
        if cursor:
            q["after_cursor"] = cursor
        st, body = http_get(GAMMA + "/events/keyset?" + urllib.parse.urlencode(q),
                            headers={"Accept-Encoding": "gzip"})
        if st != 200:
            print("  pm events HTTP", st, params, flush=True)
            return None
        j = json.loads(body)
        evs = j.get("events") or []
        n += len(evs)
        got += [e for e in evs if keep(e)]
        cursor = j.get("next_cursor")
        if not cursor or not evs:
            return got
        time.sleep(0.1)


def fetch_pm_events(out, codes, force=False):
    """One file per league and source: CODE_sSERIES.json and CODE_tTAG.json (events of no series). Only events
    that hold a match-result market are kept, which is about 3% of the bytes. Always fetched again (it is quick)."""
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
        legacy = PM_LEGACY.get(code, {})
        jobs = []
        for series in [x.strip() for x in str(s.get("series", "")).split(",")] + legacy.get("series", []):
            if series:
                jobs.append(("s" + series, {"series_id": series}, lambda e: bool(_pm_moneyline(e))))
        if legacy.get("titles"):
            pre = tuple(t.lower() + ":" for t in legacy["titles"])
            for tag in [x.strip() for x in str(s.get("tags", "")).split(",")]:
                if tag and tag not in PM_GENERIC_TAGS:
                    jobs.append(("t" + tag, {"tag_id": tag}, lambda e, pre=pre, code=code: not e.get("series")
                                 and bool(_pm_moneyline(e)) and ((e.get("title") or "").strip().lower().startswith(pre)
                                                                 or (e.get("slug") or "").startswith(code + "-"))))
        for stem, params, keep in jobs:
            evs = _pm_crawl(params, keep)
            if evs is None:
                continue
            save(os.path.join(d, "%s_%s.json" % (code, stem)), json.dumps(evs).encode())
            print("  pm %s %s: %d match events" % (code, stem, len(evs)), flush=True)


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


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _pm_three_way(ev):
    """(home name, away name, {"home": market, "draw": market, "away": market}) of a match event, or None.
    The home team is the first one of the title ("A vs. B", or "League: A vs. B" before 2025/26)."""
    ms = _pm_moneyline(ev)
    if len(ms) != 3:
        return None
    draw = [m for m in ms if "draw" in (m.get("slug") or "").lower() or "draw" in (m.get("question") or "").lower()]
    names = re.split(r"\s+vs\.?\s+", re.sub(r"^[^:]{0,40}:\s*", "", ev.get("title") or "").strip())
    if len(draw) != 1 or len(names) != 2:
        return None
    teams = [m for m in ms if m is not draw[0]]
    es, parts = ev.get("slug") or "", (ev.get("slug") or "").split("-")
    side = []
    for m in teams:
        s, ms_ = None, m.get("slug") or ""
        if len(parts) >= 6 and parts[1] != parts[2] and ms_.startswith(es + "-"):   # code-home-away-yyyy-mm-dd-x
            s = {parts[1]: 0, parts[2]: 1}.get(ms_[len(es) + 1:])
        q = re.match(r"will (.+?) (?:beat|win)\b", _norm(m.get("question")))
        for label in (_norm(m.get("groupItemTitle")), q.group(1) if q else ""):
            hit = [i for i in (0, 1) if label and label == _norm(names[i])]
            if s is None and len(hit) != 1:
                hit = [i for i in (0, 1) if label and (label in _norm(names[i]) or _norm(names[i]) in label)]
            if s is None and len(hit) == 1:
                s = hit[0]
        side.append(s)
    if side[0] is None and side[1] is not None:
        side[0] = 1 - side[1]
    if side[1] is None and side[0] is not None:
        side[1] = 1 - side[0]
    if sorted(side, key=str) != [0, 1]:
        return None
    return names[0], names[1], {"home": teams[side.index(0)], "draw": draw[0], "away": teams[side.index(1)]}


def pm_iter_markets(out, stats=None):
    """Yield the three match-result markets (side home, draw, away) of every saved match event.
    game_start is the gameStartTime most of the three markets agree on, event_start the event's own startTime.
    They differ in about 1 event in 1000. More than 40 h apart means a postponed match (the markets keep the
    first date, the event gets the new one) or a typed-wrong month, and kickoff is then event_start. Closer
    than that either can be the wrong one: kickoff is game_start, and the price windows hold both."""
    d = os.path.join(out, "pm", "events")
    seen = set()
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        for ev in json.load(open(os.path.join(d, fn), encoding="utf-8")):
            if ev.get("id") in seen:
                continue
            seen.add(ev.get("id"))
            tw = _pm_three_way(ev)
            if stats is not None:
                stats["events" if tw else "not_three_way"] = stats.get("events" if tw else "not_three_way", 0) + 1
            if not tw:
                continue
            home, away, by_side = tw
            times = [t for t in (_ts(m.get("gameStartTime")) for m in by_side.values()) if t]
            start = _ts(ev.get("startTime"))
            game = max(set(times), key=times.count) if times else None
            if len(set(times)) == len(times) > 1 and start:      # no two markets agree
                game = None
            kick = start if start and (not game or abs(start - game) > 40 * 3600) else game
            for side, m in by_side.items():
                tokens = json.loads(m["clobTokenIds"])
                if not tokens:
                    continue
                yield {"sport": fn.split("_")[0], "event_id": ev.get("id"), "event_slug": ev.get("slug"),
                       "event_title": ev.get("title"), "series_id": ",".join(x.get("id") for x in ev.get("series") or []),
                       "home": home, "away": away, "side": side, "kickoff": kick, "game_start": game, "event_start": start,
                       "score": ev.get("score"), "market_id": m.get("id"),
                       "condition_id": m.get("conditionId"), "question": m.get("question"),
                       "group": m.get("groupItemTitle"), "kind": (m.get("sportsMarketType") or "").lower(),
                       "token_yes": tokens[0], "token_no": tokens[1] if len(tokens) > 1 else None,
                       "volume": m.get("volume"), "outcome_prices": m.get("outcomePrices"), "closed": m.get("closed")}


PM_RATE = 7.0                      # CLOB requests a second, over all threads
_rate = {"lock": threading.Lock(), "next": 0.0}


def _history(q):
    """One prices-history call: a list of [t, p] (maybe empty), or None when the request itself failed."""
    with _rate["lock"]:
        now = time.time()
        at = max(now, _rate["next"])
        _rate["next"] = at + 1.0 / PM_RATE
    time.sleep(max(0.0, at - now))
    st, body = http_get(CLOB + "/prices-history?" + urllib.parse.urlencode(q), tries=5)
    if st != 200:
        return None
    try:
        return [[int(x["t"]), float(x["p"])] for x in json.loads(body).get("history") or []]
    except Exception:
        return None


def _price_history(token, kick, kick2=None):
    """(mode, 10-minute bars from 48 h before kickoff to 2.5 h after, mode_fine, 1-minute bars from 2 h before
    kickoff to 10 min after), or None when a request failed. Each falls back to coarser bars if it comes empty.
    startTs/endTs windows are served in full for markets resolved long ago; interval=max is not (it comes
    empty or in 12-hour bars). kick2 is a second candidate kickoff: both windows are widened to hold it,
    as long as that stays within the 1-minute bars the API serves in one call."""
    lo, hi = kick, kick
    if kick2 and abs(kick2 - kick) <= 40 * 3600:
        lo, hi = min(kick, kick2), max(kick, kick2)
    res = []
    for tries in ([("f10", {"startTs": lo - 48 * 3600, "endTs": hi + 9000, "fidelity": 10}),
                   ("f60", {"startTs": lo - 48 * 3600, "endTs": hi + 9000, "fidelity": 60}),
                   ("max720", {"interval": "max", "fidelity": 720})],
                  [("f1", {"startTs": lo - 7200, "endTs": hi + 600, "fidelity": 1}),
                   ("f5", {"startTs": lo - 7200, "endTs": hi + 600, "fidelity": 5})]):
        got = ("none", [])
        for mode, q in tries:
            h = _history(dict(q, market=token))
            if h is None:
                return None
            if h:
                got = (mode, h)
                break
        res += got
    return res


def fetch_pm_prices(out, limit=0, workers=6):
    """Appends one line per market to pm/prices.jsonl. Resumable: a market whose request failed is not
    written, so the next run takes it again. --limit N takes the N newest markets, --limit -N the N oldest."""
    path = os.path.join(out, "pm", "prices.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["token_yes"])
            except Exception:
                pass
    stats = {}
    todo = [m for m in pm_iter_markets(out, stats) if m["token_yes"] not in done and m["kickoff"]
            and m["kickoff"] < time.time()]
    todo.sort(key=lambda m: (m["kickoff"], m["event_id"]))
    if limit:
        todo = todo[-limit:] if limit > 0 else todo[:-limit]
    print("pm prices: %s; %d markets done, %d to fetch" % (stats, len(done), len(todo)), flush=True)
    lock = threading.Lock()
    f = open(path, "a", encoding="utf-8")
    count = {"n": 0, "empty": 0, "failed": 0}

    def work(m):
        r = _price_history(m["token_yes"], m["kickoff"], m["game_start"] if m["kickoff"] == m["event_start"]
                           else m["event_start"])
        with lock:
            if r is None:
                count["failed"] += 1
                return
            f.write(json.dumps(dict(m, mode=r[0], history=r[1], mode_fine=r[2], history_fine=r[3])) + "\n")
            count["n"] += 1
            count["empty"] += (r[0] == "none")
            if count["n"] % 500 == 0:
                f.flush()
                print("  %d / %d (empty %d, failed %d)" % (count["n"], len(todo), count["empty"], count["failed"]),
                      flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    f.close()
    print("pm prices: fetched %d, of which empty %d; failed %d (run again to retry)"
          % (count["n"], count["empty"], count["failed"]), flush=True)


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
