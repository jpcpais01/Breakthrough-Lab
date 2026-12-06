"""Record the Hyperliquid EUR perp (trade.xyz) next to a fast EUR/USD reference, for the lag test.

Writes one gzip JSON-lines file per hour into OUT_DIR, each line: {"src", "ts" (local receive time, ms), "data"}.
  hl_book   best levels of the EUR perp book (l2Book)
  hl_trade  its trades
  hl_ctx    its oracle and mark price (activeAssetCtx), to see how often the oracle moves
  bn_book   Binance EUR/USDT best bid/ask (bookTicker), a free real-time EUR/USD proxy

UNTESTED: the cloud container that wrote this cannot reach either API. Run on any machine with open internet:
  pip install websockets requests && python fx/hl_recorder.py hl_data
Leave it running for at least 3 trading days, then: python fx/hl_lag_test.py hl_data
"""
import asyncio, gzip, json, os, sys, time
import requests
import websockets

OUT = sys.argv[1] if len(sys.argv) > 1 else "hl_data"
HL_WS, HL_INFO = "wss://api.hyperliquid.xyz/ws", "https://api.hyperliquid.xyz/info"
BN_WS = "wss://stream.binance.com:9443/ws/eurusdt@bookTicker"


def find_eur_coin():
    """Ask the xyz dex for its universe and pick the EUR market (name is 'xyz:EUR' or similar)."""
    meta = requests.post(HL_INFO, json={"type": "meta", "dex": "xyz"}, timeout=20).json()
    names = [a["name"] for a in meta["universe"]]
    eur = [n for n in names if "EUR" in n.upper()]
    if not eur:
        raise SystemExit(f"no EUR market on xyz; markets: {names}")
    print("xyz markets with EUR:", eur, "-> using", eur[0], flush=True)
    return eur[0]


class Sink:
    def __init__(self):
        self.hour, self.f = None, None

    def write(self, src, data):
        now = time.time()
        hour = time.strftime("%Y%m%d_%H", time.gmtime(now))
        if hour != self.hour:
            if self.f:
                self.f.close()
            os.makedirs(OUT, exist_ok=True)
            self.f, self.hour = gzip.open(f"{OUT}/{hour}.jsonl.gz", "at"), hour
        self.f.write(json.dumps({"src": src, "ts": int(now * 1000), "data": data}) + "\n")


async def hl(sink, coin):
    while True:
        try:
            async with websockets.connect(HL_WS, ping_interval=20) as ws:
                for sub in [{"type": "l2Book", "coin": coin}, {"type": "trades", "coin": coin},
                            {"type": "activeAssetCtx", "coin": coin}]:
                    await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))
                async for msg in ws:
                    m = json.loads(msg)
                    ch = m.get("channel")
                    if ch == "l2Book":
                        lv = m["data"]["levels"]
                        sink.write("hl_book", {"time": m["data"]["time"], "bids": lv[0][:5], "asks": lv[1][:5]})
                    elif ch == "trades":
                        sink.write("hl_trade", m["data"])
                    elif ch == "activeAssetCtx":
                        sink.write("hl_ctx", m["data"])
        except Exception as e:  # reconnect on any drop
            print("hl reconnect:", repr(e), flush=True)
            await asyncio.sleep(3)


async def binance(sink):
    while True:
        try:
            async with websockets.connect(BN_WS, ping_interval=20) as ws:
                async for msg in ws:
                    m = json.loads(msg)
                    sink.write("bn_book", {"b": m["b"], "a": m["a"], "B": m["B"], "A": m["A"], "u": m["u"]})
        except Exception as e:
            print("binance reconnect:", repr(e), flush=True)
            await asyncio.sleep(3)


async def main():
    coin = find_eur_coin()
    sink = Sink()
    await asyncio.gather(hl(sink, coin), binance(sink))


if __name__ == "__main__":
    asyncio.run(main())
