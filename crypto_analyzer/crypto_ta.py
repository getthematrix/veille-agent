"""
crypto_ta.py — Outil d'analyse technique crypto façon TradingView.

Conçu pour fonctionner dans Carnets (Jupyter sur iPad/iPhone) :
n'utilise que numpy, pandas, matplotlib et la bibliothèque standard
(pas de TA-Lib, pas de mplfinance, pas de dépendance compilée).

Utilisation rapide dans un notebook :

    from crypto_ta import *
    df = get_ohlcv("BTC", "4h", limit=300)
    chart(df, "BTC/USDT 4h", overlays=["ema20", "ema50", "bb"], panels=["rsi", "macd"])
    print_rating(df)

Sources de données (publiques, sans clé API), essayées dans l'ordre :
Binance -> Kraken -> CoinGecko.  `get_ohlcv(..., source="demo")` génère
des données fictives pour tester hors connexion.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

__all__ = [
    "get_ohlcv", "add_indicators", "fmt_price", "chart", "rating", "print_rating",
    "multi_timeframe", "screener", "support_resistance", "fibonacci",
    "backtest_ma_cross", "dashboard",
    "sma", "ema", "rsi", "macd", "bollinger", "stochastic", "atr",
    "vwap", "cci", "williams_r", "obv", "adx", "ichimoku",
]

# ---------------------------------------------------------------------------
# 1. Récupération des données
# ---------------------------------------------------------------------------

INTERVALS = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]
_KRAKEN_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60,
               "4h": 240, "1d": 1440, "1w": 10080}
_PANDAS_FREQ = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
                "1h": "1h", "4h": "4h", "1d": "1D", "1w": "7D"}
_COINGECKO_IDS = {
    "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana", "BNB": "binancecoin",
    "XRP": "ripple", "ADA": "cardano", "DOGE": "dogecoin", "AVAX": "avalanche-2",
    "DOT": "polkadot", "LINK": "chainlink", "MATIC": "matic-network",
    "POL": "polygon-ecosystem-token", "LTC": "litecoin", "TRX": "tron",
    "ATOM": "cosmos", "UNI": "uniswap", "XLM": "stellar", "NEAR": "near",
    "APT": "aptos", "ARB": "arbitrum", "OP": "optimism", "SUI": "sui",
    "PEPE": "pepe", "SHIB": "shiba-inu", "TON": "the-open-network",
}

_UA = {"User-Agent": "crypto-ta-notebook/1.0"}


def _get_json(url: str, timeout: int = 15):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _split_symbol(symbol: str, quote: str):
    s = symbol.upper().replace("/", "").replace("-", "")
    for q in ("USDT", "USDC", "BUSD", "USD", "EUR", "BTC", "ETH"):
        if s.endswith(q) and len(s) > len(q):
            return s[: -len(q)], q
    return s, quote.upper()


def _from_binance(base, quote, interval, limit):
    pair = base + quote
    params = urllib.parse.urlencode({"symbol": pair, "interval": interval,
                                     "limit": min(limit, 1000)})
    last_err = None
    # data-api.binance.vision est le miroir public de données de marché
    for host in ("https://data-api.binance.vision", "https://api.binance.com"):
        try:
            raw = _get_json(f"{host}/api/v3/klines?{params}")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    else:
        raise last_err
    df = pd.DataFrame(raw, columns=["time", "open", "high", "low", "close",
                                    "volume", "close_time", "qav", "trades",
                                    "tbav", "tqav", "ignore"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df[["time", "open", "high", "low", "close", "volume"]]


def _from_kraken(base, quote, interval, limit):
    if interval not in _KRAKEN_MIN:
        raise ValueError("intervalle non supporté par Kraken")
    kb = "XBT" if base == "BTC" else base
    kq = "USD" if quote in ("USDT", "USDC", "BUSD") else quote
    url = (f"https://api.kraken.com/0/public/OHLC?pair={kb}{kq}"
           f"&interval={_KRAKEN_MIN[interval]}")
    data = _get_json(url)
    if data.get("error"):
        raise ValueError(data["error"])
    key = next(k for k in data["result"] if k != "last")
    df = pd.DataFrame(data["result"][key],
                      columns=["time", "open", "high", "low", "close",
                               "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(df["time"].astype(int), unit="s")
    return df[["time", "open", "high", "low", "close", "volume"]].tail(limit)


def _from_coingecko(base, quote, interval, limit):
    cid = _COINGECKO_IDS.get(base)
    if cid is None:
        res = _get_json("https://api.coingecko.com/api/v3/search?query="
                        + urllib.parse.quote(base))
        coins = [c for c in res.get("coins", []) if c["symbol"].upper() == base]
        if not coins:
            raise ValueError(f"{base} introuvable sur CoinGecko")
        cid = coins[0]["id"]
    vs = "usd" if quote in ("USDT", "USDC", "BUSD", "USD") else quote.lower()
    # CoinGecko choisit la granularité selon la durée demandée
    if interval in ("1m", "5m", "15m", "30m"):
        days = 1
    elif interval in ("1h", "4h"):
        days = 30
    else:
        days = 365
    raw = _get_json(f"https://api.coingecko.com/api/v3/coins/{cid}/ohlc"
                    f"?vs_currency={vs}&days={days}")
    df = pd.DataFrame(raw, columns=["time", "open", "high", "low", "close"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df["volume"] = np.nan  # l'endpoint OHLC de CoinGecko ne donne pas le volume
    return df.tail(limit)


def _demo(base, interval, limit, seed=None):
    rng = np.random.default_rng(seed if seed is not None else abs(hash(base)) % 2**32)
    freq = _PANDAS_FREQ.get(interval, "1h")
    idx = pd.date_range(end=pd.Timestamp.now().floor("min"), periods=limit, freq=freq)
    start = {"BTC": 60000, "ETH": 3000, "SOL": 150}.get(base, 100.0)
    rets = rng.normal(0.0003, 0.02, limit) + 0.004 * np.sin(np.arange(limit) / 25)
    close = start * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.01, limit)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.lognormal(10, 0.5, limit) * (1 + 5 * np.abs(rets))
    return pd.DataFrame({"time": idx, "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol})


def get_ohlcv(symbol: str = "BTC", interval: str = "1d", limit: int = 365,
              quote: str = "USDT", source: str = "auto",
              verbose: bool = True) -> pd.DataFrame:
    """Télécharge les bougies OHLCV.

    symbol   : "BTC", "ETH", "BTCUSDT", "SOL/USDT"...
    interval : "1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"
    source   : "auto" | "binance" | "kraken" | "coingecko" | "demo"
    Retourne un DataFrame indexé par date (colonnes open/high/low/close/volume).
    """
    base, q = _split_symbol(symbol, quote)
    sources = {"binance": _from_binance, "kraken": _from_kraken,
               "coingecko": _from_coingecko}
    order = list(sources) if source == "auto" else [source]
    errors = []
    df = None
    for name in order:
        if name == "demo":
            df, used = _demo(base, interval, limit), "demo"
            break
        try:
            df, used = sources[name](base, q, interval, limit), name
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
    if df is None:
        raise RuntimeError("Aucune source n'a répondu :\n  " + "\n  ".join(errors)
                           + "\nAstuce : get_ohlcv(..., source='demo') pour tester hors ligne.")
    df = df.copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.attrs.update(symbol=f"{base}/{q}", interval=interval, source=used)
    if verbose:
        print(f"✓ {len(df)} bougies {base}/{q} {interval} via {used} "
              f"({df.index[0]:%Y-%m-%d %H:%M} → {df.index[-1]:%Y-%m-%d %H:%M})")
    return df


# ---------------------------------------------------------------------------
# 2. Indicateurs techniques (pandas pur)
# ---------------------------------------------------------------------------

def sma(s: pd.Series, n: int = 20) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int = 20) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _rma(s: pd.Series, n: int) -> pd.Series:
    """Moyenne de Wilder (utilisée par RSI, ATR, ADX dans TradingView)."""
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = _rma(d.clip(lower=0), n)
    dn = _rma(-d.clip(upper=0), n)
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def macd(s: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    m = ema(s, fast) - ema(s, slow)
    sig = ema(m, signal)
    return pd.DataFrame({"macd": m, "signal": sig, "hist": m - sig})


def bollinger(s: pd.Series, n=20, k=2.0) -> pd.DataFrame:
    mid = sma(s, n)
    sd = s.rolling(n).std(ddof=0)
    return pd.DataFrame({"bb_mid": mid, "bb_up": mid + k * sd, "bb_low": mid - k * sd})


def stochastic(df: pd.DataFrame, k=14, d=3, smooth=3) -> pd.DataFrame:
    ll = df["low"].rolling(k).min()
    hh = df["high"].rolling(k).max()
    raw = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    kk = raw.rolling(smooth).mean()
    return pd.DataFrame({"stoch_k": kk, "stoch_d": kk.rolling(d).mean()})


def atr(df: pd.DataFrame, n=14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return _rma(tr, n)


def vwap(df: pd.DataFrame, n: int | None = None) -> pd.Series:
    """VWAP glissant sur n bougies (ou cumulé si n=None)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv, v = tp * df["volume"], df["volume"]
    if n:
        return pv.rolling(n).sum() / v.rolling(n).sum()
    return pv.cumsum() / v.cumsum()


def cci(df: pd.DataFrame, n=20) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - tp.rolling(n).mean()) / (0.015 * md)


def williams_r(df: pd.DataFrame, n=14) -> pd.Series:
    hh = df["high"].rolling(n).max()
    ll = df["low"].rolling(n).min()
    return -100 * (hh - df["close"]) / (hh - ll).replace(0, np.nan)


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def adx(df: pd.DataFrame, n=14) -> pd.DataFrame:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * _rma(plus_dm, n) / a
    mdi = 100 * _rma(minus_dm, n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pd.DataFrame({"adx": _rma(dx, n), "di_plus": pdi, "di_minus": mdi})


def ichimoku(df: pd.DataFrame, t=9, k=26, s=52) -> pd.DataFrame:
    mid = lambda n: (df["high"].rolling(n).max() + df["low"].rolling(n).min()) / 2  # noqa: E731
    tenkan, kijun = mid(t), mid(k)
    return pd.DataFrame({
        "tenkan": tenkan, "kijun": kijun,
        "senkou_a": ((tenkan + kijun) / 2).shift(k),
        "senkou_b": mid(s).shift(k),
        "chikou": df["close"].shift(-k),
    })


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute tous les indicateurs usuels au DataFrame (copie)."""
    out = df.copy()
    c = out["close"]
    for n in (10, 20, 30, 50, 100, 200):
        out[f"sma{n}"] = sma(c, n)
        out[f"ema{n}"] = ema(c, n)
    out["rsi"] = rsi(c)
    out = out.join(macd(c)).join(bollinger(c)).join(stochastic(out))
    out = out.join(adx(out)).join(ichimoku(out))
    out["atr"] = atr(out)
    out["cci"] = cci(out)
    out["willr"] = williams_r(out)
    out["mom"] = c - c.shift(10)
    if out["volume"].notna().any():
        out["vwap"] = vwap(out, 20)
        out["obv"] = obv(out)
    return out


# ---------------------------------------------------------------------------
# 3. Niveaux : supports / résistances / Fibonacci
# ---------------------------------------------------------------------------

def support_resistance(df: pd.DataFrame, window: int = 5, tolerance: float = 0.01,
                       max_levels: int = 6) -> list[float]:
    """Détecte les niveaux clés à partir des pivots hauts/bas regroupés."""
    h, l = df["high"].values, df["low"].values
    piv = []
    for i in range(window, len(df) - window):
        if h[i] == h[i - window:i + window + 1].max():
            piv.append(h[i])
        if l[i] == l[i - window:i + window + 1].min():
            piv.append(l[i])
    piv.sort()
    clusters: list[list[float]] = []
    for p in piv:
        if clusters and abs(p - np.mean(clusters[-1])) / p < tolerance:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    clusters.sort(key=len, reverse=True)  # les niveaux les plus touchés d'abord
    return sorted(float(np.mean(c)) for c in clusters[:max_levels])


def fibonacci(df: pd.DataFrame) -> dict[str, float]:
    """Retracements de Fibonacci entre le plus haut et le plus bas de la période."""
    hi, lo = df["high"].max(), df["low"].min()
    uptrend = df["high"].idxmax() > df["low"].idxmin()
    ratios = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]
    if uptrend:  # retracement depuis le haut
        return {f"{r:.3f}": hi - (hi - lo) * r for r in ratios}
    return {f"{r:.3f}": lo + (hi - lo) * r for r in ratios}


# ---------------------------------------------------------------------------
# 4. Graphique façon TradingView
# ---------------------------------------------------------------------------

THEME = {
    "bg": "#131722", "grid": "#2a2e39", "text": "#d1d4dc",
    "up": "#26a69a", "down": "#ef5350",
    "lines": ["#2962ff", "#ff9800", "#e91e63", "#00bcd4", "#ab47bc", "#ffeb3b"],
}


def fmt_price(p: float) -> str:
    """Format lisible d'un prix (pas de notation scientifique)."""
    if pd.isna(p):
        return "—"
    a = abs(p)
    if a >= 1000:
        return f"{p:,.0f}".replace(",", " ")
    if a >= 1:
        return f"{p:,.2f}"
    return f"{p:.6g}"


def _style(ax):
    ax.set_facecolor(THEME["bg"])
    ax.grid(color=THEME["grid"], linewidth=0.6)
    ax.tick_params(colors=THEME["text"], labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(THEME["grid"])
    ax.yaxis.tick_right()


def _candles(ax, d):
    x = np.arange(len(d))
    up = d["close"] >= d["open"]
    col = np.where(up, THEME["up"], THEME["down"])
    ax.vlines(x, d["low"], d["high"], color=col, linewidth=0.8)
    body_lo = np.minimum(d["open"], d["close"]).values
    body_h = np.abs(d["close"] - d["open"]).values
    body_h = np.where(body_h == 0, (d["high"] - d["low"]).values * 0.01 + 1e-12, body_h)
    for xi, lo, hh, c in zip(x, body_lo, body_h, col):
        ax.add_patch(Rectangle((xi - 0.35, lo), 0.7, hh, color=c, linewidth=0))


def chart(df: pd.DataFrame, title: str | None = None,
          overlays=("ema20", "ema50", "ema200"), panels=("rsi", "macd"),
          last: int | None = 150, levels: bool = False, fib: bool = False,
          figsize=(13, None)):
    """Trace un graphique en chandeliers avec indicateurs.

    overlays : sur le prix — "sma20", "ema50", "bb", "vwap", "ichimoku"...
    panels   : sous-graphiques — "volume", "rsi", "macd", "stoch", "adx",
               "cci", "willr", "obv", "atr"
    levels   : affiche supports/résistances détectés
    fib      : affiche les retracements de Fibonacci
    """
    data = add_indicators(df) if "rsi" not in df.columns else df
    d = data.tail(last) if last else data
    x = np.arange(len(d))
    panels = [p for p in panels if p != "volume"]
    has_vol = d["volume"].notna().any()
    heights = [4] + [1.3] * len(panels)
    h = figsize[1] or 5 + 1.8 * len(panels)
    fig, axes = plt.subplots(len(heights), 1, sharex=True, figsize=(figsize[0], h),
                             gridspec_kw={"height_ratios": heights, "hspace": 0.04})
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(THEME["bg"])
    for a in axes:
        _style(a)
    ax = axes[0]

    # Volume en fond du graphe principal
    if has_vol:
        axv = ax.twinx()
        vc = np.where(d["close"] >= d["open"], THEME["up"], THEME["down"])
        axv.bar(x, d["volume"], color=vc, alpha=0.25, width=0.8)
        axv.set_ylim(0, d["volume"].max() * 4)
        axv.axis("off")

    _candles(ax, d)
    ci = 0
    for o in overlays:
        if o == "bb":
            ax.plot(x, d["bb_up"], color="#787b86", lw=0.8)
            ax.plot(x, d["bb_low"], color="#787b86", lw=0.8)
            ax.plot(x, d["bb_mid"], color="#787b86", lw=0.8, ls="--", label="BB(20,2)")
            ax.fill_between(x, d["bb_low"], d["bb_up"], color="#2962ff", alpha=0.05)
        elif o == "ichimoku":
            ax.plot(x, d["tenkan"], color="#2962ff", lw=0.8, label="Tenkan")
            ax.plot(x, d["kijun"], color="#b71c1c", lw=0.8, label="Kijun")
            ax.fill_between(x, d["senkou_a"], d["senkou_b"],
                            where=d["senkou_a"] >= d["senkou_b"], color=THEME["up"], alpha=0.15)
            ax.fill_between(x, d["senkou_a"], d["senkou_b"],
                            where=d["senkou_a"] < d["senkou_b"], color=THEME["down"], alpha=0.15)
        elif o in d.columns:
            ax.plot(x, d[o], lw=1.1, color=THEME["lines"][ci % 6], label=o.upper())
            ci += 1

    lo_, hi_ = d["low"].min(), d["high"].max()
    pad = (hi_ - lo_) * 0.05
    ax.set_ylim(lo_ - pad, hi_ + pad)
    if levels:
        for lv in support_resistance(d):
            if lo_ - pad <= lv <= hi_ + pad:
                ax.axhline(lv, color="#ffeb3b", lw=0.7, ls=":", alpha=0.8)
                ax.text(len(d) * 0.99, lv, fmt_price(lv), color="#ffeb3b", fontsize=7,
                        va="bottom", ha="right")
    if fib:
        for k, v in fibonacci(d).items():
            ax.axhline(v, color="#ab47bc", lw=0.6, alpha=0.7)
            ax.text(len(d) * 0.99, v, f"Fib {k}  {fmt_price(v)}", color="#ab47bc",
                    fontsize=7, va="bottom", ha="right")

    # Étiquette du dernier prix
    lc = d["close"].iloc[-1]
    lcol = THEME["up"] if lc >= d["open"].iloc[-1] else THEME["down"]
    ax.axhline(lc, color=lcol, lw=0.6, ls="--")
    ax.annotate(fmt_price(lc), xy=(1, lc), xycoords=("axes fraction", "data"),
                color="white", fontsize=8, va="center",
                bbox=dict(boxstyle="square,pad=0.2", fc=lcol, ec=lcol))

    name = title or f"{df.attrs.get('symbol', '')} · {df.attrs.get('interval', '')}"
    chg = (lc / d["close"].iloc[0] - 1) * 100
    ax.set_title(f"{name}   {fmt_price(lc)}  ({chg:+.2f}% sur la période)",
                 color=THEME["text"], loc="left", fontsize=11)
    if ax.get_legend_handles_labels()[0]:
        leg = ax.legend(loc="upper left", fontsize=7, facecolor=THEME["bg"],
                        edgecolor=THEME["grid"], labelcolor=THEME["text"])
        leg.set_zorder(10)

    for a, p in zip(axes[1:], panels):
        _panel(a, x, d, p)

    # Axe des dates
    n_ticks = 8
    step = max(1, len(d) // n_ticks)
    fmt = "%d/%m %H:%M" if df.attrs.get("interval", "1d") in ("1m", "5m", "15m", "30m", "1h", "4h") else "%d/%m/%y"
    axes[-1].set_xticks(x[::step])
    axes[-1].set_xticklabels([t.strftime(fmt) for t in d.index[::step]], rotation=0)
    axes[-1].set_xlim(-1, len(d) + 1)
    plt.show()
    return fig


def _panel(a, x, d, p):
    lbl = dict(color=THEME["text"], fontsize=8, loc="left", pad=2)
    if p == "rsi":
        a.plot(x, d["rsi"], color="#7e57c2", lw=1)
        a.axhspan(30, 70, color="#7e57c2", alpha=0.07)
        for lv in (30, 50, 70):
            a.axhline(lv, color="#787b86", lw=0.5, ls="--")
        a.set_ylim(0, 100)
        a.set_title(f"RSI 14 : {d['rsi'].iloc[-1]:.1f}", **lbl)
    elif p == "macd":
        hc = np.where(d["hist"] >= 0, THEME["up"], THEME["down"])
        a.bar(x, d["hist"], color=hc, alpha=0.6, width=0.8)
        a.plot(x, d["macd"], color="#2962ff", lw=1)
        a.plot(x, d["signal"], color="#ff6d00", lw=1)
        a.set_title(f"MACD 12 26 9 : {d['macd'].iloc[-1]:.4g} / {d['signal'].iloc[-1]:.4g}", **lbl)
    elif p == "stoch":
        a.plot(x, d["stoch_k"], color="#2962ff", lw=1)
        a.plot(x, d["stoch_d"], color="#ff6d00", lw=1)
        for lv in (20, 80):
            a.axhline(lv, color="#787b86", lw=0.5, ls="--")
        a.set_ylim(0, 100)
        a.set_title(f"Stoch 14 3 3 : {d['stoch_k'].iloc[-1]:.1f}", **lbl)
    elif p == "adx":
        a.plot(x, d["adx"], color="#ffeb3b", lw=1)
        a.plot(x, d["di_plus"], color=THEME["up"], lw=0.8)
        a.plot(x, d["di_minus"], color=THEME["down"], lw=0.8)
        a.axhline(25, color="#787b86", lw=0.5, ls="--")
        a.set_title(f"ADX 14 : {d['adx'].iloc[-1]:.1f}", **lbl)
    elif p == "volume":
        vc = np.where(d["close"] >= d["open"], THEME["up"], THEME["down"])
        a.bar(x, d["volume"], color=vc, alpha=0.6, width=0.8)
        a.set_title("Volume", **lbl)
    elif p in d.columns:
        a.plot(x, d[p], color="#00bcd4", lw=1)
        if p == "cci":
            for lv in (-100, 100):
                a.axhline(lv, color="#787b86", lw=0.5, ls="--")
        if p == "willr":
            for lv in (-80, -20):
                a.axhline(lv, color="#787b86", lw=0.5, ls="--")
        a.set_title(f"{p.upper()} : {d[p].iloc[-1]:.4g}", **lbl)


# ---------------------------------------------------------------------------
# 5. Notation technique (inspirée du widget « Technical Analysis » de TradingView)
# ---------------------------------------------------------------------------

def _label(score: float) -> str:
    if score > 0.5:
        return "ACHAT FORT"
    if score > 0.1:
        return "ACHAT"
    if score < -0.5:
        return "VENTE FORTE"
    if score < -0.1:
        return "VENTE"
    return "NEUTRE"


def rating(df: pd.DataFrame) -> dict:
    """Calcule une note : chaque indicateur vote +1 (achat), -1 (vente) ou 0.

    Retourne {"score", "label", "ma_score", "osc_score", "details": DataFrame}.
    """
    d = add_indicators(df) if "rsi" not in df.columns else df
    cur, prev = d.iloc[-1], d.iloc[-2]
    price = cur["close"]
    rows = []

    # Moyennes mobiles : prix au-dessus = achat
    for n in (10, 20, 30, 50, 100, 200):
        for kind in ("ema", "sma"):
            v = cur[f"{kind}{n}"]
            if pd.notna(v):
                rows.append(("MA", f"{kind.upper()} {n}", v, 1 if price > v else -1))
    if pd.notna(cur["kijun"]):
        rows.append(("MA", "Ichimoku Kijun", cur["kijun"], 1 if price > cur["kijun"] else -1))
    if "vwap" in d and pd.notna(cur.get("vwap")):
        rows.append(("MA", "VWAP 20", cur["vwap"], 1 if price > cur["vwap"] else -1))

    # Oscillateurs
    r = cur["rsi"]
    rows.append(("OSC", "RSI 14", r,
                 1 if r < 30 and r > prev["rsi"] else -1 if r > 70 and r < prev["rsi"] else 0))
    k, dd = cur["stoch_k"], cur["stoch_d"]
    rows.append(("OSC", "Stoch %K", k,
                 1 if k < 20 and k > dd else -1 if k > 80 and k < dd else 0))
    c = cur["cci"]
    rows.append(("OSC", "CCI 20", c,
                 1 if c < -100 and c > prev["cci"] else -1 if c > 100 and c < prev["cci"] else 0))
    a = cur["adx"]
    rows.append(("OSC", "ADX 14", a,
                 0 if a < 20 else (1 if cur["di_plus"] > cur["di_minus"] else -1)))
    rows.append(("OSC", "Momentum 10", cur["mom"],
                 1 if cur["mom"] > prev["mom"] else -1))
    rows.append(("OSC", "MACD", cur["macd"], 1 if cur["macd"] > cur["signal"] else -1))
    w = cur["willr"]
    rows.append(("OSC", "Williams %R", w,
                 1 if w < -80 and w > prev["willr"] else -1 if w > -20 and w < prev["willr"] else 0))
    bb_pos = (price - cur["bb_low"]) / (cur["bb_up"] - cur["bb_low"])
    rows.append(("OSC", "Bollinger %B", bb_pos, 1 if bb_pos < 0 else -1 if bb_pos > 1 else 0))

    det = pd.DataFrame(rows, columns=["groupe", "indicateur", "valeur", "vote"])
    det["signal"] = det["vote"].map({1: "Achat", -1: "Vente", 0: "Neutre"})
    ma = det.loc[det.groupe == "MA", "vote"].mean()
    osc = det.loc[det.groupe == "OSC", "vote"].mean()
    score = (ma + osc) / 2
    return {"score": score, "label": _label(score), "ma_score": ma,
            "ma_label": _label(ma), "osc_score": osc, "osc_label": _label(osc),
            "details": det}


def _gauge(score: float, width: int = 30) -> str:
    pos = int(round((score + 1) / 2 * (width - 1)))
    return "VENTE [" + "".join("●" if i == pos else "─" for i in range(width)) + "] ACHAT"


def print_rating(df: pd.DataFrame, details: bool = True):
    """Affiche le résumé de la notation technique."""
    r = rating(df)
    d = add_indicators(df)
    cur = d.iloc[-1]
    sym = df.attrs.get("symbol", "")
    print(f"══ {sym} {df.attrs.get('interval', '')} · prix {fmt_price(cur['close'])} ══")
    print(f"Résumé            : {r['label']:<12} ({r['score']:+.2f})  {_gauge(r['score'])}")
    print(f"Moyennes mobiles  : {r['ma_label']:<12} ({r['ma_score']:+.2f})")
    print(f"Oscillateurs      : {r['osc_label']:<12} ({r['osc_score']:+.2f})")
    print(f"Volatilité (ATR)  : {cur['atr']:,.4g}  ({cur['atr'] / cur['close'] * 100:.2f}% du prix)")
    lv = support_resistance(d.tail(200))
    below = [x for x in lv if x < cur["close"]]
    above = [x for x in lv if x > cur["close"]]
    if below:
        print(f"Support proche    : {fmt_price(below[-1])}  ({(below[-1] / cur['close'] - 1) * 100:+.2f}%)")
    if above:
        print(f"Résistance proche : {fmt_price(above[0])}  ({(above[0] / cur['close'] - 1) * 100:+.2f}%)")
    if details:
        try:
            from IPython.display import display
            st = r["details"].style.format({"valeur": "{:,.4g}"})
            colorize = getattr(st, "map", None) or st.applymap  # pandas < 2.1
            display(colorize(lambda s: f"color: {THEME['up']}" if s == "Achat"
                             else f"color: {THEME['down']}" if s == "Vente" else "",
                             subset=["signal"]))
        except Exception:  # noqa: BLE001
            print(r["details"].to_string(index=False))
    return r


# ---------------------------------------------------------------------------
# 6. Multi-timeframe, screener, backtest
# ---------------------------------------------------------------------------

def multi_timeframe(symbol: str = "BTC", intervals=("15m", "1h", "4h", "1d", "1w"),
                    source: str = "auto") -> pd.DataFrame:
    """Notation technique d'un actif sur plusieurs unités de temps."""
    rows = []
    for itv in intervals:
        try:
            df = get_ohlcv(symbol, itv, limit=300, source=source, verbose=False)
            r = rating(df)
            rows.append({"unité": itv, "prix": df["close"].iloc[-1],
                         "RSI": add_indicators(df)["rsi"].iloc[-1],
                         "MM": r["ma_label"], "Osc.": r["osc_label"],
                         "Résumé": r["label"], "score": round(r["score"], 2)})
        except Exception as e:  # noqa: BLE001
            rows.append({"unité": itv, "Résumé": f"erreur : {e}"})
    return pd.DataFrame(rows).set_index("unité")


def screener(symbols=("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT"),
             interval: str = "1d", source: str = "auto") -> pd.DataFrame:
    """Tableau de bord type « Crypto Screener » trié par score."""
    rows = []
    for s in symbols:
        try:
            df = get_ohlcv(s, interval, limit=300, source=source, verbose=False)
            d = add_indicators(df)
            r = rating(d)
            c = d["close"]
            rows.append({
                "actif": s, "prix": c.iloc[-1],
                "var 1": (c.iloc[-1] / c.iloc[-2] - 1) * 100,
                "var 7": (c.iloc[-1] / c.iloc[-8] - 1) * 100 if len(c) > 8 else np.nan,
                "var 30": (c.iloc[-1] / c.iloc[-31] - 1) * 100 if len(c) > 31 else np.nan,
                "RSI": d["rsi"].iloc[-1], "ADX": d["adx"].iloc[-1],
                "ATR %": d["atr"].iloc[-1] / c.iloc[-1] * 100,
                "> EMA200": bool(c.iloc[-1] > d["ema200"].iloc[-1]) if pd.notna(d["ema200"].iloc[-1]) else None,
                "score": r["score"], "signal": r["label"],
            })
        except Exception as e:  # noqa: BLE001
            print(f"⚠ {s} : {e}")
        time.sleep(0.15)  # politesse envers les API publiques
    out = pd.DataFrame(rows).set_index("actif").sort_values("score", ascending=False)
    print(f"(variations en % sur 1 / 7 / 30 bougies de {interval})")
    return out


def backtest_ma_cross(df: pd.DataFrame, fast: int = 20, slow: int = 50,
                      kind: str = "ema", fee: float = 0.001, plot: bool = True) -> dict:
    """Backtest simple : long quand MM rapide > MM lente, sinon cash."""
    f = (ema if kind == "ema" else sma)(df["close"], fast)
    s = (ema if kind == "ema" else sma)(df["close"], slow)
    pos = (f > s).astype(int).shift().fillna(0)  # on agit à la bougie suivante
    ret = df["close"].pct_change().fillna(0)
    trades = pos.diff().abs().fillna(0)
    strat = pos * ret - trades * fee
    eq = (1 + strat).cumprod()
    bh = (1 + ret).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    res = {"stratégie %": (eq.iloc[-1] - 1) * 100, "buy & hold %": (bh.iloc[-1] - 1) * 100,
           "drawdown max %": dd * 100, "nb trades": int(trades.sum()),
           "temps investi %": pos.mean() * 100}
    if plot:
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor(THEME["bg"])
        _style(ax)
        ax.plot(eq.index, eq, color="#2962ff", label=f"Croisement {kind.upper()} {fast}/{slow}")
        ax.plot(bh.index, bh, color="#787b86", label="Buy & hold")
        ax.set_title("Backtest (capital initial = 1)", color=THEME["text"], loc="left")
        ax.legend(facecolor=THEME["bg"], labelcolor=THEME["text"], edgecolor=THEME["grid"])
        plt.show()
    return {k: round(float(v), 2) if isinstance(v, float) else v for k, v in res.items()}


# ---------------------------------------------------------------------------
# 7. Tableau de bord interactif (ipywidgets, si disponible)
# ---------------------------------------------------------------------------

def dashboard(symbol: str = "BTC", interval: str = "4h", source: str = "auto"):
    """Interface interactive avec menus. Nécessite ipywidgets."""
    try:
        import ipywidgets as w
        from IPython.display import display, clear_output
    except ImportError:
        print("ipywidgets n'est pas disponible : utilisez chart() et print_rating() directement.")
        return

    sym = w.Text(value=symbol, description="Actif", layout=w.Layout(width="160px"))
    itv = w.Dropdown(options=INTERVALS, value=interval, description="UT",
                     layout=w.Layout(width="140px"))
    nb = w.IntSlider(value=150, min=30, max=500, step=10, description="Bougies")
    ovl = w.SelectMultiple(options=["ema20", "ema50", "ema200", "sma20", "sma50", "sma200",
                                    "bb", "vwap", "ichimoku"],
                           value=["ema20", "ema50", "ema200"], description="Sur prix",
                           rows=5)
    pnl = w.SelectMultiple(options=["rsi", "macd", "stoch", "adx", "cci", "willr", "obv", "atr"],
                           value=["rsi", "macd"], description="Panneaux", rows=5)
    lv = w.Checkbox(value=False, description="Supports/Résistances")
    fb = w.Checkbox(value=False, description="Fibonacci")
    btn = w.Button(description="Analyser", button_style="primary")
    out = w.Output()

    def run(_=None):
        with out:
            clear_output(wait=True)
            try:
                df = get_ohlcv(sym.value, itv.value, limit=max(nb.value + 200, 300), source=source)
                chart(df, overlays=ovl.value, panels=pnl.value, last=nb.value,
                      levels=lv.value, fib=fb.value)
                print_rating(df, details=False)
            except Exception as e:  # noqa: BLE001
                print("Erreur :", e)

    btn.on_click(run)
    display(w.VBox([w.HBox([sym, itv, nb, btn]), w.HBox([ovl, pnl, w.VBox([lv, fb])]), out]))
    run()
