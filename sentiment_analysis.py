# %%
# ─────────────────────────────────────────────────────────────────────────────
# Financial News Sentiment and Stock Price Movements
# AP Statistics YHP — Robert College 2025-26
#
# Uses VS Code's # %% cell markers — open this file in VS Code and run each
# cell interactively (like a Jupyter notebook).
#
# What this does:
#   • Fetches financial news headlines from Alpha Vantage (free, cached).
#   • Scores each headline with TWO methods:
#       1. Loughran-McDonald finance lexicon (classic NLP baseline)
#       2. Claude LLM (claude-haiku) — reads full context, handles nuance
#   • Head-to-head comparison: LM lexicon vs LLM on the same sentences.
#   • LLM scores are cached to llm_scores_cache_TICKER.csv — you only pay once.
#   • Runs 5 statistical tests on LLM-derived daily sentiment vs next-day returns:
#       Pearson r, Spearman ρ, Welch t-test, Event Study, Sharpe ratio, Bootstrap CI
#
# pip install yfinance plotly pandas numpy scipy requests anthropic python-dotenv
# ─────────────────────────────────────────────────────────────────────────────

import os
import re
import random
import time
import warnings
from itertools import combinations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

warnings.filterwarnings("ignore")

# ── Load API credentials from .env in the same directory ─────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))
_ENV_PATH = os.path.join(_HERE, ".env")

_env = {}
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                _env[_k.strip()] = _v.strip()

AV_KEY        = _env.get("ALPHA_VANTAGE_KEY", "")
ANTHROPIC_KEY = _env.get("ANTHROPIC_API_KEY", "")

if not AV_KEY or AV_KEY == "paste_your_key_here":
    raise SystemExit(f"Alpha Vantage key missing. Add ALPHA_VANTAGE_KEY to: {_ENV_PATH}")
else:
    print(f"✓  Alpha Vantage key loaded  ({AV_KEY[:6]}…)")

if not ANTHROPIC_KEY or ANTHROPIC_KEY == "paste_your_key_here":
    raise SystemExit(f"Anthropic API key missing. Add ANTHROPIC_API_KEY to: {_ENV_PATH}")
else:
    print(f"✓  Anthropic key loaded       ({ANTHROPIC_KEY[:6]}…)")

# ── Pick the stock to analyse ─────────────────────────────────────────────────
MARKET        = "SPY"
LOOKBACK_DAYS = 365
LLM_MODEL     = "claude-haiku-4-5-20251001"   # cheapest Claude model — ~$0.003 per 400 headlines

_valid = {"TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "META", "GOOG", "GME", "AMD", "NFLX"}
while True:
    _raw = input(f"Enter ticker to analyse {sorted(_valid)}: ").strip().upper()
    if _raw in _valid:
        TICKER = _raw
        break
    print(f"  '{_raw}' not recognised — try again.")

print(f"✓  Ticker locked: {TICKER}  — run all cells below to analyse.")


# %% [markdown]
# ---
# ## 1 · NLP Fundamentals
# Corpora, Documents, Tokens, Vectorisation, Cosine Similarity
# ---

# %%
# ── 1.1  Synthetic tweet corpus ──────────────────────────────────────────────

TICKERS = ["$AAPL", "$TSLA", "$GOOG", "$AMZN", "$MSFT",
           "$NVDA", "$META", "$BTC",  "$ETH",  "$NFLX"]

TWEET_TEMPLATES = [
    "Big news for {t} today! 🚀",
    "Thinking of buying more {t}. What's your take?",
    "{t} just broke resistance — bullish!",
    "Sell-off incoming for {t}? Or just a dip?",
    "Is {t} undervalued right now?",
    "Earnings coming up for {t}, any predictions?",
    "Watching {t} closely after that announcement.",
    "{t}: To the moon or nah?",
    "Bearish on {t} this week. Prove me wrong.",
    "Another wild day for {t}.",
    "Huge volume spike in {t}!",
    "{t} is trending — FOMO kicking in…",
    "Should I hodl my {t} position?",
    "What a run for {t}!",
    "Anyone else watching {t} options activity?",
    "Loaded up on {t}, let's go!",
    "{t} with a strong open today.",
    "Is now the time to short {t}?",
    "News moving {t} right now! 🚨",
    "Long term bullish on {t}.",
]

def make_corpus(n: int = 10) -> list[str]:
    return [
        t.format(t=random.choice(TICKERS))
        for t in random.choices(TWEET_TEMPLATES, k=n)
    ]

corpus = make_corpus(10)
df_corpus = pd.DataFrame({"Corpus (Tweets)": corpus})
print(df_corpus.to_string(index=True))


# %%
# ── 1.2  Tokenisation ────────────────────────────────────────────────────────

def tokenise(text: str) -> list[str]:
    """Lowercase + split on non-word boundaries (keeps $TICKER as one token)."""
    return re.findall(r"\$?\w+", text.lower())

print("Original :", corpus[0])
print("Tokenised:", tokenise(corpus[0]))


# %%
# ── 1.3  Document-Term Matrix ────────────────────────────────────────────────

three_docs = [
    "Dogecoin is the people's crypto",
    "NVDA stock and DOGE crypto are good buy",
    "AAPL stock is good",
]

vocab = ["buy", "stock", "crypto"]

def dtm_row(doc: str, vocab: list[str]) -> list[int]:
    tokens = tokenise(doc)
    return [tokens.count(w) for w in vocab]

dtm = np.array([dtm_row(d, vocab) for d in three_docs])
df_dtm = pd.DataFrame(dtm, index=[f"doc {i+1}" for i in range(3)], columns=vocab)
print("\nDocument-Term Matrix (selected vocabulary):")
print(df_dtm)


# %%
# ── 1.4  3-D visualisation of documents ──────────────────────────────────────

raw_vecs = dtm.astype(float)
labels   = [f"doc {i+1}: {tuple(row)}" for i, row in enumerate(dtm)]
colors   = ["#636EFA", "#EF553B", "#00CC96"]
cone_len = 0.15

fig = go.Figure()

for v, label, color in zip(raw_vecs, labels, colors):
    direction = v / np.linalg.norm(v)
    tip       = v
    base      = tip - direction * cone_len

    fig.add_trace(go.Scatter3d(
        x=[0, base[0]], y=[0, base[1]], z=[0, base[2]],
        mode="lines", line=dict(color=color, width=8), showlegend=False,
    ))
    fig.add_trace(go.Cone(
        x=[base[0]], y=[base[1]], z=[base[2]],
        u=[direction[0]], v=[direction[1]], w=[direction[2]],
        sizemode="absolute", sizeref=cone_len, anchor="tail",
        colorscale=[[0, color], [1, color]], showscale=False,
    ))
    fig.add_trace(go.Scatter3d(
        x=[tip[0]], y=[tip[1]], z=[tip[2]],
        mode="markers+text", marker=dict(size=8, color=color),
        text=[label], textposition="middle right", showlegend=False,
    ))

fig.update_layout(
    title="Documents in 3-D Word Space (buy / stock / crypto)",
    width=900, height=650,
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="white", size=16),
    scene=dict(
        bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Crypto", showbackground=True,
                   backgroundcolor="rgb(30,30,35)", gridcolor="darkgray",
                   zerolinecolor="darkgray", showticklabels=False),
        yaxis=dict(title="Stock",  showbackground=True,
                   backgroundcolor="rgb(30,30,35)", gridcolor="darkgray",
                   zerolinecolor="darkgray", showticklabels=False),
        zaxis=dict(title="Buy",    showbackground=True,
                   backgroundcolor="rgb(30,30,35)", gridcolor="darkgray",
                   zerolinecolor="darkgray", showticklabels=False),
        xaxis_range=[-0.2, 1.3],
        yaxis_range=[-0.2, 1.3],
        zaxis_range=[-0.2, 1.3],
        camera=dict(eye=dict(x=2, y=1, z=1.2)),
    ),
    margin=dict(l=10, r=10, b=10, t=60),
)
fig.show()


# %%
# ── 1.5  Cosine Similarity ───────────────────────────────────────────────────

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

print("Pairwise Cosine Similarities:")
for i, j in combinations(range(len(raw_vecs)), 2):
    cs = cosine_similarity(raw_vecs[i], raw_vecs[j])
    print(f"  cos(doc {i+1}, doc {j+1}) = {cs:.4f}")


# %% [markdown]
# ---
# ## 2 · Financial Sentiment Scoring
# Loughran-McDonald lexicon + n-gram negation  (baseline)
# ---

# %%
# ── 2.1  Loughran-McDonald style finance lexicon ─────────────────────────────
#
# Representative subset of the LM Master Dictionary.
# Full version: https://sraf.nd.edu/loughranmcdonald-master-dictionary/

LM_POSITIVE = {
    "beat", "exceed", "exceeded", "exceeds", "strong", "strength", "record",
    "growth", "grow", "grew", "profit", "profitable", "profitability",
    "dividend", "dividends", "raised", "increase", "increased", "increases",
    "upgrade", "upgraded", "outperform", "outperformed", "bullish",
    "recovery", "recover", "recovered", "surge", "surged", "momentum",
    "positive", "optimistic", "confident", "confidence", "opportunity",
    "opportunities", "robust", "expand", "expanded", "expansion",
    "excellent", "good", "buy", "long", "upside", "accelerating",
}

LM_NEGATIVE = {
    "loss", "losses", "decline", "declined", "declines", "weak", "weakness",
    "miss", "missed", "misses", "shortfall", "shortfalls", "downgrade",
    "downgraded", "underperform", "underperformed", "bearish", "risk",
    "risks", "risky", "concern", "concerns", "uncertain",
    "uncertainty", "debt", "leverage", "default", "defaults", "volatile",
    "volatility", "disappointing", "disappointed", "disappoint",
    "negative", "sell", "short", "downside", "warning", "lawsuit",
    "investigation", "fraud", "restructure", "restructuring",
}

NEGATION_CUES = {"not", "never", "no", "n't", "neither", "nor", "without"}


# %%
# ── 2.2  Sentence-level scorer with n-gram negation ──────────────────────────

def score_text(text: str, negate_window: int = 3) -> dict:
    tokens = tokenise(text)
    raw = []
    for tok in tokens:
        if tok in LM_POSITIVE:
            raw.append(1)
        elif tok in LM_NEGATIVE:
            raw.append(-1)
        else:
            raw.append(0)

    final = raw.copy()
    for i, tok in enumerate(tokens):
        if tok in NEGATION_CUES:
            for j in range(i + 1, min(i + 1 + negate_window, len(tokens))):
                final[j] = -final[j]

    total = sum(final)
    normalised = total / len(tokens) if tokens else 0.0

    return {
        "tokens":       tokens,
        "raw_scores":   raw,
        "final_scores": final,
        "total":        total,
        "normalised":   normalised,
    }


DEMO_SENTENCES = [
    "AAPL is a good buy",
    "AAPL is not a good buy",
    "Earnings beat expectations; guidance was raised for the next quarter.",
    "Stock downgraded by several brokers despite revenue growth.",
    "Balance sheet weak, high debt makes this very risky.",
]

print("LM Lexicon scores:")
for sent in DEMO_SENTENCES:
    s = score_text(sent)
    print(f"  Score: {s['normalised']:+.3f}  |  {sent}")


# %%
# ── 2.3  Token-level bar chart (LM lexicon baseline) ─────────────────────────

def sentiment_bar(sentences: list[str], title: str) -> None:
    n = len(sentences)
    fig = make_subplots(
        rows=1, cols=n,
        subplot_titles=[f"<b>{s[:50]}</b>" for s in sentences],
        shared_yaxes=True,
        horizontal_spacing=0.10,
    )
    for i, sent in enumerate(sentences):
        s = score_text(sent)
        bar_colors = [
            "#6cc0ff" if sc > 0 else "#fd8585" if sc < 0 else "#888888"
            for sc in s["final_scores"]
        ]
        fig.add_trace(
            go.Bar(
                x=s["tokens"], y=s["final_scores"],
                marker_color=bar_colors, marker_line_color="#45474d",
                marker_line_width=1.5,
                text=[str(sc) if sc != 0 else "" for sc in s["final_scores"]],
                textposition="auto", showlegend=False,
            ),
            row=1, col=i + 1,
        )
        pos = sum(sc for sc in s["final_scores"] if sc > 0)
        neg = sum(sc for sc in s["final_scores"] if sc < 0)
        fig.layout.annotations[i]["text"] += (
            f"<br><span style='color:#a9f784;font-size:13px'>"
            f"Pos={pos}  Neg={neg}  Sum={s['total']}</span>"
        )

    fig.update_xaxes(tickangle=45, gridcolor="#45474d", color="#dbedf7")
    fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d", color="#dbedf7")
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", x=0.5, font=dict(size=18, color="#ffdf6b")),
        width=max(600, 450 * n), height=380,
        plot_bgcolor="#282c34", paper_bgcolor="#282c34",
        font=dict(color="#dbedf7", size=14),
        margin=dict(l=50, r=20, t=130, b=40),
    )
    fig.show()


sentiment_bar(
    ["AAPL is a good buy", "AAPL is not a good buy"],
    "LM Lexicon: Negation Changes the Sentiment Score",
)

sentiment_bar(
    ["Earnings beat expectations; guidance was raised.",
     "Stock downgraded by brokers. Balance sheet weak."],
    "LM Lexicon Applied to Finance Headlines",
)


# %% [markdown]
# ---
# ## 2.4 · LLM vs LM Lexicon — Head-to-Head Comparison
#
# The LM lexicon counts words from a fixed dictionary.
# Claude reads the full sentence and reasons about meaning, context, and nuance.
# ---

# %%
# ── 2.4  LLM sentiment scorer ────────────────────────────────────────────────

import anthropic
import json

_anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)

_SCORE_SYSTEM = (
    "You are a financial sentiment analyst. "
    "Score the sentiment of the given financial news text for its likely effect on the stock price. "
    "You MUST reply with ONLY a JSON object — no markdown, no code fences, no explanation. "
    "Example reply: {\"score\": 0.75, \"reason\": \"Strong earnings beat with raised guidance\"} "
    "The score field must be a float between -1.0 (very bearish) and 1.0 (very bullish). "
    "The reason field must be a string of 10 words or fewer."
)

def score_with_llm(text: str, retries: int = 3) -> tuple[float, str]:
    for attempt in range(retries):
        try:
            msg = _anthropic_client.messages.create(
                model=LLM_MODEL,
                max_tokens=80,
                system=_SCORE_SYSTEM,
                messages=[
                    {"role": "user", "content": f"Score this text: {text}"},
                    {"role": "assistant", "content": "{"},
                ],
            )
            raw = ("{" + msg.content[0].text).strip()
            try:
                parsed = json.loads(raw)
                score  = float(parsed["score"])
                reason = str(parsed.get("reason", ""))
                return max(-1.0, min(1.0, score)), reason
            except Exception:
                nums = re.findall(r"-?\d+\.?\d*", raw)
                if nums:
                    score = max(-1.0, min(1.0, float(nums[0])))
                    return score, "extracted"
                raise ValueError(f"No number found in: {raw!r}")
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5)
            else:
                print(f"  [LLM] failed on: {text[:60]}…  ({e})")
                return 0.0, "parse error"
    return 0.0, "parse error"


print("Scoring demo sentences with LLM (5 API calls)…")
llm_demo_results = []
for sent in DEMO_SENTENCES:
    lm_score  = score_text(sent)["normalised"]
    llm_score, llm_reason = score_with_llm(sent)
    llm_demo_results.append({
        "sentence": sent,
        "lm_score":  lm_score,
        "llm_score": llm_score,
        "llm_reason": llm_reason,
    })
    print(f"  LM={lm_score:+.3f}  LLM={llm_score:+.3f}  [{llm_reason}]  |  {sent[:60]}")

df_demo = pd.DataFrame(llm_demo_results)

short_labels = [s[:40] + "…" if len(s) > 40 else s for s in df_demo["sentence"]]

fig = go.Figure()
fig.add_trace(go.Bar(
    name="LM Lexicon",
    x=short_labels,
    y=df_demo["lm_score"],
    marker_color="#6cc0ff",
    opacity=0.85,
))
fig.add_trace(go.Bar(
    name="Claude LLM",
    x=short_labels,
    y=df_demo["llm_score"],
    marker_color="#a9f784",
    opacity=0.85,
))

fig.update_layout(
    barmode="group",
    title=dict(
        text="<b>LM Lexicon vs Claude LLM — Same 5 Sentences</b>",
        x=0.5, font=dict(size=18, color="#ffdf6b"),
    ),
    yaxis=dict(title="Sentiment Score", range=[-1.2, 1.2],
               gridcolor="#45474d", zerolinecolor="#dbedf7"),
    xaxis=dict(tickangle=-20, gridcolor="#45474d"),
    width=1000, height=430,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=13),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=60, r=20, t=80, b=120),
)
fig.show()

print("\nKey differences:")
print("  • LM lexicon scores 0 when no dictionary words are matched.")
print("  • Claude scores by meaning — neutral-sounding text still gets a signal.")
print("  • Negation ('not a good buy') is handled correctly by both,")
print("    but LLM also handles irony, hedging, and financial jargon.")


# %% [markdown]
# ---
# ## 3 · Real Data: Stock Prices + LLM News Sentiment
# ---

# %%
# ── 3.1  Fetch historical stock prices ───────────────────────────────────────

import yfinance as yf

raw_prices = yf.download([TICKER, MARKET], period=f"{LOOKBACK_DAYS}d",
                         auto_adjust=True, progress=False)["Close"]

prices = raw_prices.copy()
prices.columns = [TICKER, MARKET]
prices.dropna(inplace=True)

returns = np.log(prices / prices.shift(1)).dropna()
returns.columns = [TICKER, MARKET]

print(f"Fetched {len(prices)} trading days for {TICKER}  ({prices.index[0].date()} → {prices.index[-1].date()})")
print(returns.describe().round(4))


# %%
# ── 3.2  Fetch headlines from Alpha Vantage (free, cached) ───────────────────

AV_CACHE_FILE  = os.path.join(_HERE, f"news_cache_{TICKER}.csv")
LLM_CACHE_FILE = os.path.join(_HERE, f"llm_scores_cache_{TICKER}.csv")
MIN_RELEVANCE  = 0.5


def fetch_news_av(ticker: str) -> pd.DataFrame:
    import requests

    url    = "https://www.alphavantage.co/query"
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers":  ticker,
        "apikey":   AV_KEY,
        "limit":    1000,
        "sort":     "LATEST",
    }

    print(f"Fetching headlines for {ticker} from Alpha Vantage…")
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if "feed" not in data:
        raise RuntimeError(f"Unexpected Alpha Vantage response: {data}")

    rows = []
    for article in data["feed"]:
        date = pd.to_datetime(article["time_published"], format="%Y%m%dT%H%M%S")
        for ts in article.get("ticker_sentiment", []):
            if ts["ticker"].upper() == ticker.upper():
                relevance = float(ts["relevance_score"])
                if relevance >= MIN_RELEVANCE:
                    rows.append({
                        "date":      date,
                        "headline":  article["title"],
                        "relevance": relevance,
                        "av_sentiment": float(ts["ticker_sentiment_score"]),
                    })
                break

    return pd.DataFrame(rows)


def load_headlines(ticker: str) -> pd.DataFrame:
    if os.path.exists(AV_CACHE_FILE) and os.path.getsize(AV_CACHE_FILE) > 0:
        df = pd.read_csv(AV_CACHE_FILE, parse_dates=["date"])
        df["date"] = pd.to_datetime(df["date"])
        if "sentiment" in df.columns and "av_sentiment" not in df.columns:
            df = df.rename(columns={"sentiment": "av_sentiment"})
        if "av_sentiment" not in df.columns:
            df["av_sentiment"] = 0.0
        print(f"✓  Loaded {len(df)} headlines from cache")
        return df
    elif os.path.exists(AV_CACHE_FILE):
        os.remove(AV_CACHE_FILE)

    df = fetch_news_av(ticker)
    if df.empty:
        raise RuntimeError("Alpha Vantage returned 0 relevant articles.")
    df.to_csv(AV_CACHE_FILE, index=False)
    print(f"✓  Saved {len(df)} headlines to cache.")
    return df


df_headlines = load_headlines(TICKER)
df_headlines["date"] = pd.to_datetime(df_headlines["date"])

print(f"\nTotal headlines : {len(df_headlines)}")
print(f"Date range      : {df_headlines['date'].min().date()} → {df_headlines['date'].max().date()}")
print(f"Unique days     : {df_headlines['date'].dt.date.nunique()}")
print(f"\nSample headlines:")
print(df_headlines[["date", "av_sentiment", "headline"]].head(5).to_string(index=False))


# %%
# ── 3.3  Score headlines with Claude (disk-cached) ───────────────────────────

def score_headlines_llm(df: pd.DataFrame) -> pd.DataFrame:
    if os.path.exists(LLM_CACHE_FILE) and os.path.getsize(LLM_CACHE_FILE) > 0:
        cached = pd.read_csv(LLM_CACHE_FILE)
        cached_headlines = set(cached["headline"].tolist())
        print(f"  Cache hit: {len(cached)} already scored.")
    else:
        cached = pd.DataFrame(columns=["headline", "llm_score", "llm_reason"])
        cached_headlines = set()

    to_score = df[~df["headline"].isin(cached_headlines)].copy()
    print(f"  Scoring {len(to_score)} new headlines with {LLM_MODEL}…")

    new_rows = []
    for i, (_, row) in enumerate(to_score.iterrows()):
        score, reason = score_with_llm(row["headline"])
        new_rows.append({
            "headline":   row["headline"],
            "llm_score":  score,
            "llm_reason": reason,
        })
        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(to_score)} scored…")
        time.sleep(0.05)

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        cached = pd.concat([cached, new_df], ignore_index=True)
        cached.to_csv(LLM_CACHE_FILE, index=False)
        print(f"  ✓  Saved {len(cached)} total scores to cache")

    result = df.merge(
        cached[["headline", "llm_score", "llm_reason"]],
        on="headline",
        how="left",
    )
    result["llm_score"] = result["llm_score"].fillna(0.0)
    return result


df_news = score_headlines_llm(df_headlines)

print(f"\nLLM score summary:")
print(df_news["llm_score"].describe().round(4))
print(f"\nSample scored headlines:")
print(df_news[["date", "llm_score", "av_sentiment", "headline"]].head(8).to_string(index=False))


# %%
# ── 3.4  Daily sentiment aggregation ─────────────────────────────────────────

trading_days = returns.index

def snap_to_trading_day(dt: pd.Timestamp) -> pd.Timestamp:
    prior = trading_days[trading_days <= dt]
    return prior[-1] if len(prior) > 0 else pd.NaT

df_news["trading_date"] = df_news["date"].map(snap_to_trading_day)
df_news = df_news.dropna(subset=["trading_date"])

df_news["weighted_llm"]  = df_news["llm_score"]  * df_news["relevance"]
df_news["weighted_av"]   = df_news["av_sentiment"] * df_news["relevance"]

daily_agg = df_news.groupby("trading_date").agg(
    llm_wt_sum=("weighted_llm", "sum"),
    av_wt_sum=("weighted_av", "sum"),
    rel_sum=("relevance", "sum"),
    sent_std=("llm_score", "std"),
    article_count=("llm_score", "count"),
)
daily_agg["llm_sentiment"] = daily_agg["llm_wt_sum"] / daily_agg["rel_sum"]
daily_agg["av_sentiment"]  = daily_agg["av_wt_sum"]  / daily_agg["rel_sum"]
daily_agg["sent_dispersion"] = daily_agg["sent_std"].fillna(0)

sentiment_smooth = daily_agg["llm_sentiment"].ewm(halflife=1.5).mean()
sentiment_smooth.name = "sentiment"

av_sentiment_smooth = daily_agg["av_sentiment"].ewm(halflife=1.5).mean()

aligned = pd.concat(
    [returns[TICKER], returns[MARKET], sentiment_smooth,
     daily_agg["sent_dispersion"].rename("dispersion")],
    axis=1,
).dropna()
aligned.columns = ["return", "market_return", "sentiment", "dispersion"]

print(f"Aligned rows (trading days with both price + LLM sentiment): {len(aligned)}")
print(aligned.describe().round(4))


# %%
# ── 3.5  Time-series overview chart ──────────────────────────────────────────

fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"<b>{TICKER} Daily Log Return</b>",
        "<b>Daily Sentiment — Claude LLM</b>",
        "<b>Daily Sentiment — Alpha Vantage (for comparison)</b>",
    ],
)

fig.add_trace(
    go.Bar(x=aligned.index, y=aligned["return"],
           marker_color=np.where(aligned["return"] >= 0, "#6cc0ff", "#fd8585"),
           showlegend=False),
    row=1, col=1,
)

llm_days = sentiment_smooth.index.intersection(aligned.index)
fig.add_trace(
    go.Bar(x=llm_days, y=sentiment_smooth.loc[llm_days],
           marker_color=np.where(sentiment_smooth.loc[llm_days] >= 0, "#a9f784", "#fd8585"),
           showlegend=False),
    row=2, col=1,
)

av_days = av_sentiment_smooth.index.intersection(aligned.index)
fig.add_trace(
    go.Bar(x=av_days, y=av_sentiment_smooth.loc[av_days],
           marker_color=np.where(av_sentiment_smooth.loc[av_days] >= 0, "#ffdf6b", "#fd8585"),
           showlegend=False),
    row=3, col=1,
)

fig.update_layout(
    width=1100, height=720,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=14),
    margin=dict(l=60, r=20, t=60, b=40),
    title=dict(
        text=f"<b>{TICKER} — Return vs. LLM Sentiment (with AV benchmark)</b>",
        x=0.5, font=dict(size=20, color="#ffdf6b"),
    ),
)
fig.update_xaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.show()


# %% [markdown]
# ---
# ## 4 · Statistical Analysis
# ---

# %%
# ── 4.0  Train / Test Split ──────────────────────────────────────────────────

split_idx = int(len(aligned) * 0.60)
train_df = aligned.iloc[:split_idx].copy()
test_df  = aligned.iloc[split_idx:].copy()

print(f"Train: {len(train_df)} days  ({train_df.index[0].date()} → {train_df.index[-1].date()})")
print(f"Test:  {len(test_df)} days  ({test_df.index[0].date()} → {test_df.index[-1].date()})")


# %%
# ── 4.1  Pearson & Spearman Correlation ──────────────────────────────────────

aligned["sentiment_lag1"] = aligned["sentiment"].shift(1)
lag_df = aligned.dropna()

lag_train = lag_df.iloc[:split_idx - 1]
lag_test  = lag_df.iloc[split_idx - 1:]

r, p_value       = stats.pearsonr(lag_train["sentiment_lag1"], lag_train["return"])
rho, p_spearman  = stats.spearmanr(lag_train["sentiment_lag1"], lag_train["return"])

print("─" * 55)
print(f"  TRAIN SET (n={len(lag_train)})  [LLM sentiment]")
print(f"  Pearson  r = {r:+.4f}   p = {p_value:.4f}   {'✓' if p_value < 0.05 else '✗'}")
print(f"  Spearman ρ = {rho:+.4f}   p = {p_spearman:.4f}   {'✓' if p_spearman < 0.05 else '✗'}")
print("─" * 55)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=lag_train["sentiment_lag1"], y=lag_train["return"],
    mode="markers",
    marker=dict(color="#6cc0ff", size=6, opacity=0.6),
    name="Train",
))
fig.add_trace(go.Scatter(
    x=lag_test["sentiment_lag1"], y=lag_test["return"],
    mode="markers",
    marker=dict(color="#fd8585", size=6, opacity=0.6),
    name="Test",
))

m, b = np.polyfit(lag_train["sentiment_lag1"], lag_train["return"], 1)
x_line = np.linspace(lag_df["sentiment_lag1"].min(), lag_df["sentiment_lag1"].max(), 100)
fig.add_trace(go.Scatter(
    x=x_line, y=m * x_line + b,
    mode="lines", line=dict(color="#ffdf6b", width=3),
    name=f"OLS (train): y = {m:.4f}x + {b:.4f}",
))

fig.update_layout(
    title=dict(
        text=(f"<b>LLM Sentiment → Return Correlation</b><br>"
              f"<span style='font-size:13px;color:#dbedf7'>"
              f"Pearson r={r:+.4f} (p={p_value:.4f})  |  Spearman ρ={rho:+.4f} (p={p_spearman:.4f})</span>"),
        x=0.5, font=dict(size=16, color="#ffdf6b"),
    ),
    xaxis_title="LLM Sentiment Score (day t−1)", yaxis_title="Log Return (day t)",
    width=900, height=500,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=14),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
fig.update_xaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.show()


# %%
# ── 4.2  Welch t-test ────────────────────────────────────────────────────────

low_thresh  = lag_train["sentiment_lag1"].quantile(0.33)
high_thresh = lag_train["sentiment_lag1"].quantile(0.67)

low_returns  = lag_train.loc[lag_train["sentiment_lag1"] <= low_thresh,  "return"]
high_returns = lag_train.loc[lag_train["sentiment_lag1"] >= high_thresh, "return"]

t_stat, p_ttest = stats.ttest_ind(high_returns, low_returns, equal_var=False)

print("─" * 55)
print(f"  HIGH sentiment days  n={len(high_returns)}  mean={high_returns.mean():+.5f}")
print(f"  LOW  sentiment days  n={len(low_returns)}   mean={low_returns.mean():+.5f}")
print(f"  Welch t = {t_stat:+.4f}   p = {p_ttest:.4f}   {'Significant ✓' if p_ttest < 0.05 else 'Not significant ✗'}")
print("─" * 55)

fig = go.Figure()
for label, data, color in [
    ("Low LLM Sentiment",  low_returns,  "#fd8585"),
    ("High LLM Sentiment", high_returns, "#6cc0ff"),
]:
    fig.add_trace(go.Box(
        y=data, name=label,
        marker_color=color, boxmean="sd",
        line_color=color,
    ))

fig.update_layout(
    title=dict(
        text=(f"<b>Returns: High vs Low LLM Sentiment Days</b><br>"
              f"<span style='font-size:14px;color:#dbedf7'>"
              f"Welch t = {t_stat:+.3f}, p = {p_ttest:.4f}</span>"),
        x=0.5, font=dict(size=16, color="#ffdf6b"),
    ),
    yaxis_title="Log Return", width=700, height=500,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=14),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.show()


# %%
# ── 4.3  Event Study ─────────────────────────────────────────────────────────

ROLL_WINDOW       = 20
SHOCK_MULTIPLIER  = 1.5
EST_WINDOW        = 60
EVENT_PRE         = 2
EVENT_POST        = 5

roll_mean = aligned["sentiment"].rolling(ROLL_WINDOW).mean()
roll_std  = aligned["sentiment"].rolling(ROLL_WINDOW).std()

shock_mask = (aligned["sentiment"] - roll_mean).abs() > (SHOCK_MULTIPLIER * roll_std)
shock_idx  = np.where(shock_mask)[0]
shock_idx  = shock_idx[
    (shock_idx >= EST_WINDOW + EVENT_PRE) &
    (shock_idx <  len(aligned) - EVENT_POST - 1)
]

print(f"LLM sentiment shocks detected: {len(shock_idx)}")

window_range = range(-EVENT_PRE, EVENT_POST + 1)
car_matrix   = []

for idx in shock_idx:
    est_data   = aligned.iloc[idx - EST_WINDOW - EVENT_PRE : idx - EVENT_PRE]
    event_data = aligned.iloc[idx - EVENT_PRE : idx + EVENT_POST + 1]
    if len(est_data) < 20:
        continue
    slope, intercept, *_ = stats.linregress(est_data["market_return"], est_data["return"])
    ar = event_data["return"].values - (intercept + slope * event_data["market_return"].values)
    if len(ar) == len(window_range):
        car_matrix.append(ar)

if car_matrix:
    car_matrix = np.array(car_matrix)
    mean_ar    = car_matrix.mean(axis=0)
    se_ar      = car_matrix.std(axis=0) / np.sqrt(len(car_matrix))
    car        = np.cumsum(mean_ar)
    days       = list(window_range)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[
            "<b>Average Abnormal Return (AAR) per day</b>",
            "<b>Cumulative Abnormal Return (CAR)</b>",
        ],
    )
    fig.add_trace(
        go.Bar(x=days, y=mean_ar,
               error_y=dict(type="data", array=1.96 * se_ar, visible=True),
               marker_color=np.where(np.array(mean_ar) >= 0, "#6cc0ff", "#fd8585"),
               showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=days, y=car, mode="lines+markers",
                   line=dict(color="#a9f784", width=3),
                   marker=dict(size=8), showlegend=False),
        row=2, col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

    fig.update_layout(
        title=dict(
            text=(f"<b>Event Study: Abnormal Returns Around LLM Sentiment Shocks</b><br>"
                  f"<span style='font-size:13px;color:#dbedf7'>"
                  f"N events = {len(car_matrix)}, threshold = ±{SHOCK_MULTIPLIER}σ</span>"),
            x=0.5, font=dict(size=16, color="#ffdf6b"),
        ),
        width=900, height=600,
        plot_bgcolor="#282c34", paper_bgcolor="#282c34",
        font=dict(color="#dbedf7", size=14),
    )
    fig.update_xaxes(title_text="Days relative to shock", gridcolor="#45474d",
                     zerolinecolor="#45474d", row=2, col=1)
    fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d")
    fig.show()
else:
    print("Not enough events with sufficient estimation windows.")


# %%
# ── 4.4  Sharpe Ratio ────────────────────────────────────────────────────────

def sharpe(returns: np.ndarray, annualise: int = 252) -> float:
    mu, sigma = returns.mean(), returns.std()
    return (mu / sigma * np.sqrt(annualise)) if sigma > 0 else 0.0


def compute_strategy(df, train_mean, train_std, vol_median):
    z = (df["sentiment_lag1"] - train_mean) / train_std
    base_signal = np.clip(z, 0, 1)
    vol_20  = df["return"].rolling(20, min_periods=10).std()
    high_vol = vol_20 > vol_median
    signal  = np.where(high_vol, base_signal, 1.0)
    return signal, signal * df["return"].values, df["return"].values


train_sent_mean  = lag_train["sentiment_lag1"].mean()
train_sent_std   = lag_train["sentiment_lag1"].std()
train_vol_median = lag_train["return"].rolling(20, min_periods=10).std().median()

signal_train, pnl_strat_train, pnl_bh_train = compute_strategy(
    lag_train, train_sent_mean, train_sent_std, train_vol_median)
signal_test,  pnl_strat_test,  pnl_bh_test  = compute_strategy(
    lag_test,  train_sent_mean, train_sent_std, train_vol_median)
signal_full,  pnl_strategy,    pnl_buyhold   = compute_strategy(
    lag_df,    train_sent_mean, train_sent_std, train_vol_median)

sr_strat_train = sharpe(pnl_strat_train)
sr_bh_train    = sharpe(pnl_bh_train)
sr_strat_test  = sharpe(pnl_strat_test)
sr_bh_test     = sharpe(pnl_bh_test)

print("─" * 55)
print(f"  TRAIN  Strategy Sharpe = {sr_strat_train:+.4f}   B&H = {sr_bh_train:+.4f}")
print(f"  TEST   Strategy Sharpe = {sr_strat_test:+.4f}   B&H = {sr_bh_test:+.4f}")
print("─" * 55)

cumulative_strategy = np.exp(np.cumsum(pnl_strategy))
cumulative_buyhold  = np.exp(np.cumsum(pnl_buyhold))
split_date = lag_df.index[split_idx - 1] if split_idx - 1 < len(lag_df) else lag_df.index[-1]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=lag_df.index, y=cumulative_strategy,
    name="LLM Sentiment Strategy",
    line=dict(color="#a9f784", width=2.5),
))
fig.add_trace(go.Scatter(
    x=lag_df.index, y=cumulative_buyhold,
    name="Buy & Hold",
    line=dict(color="#6cc0ff", width=2.5, dash="dash"),
))
fig.add_shape(type="line", x0=str(split_date.date()), x1=str(split_date.date()),
              y0=0, y1=1, yref="paper",
              line=dict(color="#ffdf6b", width=2, dash="dot"))
fig.add_annotation(x=str(split_date.date()), y=0.97, yref="paper",
                   text="← Train | Test →", showarrow=False,
                   font=dict(color="#ffdf6b", size=12),
                   xanchor="left", bgcolor="rgba(0,0,0,0)")

fig.update_layout(
    title=dict(
        text=(f"<b>Cumulative Return: LLM Strategy vs Buy & Hold</b><br>"
              f"<span style='font-size:13px;color:#dbedf7'>"
              f"Train Sharpe: {sr_strat_train:+.2f} vs {sr_bh_train:+.2f}  |  "
              f"Test Sharpe: {sr_strat_test:+.2f} vs {sr_bh_test:+.2f}</span>"),
        x=0.5, font=dict(size=16, color="#ffdf6b"),
    ),
    xaxis_title="Date", yaxis_title="Cumulative Return (normalised to 1)",
    width=1000, height=480,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=14),
    legend=dict(bgcolor="rgba(0,0,0,0)", x=0.02, y=0.97),
)
fig.update_xaxes(gridcolor="#45474d")
fig.update_yaxes(gridcolor="#45474d", zerolinecolor="#45474d")
fig.show()


# %%
# ── 4.5  Bootstrap CI for Pearson r ──────────────────────────────────────────

N_BOOTSTRAP = 5000
random.seed(0)
np.random.seed(0)

pairs = lag_train[["sentiment_lag1", "return"]].values
n     = len(pairs)

boot_r = []
for _ in range(N_BOOTSTRAP):
    sample = pairs[np.random.randint(0, n, size=n)]
    r_boot, _ = stats.pearsonr(sample[:, 0], sample[:, 1])
    boot_r.append(r_boot)

boot_r = np.array(boot_r)
ci_low, ci_high = np.percentile(boot_r, [2.5, 97.5])

print("─" * 55)
print(f"  Point estimate r  = {r:+.4f}")
print(f"  95% Bootstrap CI  = [{ci_low:+.4f},  {ci_high:+.4f}]")
print(f"  CI excludes 0?    {'Yes ✓' if ci_low > 0 or ci_high < 0 else 'No ✗'}")
print("─" * 55)

fig = go.Figure()
fig.add_trace(go.Histogram(
    x=boot_r, nbinsx=80,
    marker_color="#6cc0ff", opacity=0.85,
))
fig.add_vline(x=r, line_color="#ffdf6b", line_width=3,
              annotation_text=f"  r = {r:+.4f}", annotation_font_color="#ffdf6b")
fig.add_vline(x=ci_low,  line_color="#fd8585", line_dash="dash", line_width=2)
fig.add_vline(x=ci_high, line_color="#fd8585", line_dash="dash", line_width=2,
              annotation_text=f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}]  ",
              annotation_position="top left",
              annotation_font_color="#fd8585")

fig.update_layout(
    title=dict(
        text="<b>Bootstrap Distribution of Pearson r  (N = 5,000 resamples)</b>",
        x=0.5, font=dict(size=16, color="#ffdf6b"),
    ),
    xaxis_title="r", yaxis_title="Count",
    width=900, height=430,
    plot_bgcolor="#282c34", paper_bgcolor="#282c34",
    font=dict(color="#dbedf7", size=14),
    showlegend=False,
)
fig.update_xaxes(gridcolor="#45474d")
fig.update_yaxes(gridcolor="#45474d")
fig.show()


# %% [markdown]
# ---
# ## 5 · Results Summary
# ---

# %%
print("\n" + "═" * 65)
print(f"  NEWS SENTIMENT → STOCK RETURN ANALYSIS — {TICKER}")
print("═" * 65)

print(f"\n  ① Pearson  r = {r:+.4f}   p = {p_value:.4f}   {'significant ✓' if p_value < 0.05 else 'not significant ✗'}")
print(f"     Spearman ρ = {rho:+.4f}   p = {p_spearman:.4f}   {'significant ✓' if p_spearman < 0.05 else 'not significant ✗'}")
print(f"\n  ② Welch t = {t_stat:+.4f}   p = {p_ttest:.4f}   {'significant ✓' if p_ttest < 0.05 else 'not significant ✗'}")

if car_matrix is not None and len(car_matrix) > 0:
    print(f"\n  ③ Event Study  ({len(car_matrix)} shock events)   CAR = {car[-1]:+.5f}")

print(f"\n  ④ Out-of-sample Sharpe — Strategy: {sr_strat_test:+.4f}   B&H: {sr_bh_test:+.4f}")
print(f"\n  ⑤ Bootstrap 95% CI  [{ci_low:+.4f},  {ci_high:+.4f}]   excludes 0? {'Yes ✓' if ci_low > 0 or ci_high < 0 else 'No ✗'}")

sig_count = sum([p_value < 0.05, p_spearman < 0.05, p_ttest < 0.05, (ci_low > 0 or ci_high < 0)])
print("\n  Interpretation:")
if sig_count >= 2:
    print("  → Multiple tests significant: weak but detectable LLM sentiment signal.")
else:
    print("  → Results inconclusive: LLM sentiment alone is not a reliable predictor.")
print("  → This is expected — markets are noisy and semi-efficient by design.")
print("═" * 65 + "\n")
