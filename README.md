# Financial News Sentiment → Stock Returns

AP Statistics research project (Robert College, 2025–26) investigating whether LLM-scored financial news sentiment can predict short-term stock returns.

## What it does

1. **NLP foundations** — tokenisation, document-term matrices, cosine similarity
2. **Two sentiment scorers** — Loughran-McDonald finance lexicon vs Claude (LLM), head-to-head on the same headlines
3. **Real data pipeline** — fetches headlines from Alpha Vantage, scores them with Claude, aligns with daily price returns from Yahoo Finance
4. **5 statistical tests** on the sentiment → return relationship:
   - Pearson & Spearman correlation (with train/test split)
   - Welch t-test (high vs low sentiment days)
   - Event study with market model (abnormal returns around ±1.5σ sentiment shocks)
   - Sharpe ratio (LLM strategy vs buy & hold, out-of-sample)
   - Bootstrap 95% CI for Pearson r (5,000 resamples)

The key finding: LLM scoring (Claude reading full headline context) outperforms the lexicon baseline, but the predictive signal is weak and noisy — consistent with semi-strong market efficiency.

## Setup

```bash
pip install yfinance plotly pandas numpy scipy requests anthropic python-dotenv
```

Create a `.env` file in the project directory:
```
ALPHA_VANTAGE_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

Get a free Alpha Vantage key at [alphavantage.co](https://www.alphavantage.co/support/#api-key).

## Usage

Open `sentiment_analysis.py` in VS Code and run cells interactively (`# %%` markers). Or run the full script:

```bash
python sentiment_analysis.py
```

Enter a ticker when prompted (TSLA, NVDA, AAPL, AMZN, MSFT, META, GOOG, GME, AMD, NFLX). News headlines and LLM scores are cached locally so you only pay for API calls once per ticker.

Example data for TSLA is included (`news_cache_TSLA.csv`, `llm_scores_cache_TSLA.csv`).

## Stack

- `anthropic` — Claude Haiku for LLM sentiment scoring (~$0.003 per 400 headlines)
- `yfinance` — historical price data
- `plotly` — interactive charts
- `scipy` — statistical tests
