# Real Trade Forecasting

A full-cycle machine learning system for directional price forecasting and trade simulation across multiple financial assets and timeframes. Covers data collection, feature engineering, model training (Random Forest → LightGBM → LSTM → Transformer → Ensemble), statistical validation, and live bot deployment via MetaTrader 5.

---

## System Pipeline

```mermaid
flowchart TD
    A["`**Data Collection**
    yfinance · 5 assets
    Daily 7yr · 15M/5M/1M 60d`"] --> B

    B["`**Feature Engineering**
    33 base features
    + 9 volume = 45 total
    RSI · EMA · MACD · Fib · VWAP`"] --> C

    C{"`**Dual-Confirmation
    Signal**`"} --> D & E

    D["`**Regressor**
    LightGBM
    Predicted Δprice`"] --> F
    E["`**Classifier**
    LGB / LSTM / XGB
    Up or Down`"] --> F

    F{"`**RSI Guard
    Filter**`"} -->|Signal confirmed| G
    F -->|RSI extreme| X[No Trade]

    G["`**Trade Simulation**
    2% risk · 1:2.5 RR
    ATR-based SL/TP`"] --> H

    H["`**Live Bot**
    MetaTrader 5 API
    Windows only`"]

    style A fill:#1e3a5f,color:#fff
    style B fill:#1e3a5f,color:#fff
    style C fill:#2d6a4f,color:#fff
    style D fill:#1e3a5f,color:#fff
    style E fill:#1e3a5f,color:#fff
    style F fill:#2d6a4f,color:#fff
    style G fill:#1e3a5f,color:#fff
    style H fill:#6b2737,color:#fff
    style X fill:#555,color:#fff
```

---

## Assets & Data

| Asset | Type | Daily History | Intraday |
|-------|------|--------------|----------|
| XAUUSD | Commodity | 2019–2026 (7 yr) | 15M, 5M, 1M |
| XAGUSD | Commodity | 2019–2026 (7 yr) | 15M, 5M, 1M |
| USOIL | Commodity | 2019–2026 (7 yr) | 15M, 5M, 1M |
| NVDA | Equity | 2019–2026 (7 yr) | 15M, 5M, 1M |
| GOOG | Equity | 2019–2026 (7 yr) | 15M, 5M, 1M |

### Training Data Volume (rows per asset × timeframe)

```mermaid
xychart-beta
    title "Training Rows per Asset and Timeframe"
    x-axis ["XAUUSD", "XAGUSD", "USOIL", "NVDA", "GOOG"]
    y-axis "Rows" 0 --> 7000
    bar [1315, 1314, 1315, 1314, 1314]
    line [3480, 3479, 3465, 1088, 1088]
```

> **Bar** = Daily rows (7-year history). **Line** = 15M rows (60-day window).
> Equities (NVDA, GOOG) have shorter intraday history due to market-hours constraints.

---

## Results & Key Metrics

### LightGBM Classifier Accuracy by Asset

```mermaid
xychart-beta
    title "LightGBM Binary Classifier Accuracy (Daily Test Set)"
    x-axis ["XAUUSD", "XAGUSD", "USOIL", "NVDA", "GOOG"]
    y-axis "Accuracy (%)" 48 --> 63
    bar [59.27, 58.05, 52.89, 53.50, 52.28]
    line [50, 50, 50, 50, 50]
```

> **Line** = 50% random-walk baseline. XAUUSD is the strongest signal at 59.27%; XAUUSD and XAGUSD show statistically significant edge over random (p < 0.05, Phase 21 sign test).

---

### Timeframe Accuracy: Daily vs 15-Minute

```mermaid
xychart-beta
    title "Classifier Accuracy — Daily (bar) vs 15M (line)"
    x-axis ["XAUUSD", "XAGUSD", "USOIL", "NVDA", "GOOG"]
    y-axis "Accuracy (%)" 48 --> 62
    bar [59.27, 58.05, 52.89, 53.50, 52.28]
    line [51.84, 50.00, 53.29, 53.31, 51.84]
```

> Daily dominates on 4/5 assets due to 7 years of training data vs 60 days intraday.
> USOIL reverses — 15M (53.29%) beats daily (52.89%), likely because intraday volume patterns carry more information for oil.

---

### Model Evolution: Accuracy Progression

```mermaid
xychart-beta
    title "Average Directional Accuracy Across Model Generations"
    x-axis ["Baseline RF", "Tuned RF", "LightGBM Clf", "Best-Per-Asset"]
    y-axis "Avg Accuracy (%)" 46 --> 58
    bar [49.64, 47.07, 55.20, 56.18]
    line [50, 50, 50, 50]
```

> Tuned RF optimises MSE (price error), not direction — hence the apparent dip vs baseline Dstat.
> Switching to a dedicated classifier (LightGBM) delivers the real accuracy jump.

---

### Signal Distribution (Daily, Test Period — 329 bars)

```
Asset    │ Signal Rate │ BUY signals │ SELL signals │ Active bars
─────────┼─────────────┼─────────────┼──────────────┼────────────
XAUUSD   │   48.6%     │ ████████ 118│ ███ 42       │  160 / 329
XAGUSD   │   21.3%     │ ████ 64     │ 6            │   70 / 329
USOIL    │   21.0%     │ ████ 69     │ 0            │   69 / 329
NVDA     │   14.9%     │ ███ 49      │ 0            │   49 / 329
GOOG     │   47.7%     │ ████████ 155│ 2            │  157 / 329
─────────┴─────────────┴─────────────┴──────────────┴────────────
Total    │             │         455 │           50 │  505 signals
```

> Commodities (USOIL, XAGUSD) show near-zero SELL signals — the dual-confirmation filter is strongly biased long on these assets in the test period, reflecting the 2019–2026 commodity bull trend.

---

### LightGBM Regressor: MAE & Dstat per Asset

| Asset | Baseline RF MAE | Tuned RF MAE | LightGBM MAE | LightGBM Dstat |
|-------|:-:|:-:|:-:|:-:|
| XAUUSD | 1102.04 | 49.97 | **45.47** | 0.436 |
| XAGUSD | 18.45 | 1.400 | **1.405** | **0.506** |
| USOIL | 2.832 | 1.411 | **1.410** | 0.470 |
| NVDA | 31.36 | **3.121** | 3.154 | 0.448 |
| GOOG | 57.63 | 3.377 | **3.345** | **0.503** |

> XAUUSD baseline MAE of 1102 reflects raw price scale — after Optuna tuning the RF normalises to ~50, comparable to LightGBM.

---

### Real-World Cost Impact (Cent Account — $100, 1:2000 leverage)

```mermaid
xychart-beta
    title "Final Return (%) — Zero-Cost vs Real-World (15M and 1M)"
    x-axis ["15M Zero-Cost", "15M With Costs", "1M Zero-Cost", "1M With Costs"]
    y-axis "Return (%)" -80 --> 10
    bar [-59.68, -69.53, -2.62, -18.60]
    line [0, 0, 0, 0]
```

> **Line** = break-even. Spread + commission of $62.66 on a $100 account destroys 15M viability outright.
> 1M survives closer to break-even under zero-cost conditions (−2.62%) but costs drag it to −18.60%.

---

### Cost Breakdown: Cent Account 15M (259 trades, $100 start)

```
Source           │ Drag ($) │ % of Starting Capital
─────────────────┼──────────┼───────────────────────
Spread (entry)   │  $10.86  │  10.86%
Commission       │  $51.80  │  51.80%  ← dominant
─────────────────┼──────────┼───────────────────────
Total Cost       │  $62.66  │  62.66%
─────────────────┴──────────┴───────────────────────
Final Equity     │  $30.47  │  Return: −69.53%
Max Drawdown     │          │  −70.58%
```

---

### Normal Account Real-World ($5,000, 1:100 leverage)

| Timeframe | Trades | Win Rate | Final Equity | Return | Max DD |
|-----------|:------:|:--------:|:------------:|:------:|:------:|
| 15M Layer 1 (2% risk) | 259 | 49.0% | $3,882 | −22.4% | −27.6% |
| 15M Layer 2 (4% risk) | 259 | 49.0% | $2,938 | −41.2% | −48.5% |
| 1M Layer 1 (2% risk) | 68 | 54.4% | $4,798 | −4.0% | −14.5% |
| 1M Layer 2 (4% risk) | 68 | 54.4% | $4,548 | −9.0% | −27.3% |

> 1M on a normal account is the most viable configuration — just −4% with 2% risk per trade, vs −22% for 15M.

---

### Intraday 15M Signal Frequency (60-day window)

```
Asset    │ Signals │ BUY │ SELL │ Session Bars │ Signal Rate
─────────┼─────────┼─────┼──────┼──────────────┼────────────
XAUUSD   │   92    │  55 │  37  │   2,618      │   3.5%
XAGUSD   │  246    │ 218 │  28  │   2,617      │   9.4%
USOIL    │  295    │ 146 │ 149  │   2,606      │  11.3%
NVDA     │  164    │  41 │ 123  │     724      │  22.7%
GOOG     │  183    │ 128 │  55  │     724      │  25.3%
─────────┴─────────┴─────┴──────┴──────────────┴────────────
Total    │  980    │ 588 │ 392  │              │
```

> USOIL is the only intraday asset with balanced BUY/SELL directionality (146/149). Equities (NVDA, GOOG) have much higher signal rates due to fewer active session bars.

---

## Notebook Index

### Phase 1–8: Daily Data, Features & Baseline Models

| Notebook | Title | Description |
|----------|-------|-------------|
| [01_data_collection.ipynb](01_data_collection.ipynb) | Data Collection | Downloads 7 years of daily OHLCV data for all 5 assets via `yfinance`. Includes data validation and cleaning. |
| [02_eda.ipynb](02_eda.ipynb) | Exploratory Data Analysis | Analyzes price distributions, returns, volatility, autocorrelation, and asset correlations. Identifies trends and regime changes in the test period. |
| [03_features.ipynb](03_features.ipynb) | Feature Engineering (Daily) | Builds 33 technical features: RSI, EMA, MACD, Bollinger Bands, VWAP, Stochastic, Fibonacci retracement levels, and 3-period lag features. |
| [04_baseline_models.ipynb](04_baseline_models.ipynb) | Baseline Models | Trains a Random Forest regressor on 33 features with an 80/20 daily split. Evaluates MSE, MAE, and directional accuracy (Dstat). |
| [05_hypertuning.ipynb](05_hypertuning.ipynb) | Hyperparameter Tuning | Uses Optuna (TPE sampler, 100 trials, 5-fold time-series CV) to tune the Random Forest per-asset. Reduces baseline MSE by 10–30%. |
| [06_advanced_models.ipynb](06_advanced_models.ipynb) | Advanced Models — LightGBM | Trains LightGBM regressor + binary classifier per asset (Optuna, 50 trials). Introduces dual-confirmation signal architecture. Classifier reaches 52–60% accuracy. |
| [07_visualization.ipynb](07_visualization.ipynb) | Daily Visualization | Plots predictions vs actuals, Dstat shading per bar, feature importance via SHAP, and signal distribution over time. |
| [08_simulation_and_outlook.ipynb](08_simulation_and_outlook.ipynb) | Daily Trading Simulation | Simulates trading with 2% risk, 1:2.5 RR, ATR-based SL/TP, and geometric compounding. 444 trades on commodities, 58.8% win rate. |

---

### Phase 9–12: Intraday Data & Multi-Timeframe Models

| Notebook | Title | Description |
|----------|-------|-------------|
| [09_intraday_data.ipynb](09_intraday_data.ipynb) | Intraday Data Collection | Downloads 15M, 5M, and 1M OHLCV data for all 5 assets (max 60 days for 15M, 7 days for 1M/5M). Handles commodity vs equity trading hours. |
| [10_intraday_features.ipynb](10_intraday_features.ipynb) | Intraday Feature Engineering | Adapts 33 daily features to 15M, 5M, and 1M bars. Adds session-time filters (Asia, London, NY sessions). |
| [10b_volume_features.ipynb](10b_volume_features.ipynb) | Volume Features Engineering | Adds 9 volume-based features (CMF, OBV slope, VWAP distance, buy/sell ratio, EOM, VPT) to create the `vol45` feature set. |
| [11_intraday_models.ipynb](11_intraday_models.ipynb) | Intraday Models (15M/5M/1M) | Retrains LightGBM on intraday bars with 80/20 split. Compares classifier accuracy across timeframes (15M: 50–53%). |
| [11b_trail_retraining.ipynb](11b_trail_retraining.ipynb) | Trailing Stop Retraining | Trains LightGBM to predict R-multiples up to 5R instead of a fixed 2.5R exit, enabling trend-following behaviour. |
| [12_timeframe_comparison.ipynb](12_timeframe_comparison.ipynb) | Timeframe Comparison | Benchmarks daily vs 15M/5M/1M classifier accuracy. Daily outperforms intraday on 4/5 assets due to longer training history. |

---

### Phase 13–14: Trading Simulations & Cost Analysis

| Notebook | Title | Description |
|----------|-------|-------------|
| [13_live_bot.ipynb](13_live_bot.ipynb) | Live Trading Bot (MT5) | Connects to MetaTrader 5, loads best model per asset, executes real-time orders, and logs signals. Windows-only (MT5 dependency). |
| [14_cent_account_simulation.ipynb](14_cent_account_simulation.ipynb) | Cent Account Simulation ($100) | Simulates a $100 cent account with 1:2000 leverage using 444 Phase 8 daily trades on commodities. Theoretical ceiling ~$840k; realistic range $500–$5k after friction. |
| [14b_intraday_cent_account.ipynb](14b_intraday_cent_account.ipynb) | Intraday Cent Account | Simulates 15M/1M trading on a $100 cent account. 15M: −13.3% (257 trades); 1M: +14% (65 trades) — test window too short for reliable conclusions. |
| [14c_trail_simulation.ipynb](14c_trail_simulation.ipynb) | Trailing Stop Simulation | Simulates trades with 5R hard cap on trailing stops (ATR×1.5 trail, 20-bar max). Lower win rate but higher average R-multiples. |
| [14d_volume_ab_comparison.ipynb](14d_volume_ab_comparison.ipynb) | Volume Features A/B Test | Direct comparison of `std36` vs `vol45` feature sets on identical intraday signals. `vol45` improves accuracy by 6–21 pp. |
| [14e_realworld_simulation.ipynb](14e_realworld_simulation.ipynb) | Real-World Adjusted Simulation | Adds realistic execution costs (spread on entry, $0.20 flat commission, swap). 15M breaks even at ≥$0.90 XAUUSD spread; 1M unprofitable on cent accounts. |
| [14f_realworld_std36.ipynb](14f_realworld_std36.ipynb) | Real-World (std36 Baseline) | Repeats real-world simulation using the 36-feature baseline (no volume features). Confirms cost sensitivity across feature sets. |
| [14g_normal_account_realworld.ipynb](14g_normal_account_realworld.ipynb) | Normal Account Real-World | Real-world simulation on a $5,000 account (1:100 leverage, 0.01 min lot). 15M breaks even at lower spread; 1M viable on standard accounts. |

---

### Phase 15–17: Literature Review & Extended Baselines

| Notebook | Title | Description |
|----------|-------|-------------|
| [15_literature_review.ipynb](15_literature_review.ipynb) | Literature Review | Synthesises academic references on price prediction, directional forecasting, LSTMs, attention mechanisms, and ensemble methods for financial forecasting. |
| [16_baselines_extended.ipynb](16_baselines_extended.ipynb) | Extended Baselines | Tests additional baseline models (SVM, k-NN, XGBoost with auto-tuning) to establish a broader comparison set. |
| [17_model_comparison.ipynb](17_model_comparison.ipynb) | Model Comparison | Side-by-side comparison of Random Forest, LightGBM, LSTM, and Transformer on MAE, Dstat, and inference speed. |

---

### Phase 18–20: Deep Learning & Ensemble

| Notebook | Title | Description |
|----------|-------|-------------|
| [18_lstm.ipynb](18_lstm.ipynb) | LSTM Model Training | Trains a single-layer LSTM (64 units, 20-bar lookback, 20% dropout) per asset using PyTorch. USOIL classifier uses LSTM in the final ensemble. |
| [19_tft.ipynb](19_tft.ipynb) | Temporal Fusion Transformer | Implements TFT architecture (multi-head attention, variable selection network) as an alternative forecasting model. |
| [20a_debug.ipynb](20a_debug.ipynb) | Model Debugging | Diagnostic notebook for overfitting investigation and data leakage checks. |
| [20b_ensemble_final.ipynb](20b_ensemble_final.ipynb) | Ensemble (Final) | Combines LightGBM, Random Forest, and XGBoost via voting/stacking. Selects the best classifier per asset: LGB (XAUUSD, XAGUSD, NVDA), LSTM (USOIL), XGB (GOOG). |

---

### Phase 21–22: Statistical Validation & Ablation

| Notebook | Title | Description |
|----------|-------|-------------|
| [21_statistical_tests.ipynb](21_statistical_tests.ipynb) | Statistical Significance Tests | Sharpe ratio tests, Diebold-Mariano test, and bootstrap outperformance tests to confirm model edge versus random walk. |
| [22_ablation_study.ipynb](22_ablation_study.ipynb) | Ablation Study | Removes features incrementally (Fibonacci, lag, volume) to assess each group's contribution to directional accuracy. |

---

### Phase 23–24: Best-Model Simulations & Detailed Ablation

| Notebook | Title | Description |
|----------|-------|-------------|
| [23a_daily_bestmodel_simulation.ipynb](23a_daily_bestmodel_simulation.ipynb) | Best Model — Daily Simulation | Full simulation using best-per-asset classifiers on the daily test set with complete reporting (equity curve, drawdown, Sharpe). |
| [23b_intraday_bestmodel_simulation.ipynb](23b_intraday_bestmodel_simulation.ipynb) | Best Model — Intraday Simulation | Best-per-asset 15M/1M simulation. Demonstrates signal frequency and profitability scaling with timeframe. |
| [23c_equity_stock_simulation.ipynb](23c_equity_stock_simulation.ipynb) | Equity Stocks Simulation | Dedicated simulation for NVDA and GOOG (1:100 leverage cap). Evaluates the system on equities vs commodities. |
| [24_ablation_study.ipynb](24_ablation_study.ipynb) | Ablation Study (Detailed) | Extended ablation isolating Fibonacci-only, lag-only, and volume-only feature subsets vs full feature set to identify signal sources. |

---

## Best Model per Asset (Ensemble Selection)

```mermaid
flowchart LR
    XAUUSD --> LGB1[LightGBM\n59.27%]
    XAGUSD --> LGB2[LightGBM\n58.05%]
    USOIL  --> LSTM[LSTM\nPyTorch]
    NVDA   --> LGB3[LightGBM\n53.50%]
    GOOG   --> XGB[XGBoost]

    style LGB1 fill:#1e3a5f,color:#fff
    style LGB2 fill:#1e3a5f,color:#fff
    style LSTM fill:#2d6a4f,color:#fff
    style LGB3 fill:#1e3a5f,color:#fff
    style XGB  fill:#6b2737,color:#fff
```

---

## Key Results Summary

| Metric | Daily | 15M Intraday | 1M Intraday |
|--------|:-----:|:------------:|:-----------:|
| Best classifier accuracy | 59.3% (XAUUSD) | 53.3% (NVDA) | 55.1% (XAGUSD) |
| Avg classifier accuracy | 55.2% | 52.1% | 49.9% |
| Break-even win rate | 28.6% | 28.6% | 28.6% |
| Cent account return (no cost) | — | −59.7% | −2.6% |
| Cent account return (real cost) | — | −69.5% | −18.6% |
| Normal account return (real cost) | — | −22.4% | −4.0% |

---

## Requirements

- Python 3.10+
- `yfinance`, `ta`, `lightgbm`, `xgboost`, `scikit-learn`, `optuna`
- `torch` (LSTM / TFT)
- `MetaTrader5` (live bot, Windows only)
- `shap`, `matplotlib`, `seaborn`, `pandas`, `numpy`

Install dependencies:

```bash
pip install yfinance ta lightgbm xgboost scikit-learn optuna torch shap matplotlib seaborn
```

For the live trading bot, install [MetaTrader 5](https://www.metatrader5.com/) on Windows and run:

```bash
pip install MetaTrader5
```

---

## Project Structure

```
Real_Trade_Forecaseting/
├── 01_data_collection.ipynb
├── 02_eda.ipynb
├── 03_features.ipynb
├── 04_baseline_models.ipynb
├── 05_hypertuning.ipynb
├── 06_advanced_models.ipynb
├── 07_visualization.ipynb
├── 08_simulation_and_outlook.ipynb
├── 09_intraday_data.ipynb
├── 10_intraday_features.ipynb
├── 10b_volume_features.ipynb
├── 11_intraday_models.ipynb
├── 11b_trail_retraining.ipynb
├── 12_timeframe_comparison.ipynb
├── 13_live_bot.ipynb
├── 14_cent_account_simulation.ipynb
├── 14b_intraday_cent_account.ipynb
├── 14c_trail_simulation.ipynb
├── 14d_volume_ab_comparison.ipynb
├── 14e_realworld_simulation.ipynb
├── 14f_realworld_std36.ipynb
├── 14g_normal_account_realworld.ipynb
├── 15_literature_review.ipynb
├── 16_baselines_extended.ipynb
├── 17_model_comparison.ipynb
├── 18_lstm.ipynb
├── 19_tft.ipynb
├── 20a_debug.ipynb
├── 20b_ensemble_final.ipynb
├── 21_statistical_tests.ipynb
├── 22_ablation_study.ipynb
├── 23a_daily_bestmodel_simulation.ipynb
├── 23b_intraday_bestmodel_simulation.ipynb
├── 23c_equity_stock_simulation.ipynb
└── 24_ablation_study.ipynb
```
