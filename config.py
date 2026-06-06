"""
config.py — Single source of truth for all Real_Trade_Forecasting parameters.

Import this in every notebook instead of copy-pasting constants:
    import sys; sys.path.insert(0, '.')
    from config import *

Any threshold, model assignment, or broker parameter change is made here once
and propagates automatically to all downstream notebooks (06, 12, 13, 14g,
20b, 21, 22, 23a, 23b, 24).
"""

import json
import os

# ── Assets ─────────────────────────────────────────────────────────────────────
ASSETS      = ['XAUUSD', 'XAGUSD', 'USOIL', 'NVDA', 'GOOG']
COMMODITIES = ['XAUUSD', 'XAGUSD', 'USOIL']
EQUITIES    = ['NVDA', 'GOOG']

ASSET_TYPE = {
    'XAUUSD': 'commodity',
    'XAGUSD': 'commodity',
    'USOIL':  'commodity',
    'NVDA':   'stock',
    'GOOG':   'stock',
}

COLORS = {
    'XAUUSD': '#E8A838',
    'XAGUSD': '#8E9BAE',
    'USOIL':  '#4A4A8A',
    'NVDA':   '#76B900',
    'GOOG':   '#4285F4',
}

# ── Feature sets ───────────────────────────────────────────────────────────────
FEATURES_33 = [
    'RSI_8', 'RSI_14',
    'EMA_20', 'EMA_50', 'EMA_200',
    'MACD', 'MACD_signal', 'MACD_hist',
    'VWAP', 'STOCH_k', 'STOCH_d',
    'BB_upper', 'BB_lower', 'BB_mid', 'BB_pct', 'BB_width',
    'Fib_dist_618', 'Fib_dist_382', 'Fib_dist_500',
    'Near_Fib_618', 'Near_Fib_382',
    'Return_lag1', 'Return_lag2', 'Return_lag3',
    'RSI14_lag1',  'RSI14_lag2',  'RSI14_lag3',
    'MACDh_lag1',  'MACDh_lag2',  'MACDh_lag3',
    'BBpct_lag1',  'BBpct_lag2',  'BBpct_lag3',
]

# Intraday: +3 session dummies = std36
SESSION_FEATURES = ['Asia_session', 'London_session', 'NY_session']
FEATURES_36 = FEATURES_33 + SESSION_FEATURES

# Vol45 adds 9 volume features to std36
VOL_FEATURES = [
    'vol_ratio', 'vwap_dist', 'obv_slope', 'vpt',
    'cmf', 'eom', 'buy_vol_est', 'sell_vol_est', 'buy_sell_ratio',
]
FEATURES_45 = FEATURES_36 + VOL_FEATURES

# Equity-specific extra lags (weekly momentum — Phase improvement)
EQUITY_EXTRA_FEATURES = ['Return_lag5', 'RSI14_lag5']

# Convenience aliases used by most notebooks
FEATURES      = FEATURES_33   # daily default
FEATURES_INTRADAY = FEATURES_36  # intraday default

# ── Train / test split ─────────────────────────────────────────────────────────
TRAIN_TEST_RATIO = 0.80   # 80 % train, 20 % test — time-ordered, no shuffle
SEED = 42

# ── Model tags ─────────────────────────────────────────────────────────────────
# std36: 36-feature intraday model (price+momentum+session)
# vol45: 45-feature intraday model (std36 + volume)
MODEL_TAGS = ['std36', 'vol45']

# ── Best classifier per asset ──────────────────────────────────────────────────
# Source of truth: Phase 20b evaluation results.
# To update: re-run Phase 20b and call save_best_models() at the end,
# OR edit models/best_models.json directly, then reload with load_best_models().
# These hardcoded defaults are the Phase 20b results; they are overridden
# automatically when models/best_models.json exists.

_BEST_CLF_DEFAULTS = {
    'XAUUSD': {'clf': 'lgb',  'accuracy': 0.5927},
    'XAGUSD': {'clf': 'lgb',  'accuracy': 0.5805},
    'USOIL':  {'clf': 'lstm', 'accuracy': 0.5508},
    'NVDA':   {'clf': 'lgb',  'accuracy': 0.5350},
    'GOOG':   {'clf': 'xgb',  'accuracy': 0.5502},
}

BEST_MODELS_PATH = 'models/best_models.json'

def load_best_models(path: str = BEST_MODELS_PATH) -> dict:
    """
    Load best-model assignments from JSON.
    Falls back to Phase 20b hardcoded defaults if file not found.

    Returns a dict like:
        {'XAUUSD': {'clf': 'lgb', 'accuracy': 0.5927}, ...}
    """
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f'[config] Loaded best_models from {path}')
        return data
    print(f'[config] {path} not found — using Phase 20b defaults')
    return dict(_BEST_CLF_DEFAULTS)


def save_best_models(results: dict, path: str = BEST_MODELS_PATH) -> None:
    """
    Save best-model assignments to JSON.
    Call this at the end of Phase 20b after evaluation.

    results format: {'XAUUSD': {'clf': 'lgb', 'accuracy': 0.5927}, ...}
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'[config] Saved best_models → {path}')


def get_best_clf_dict() -> dict:
    """Convenience: returns {asset: clf_type} string dict for quick lookups."""
    bm = load_best_models()
    return {a: v['clf'] for a, v in bm.items()}


# ── Signal thresholds ──────────────────────────────────────────────────────────
# Daily dual-confirmation thresholds (Phase 06 calibration)
DAILY_THRESHOLDS = {
    'XAUUSD': 0.0004,
    'XAGUSD': 0.0004,
    'USOIL':  0.0008,
    'NVDA':   0.0015,
    'GOOG':   0.0008,
}

DAILY_CLF_BUY_THRESH = {
    'XAUUSD': 0.52,
    'XAGUSD': 0.52,
    'USOIL':  0.51,
    'NVDA':   0.56,
    'GOOG':   0.52,
}

DAILY_CLF_SELL_THRESH = {
    'XAUUSD': 0.50,
    'XAGUSD': 0.50,
    'USOIL':  0.56,
    'NVDA':   0.55,
    'GOOG':   0.50,
}

# RSI guard filters (applied to all daily signals)
RSI14_OVERBOUGHT = 68    # no BUY if RSI_14 > this
RSI14_OVERSOLD   = 32    # no SELL if RSI_14 < this
RSI8_OVERBOUGHT  = 80    # no BUY if RSI_8 > this
RSI8_OVERSOLD    = 20    # no SELL if RSI_8 < this

# Intraday thresholds (Phase 12 calibration)
INTRADAY_THRESHOLDS = {
    'XAUUSD': 0.00005,
    'XAGUSD': 0.0001,
    'USOIL':  0.0002,
    'NVDA':   0.0003,
    'GOOG':   0.0002,
}

INTRADAY_CLF_BUY_THRESH = {
    'XAUUSD': 0.505,
    'XAGUSD': 0.51,
    'USOIL':  0.50,
    'NVDA':   0.51,
    'GOOG':   0.51,
}

INTRADAY_CLF_SELL_THRESH = {
    'XAUUSD': 0.495,
    'XAGUSD': 0.49,
    'USOIL':  0.50,
    'NVDA':   0.49,
    'GOOG':   0.49,
}

# ── Signal cooldown ─────────────────────────────────────────────────────────────
# Minimum number of bars that must pass after a signal before a new signal
# fires on the same asset. Prevents overlapping / double-entry trades.
# Daily: 1 bar cooldown = no back-to-back same-day signals.
# Intraday 15m: 4 bars cooldown = 1-hour minimum between signals per asset.
# Intraday 1m:  15 bars cooldown = 15-minute minimum between signals per asset.
SIGNAL_COOLDOWN_DAILY   = 1    # bars
SIGNAL_COOLDOWN_15M     = 4    # bars
SIGNAL_COOLDOWN_1M      = 15   # bars

# ── ATR SL / TP parameters ─────────────────────────────────────────────────────
ATR_PERIOD   = 14
ATR_SL_MULT  = 1.5         # SL = ATR × 1.5
RR_RATIO     = 2.5         # target net RR = 1:2.5  →  TP = ATR × 3.75
ATR_TP_MULT  = ATR_SL_MULT * RR_RATIO   # = 3.75

# Trailing stop (Phase 11b / 14c)
TRAIL_ATR_MULT   = 1.5
HARD_TP_R        = 5.0
MAX_BARS_TRAIL   = {'15m': 20, '1m': 10}

# LSTM architecture constants (must match Phase 18 exactly)
LSTM_LOOKBACK = 20
LSTM_UNITS    = 64
LSTM_DROPOUT  = 0.2

# ── Broker / account parameters ───────────────────────────────────────────────
# Commodity account (confirmed live, Exness normal account)
COMMODITY_ACCOUNT = {
    'starting_capital':    5_000.0,
    'leverage':            400,
    'lot_step':            0.01,
    'min_lot':             0.01,
    'spread': {
        'XAUUSD': 0.30,    # $/oz, entry only
        'XAGUSD': 0.008,   # $/oz
        'USOIL':  0.05,    # $/bbl
    },
    'commission_per_side': 0.10,   # flat per trade, not per lot
}

# Equity account (standard stock account, no leverage)
EQUITY_ACCOUNT = {
    'starting_capital':    5_000.0,
    'leverage':            1,
    'lot_step':            1,       # whole shares
    'min_lot':             1,
    'spread': {
        'NVDA': 0.0,
        'GOOG': 0.0,
    },
    'commission_per_side': 0.10,
}

# Cent account (Exness cent, theoretical — broker params TBC)
CENT_ACCOUNT = {
    'starting_capital':  100.0,
    'leverage':          2000,
    'lot_step':          0.001,
    'min_lot':           0.001,
    'commission_per_side': 0.0,   # TBC — use theoretical R-multiples
}

# Contract values per 1 standard lot
CONTRACT_VALUE = {
    'XAUUSD': 100.0,     # 1 lot = 100 oz
    'XAGUSD': 5000.0,    # 1 lot = 5000 oz
    'USOIL':  1000.0,    # 1 lot = 1000 bbl
    'NVDA':   1.0,       # 1 share = $1 per $1 move
    'GOOG':   1.0,
}

RISK_PER_TRADE = 0.02   # 2 % of equity per trade

# ── Paths ──────────────────────────────────────────────────────────────────────
PATHS = {
    'raw':          'data/raw',
    'featured':     'data/featured',
    'intraday':     'data/intraday',
    'vol_featured': 'data/intraday/vol_featured',
    'models':       'models',
    'plots':        'plots/final',
    'logs':         'logs',
    'best_models':  BEST_MODELS_PATH,
}

# ── Session hours (UTC) ────────────────────────────────────────────────────────
SESSIONS = {
    'Asia':   (0,  6),
    'London': (8,  12),
    'NY':     (13, 17),
}

# ── Correlation-aware position sizing ─────────────────────────────────────────
# When two correlated assets signal in the same direction on the same bar,
# reduce each to CORR_REDUCED_RISK to cap total precious-metals exposure.
CORR_PAIRS         = [('XAUUSD', 'XAGUSD')]   # known high-correlation pairs
CORR_REDUCED_RISK  = 0.01   # 1% each instead of 2% when both signal together
CORR_FULL_RISK     = 0.02   # normal risk when only one signals

# ── Statistical tests ──────────────────────────────────────────────────────────
STAT_N_TEST    = 329     # daily test set size per asset
STAT_N_BOOT    = 10_000  # bootstrap resamples for CI
STAT_ALPHA     = 0.05    # significance level

if __name__ == '__main__':
    print('config.py loaded.')
    print(f'  Assets:   {ASSETS}')
    print(f'  Features: {len(FEATURES_33)} daily | {len(FEATURES_36)} intraday std36 | {len(FEATURES_45)} vol45')
    print(f'  Best classifiers:')
    bm = load_best_models()
    for a, v in bm.items():
        print(f'    {a:<8}: {v["clf"]:<6}  acc={v["accuracy"]:.4f}')
    print(f'  Signal cooldowns: daily={SIGNAL_COOLDOWN_DAILY}b | 15m={SIGNAL_COOLDOWN_15M}b | 1m={SIGNAL_COOLDOWN_1M}b')
    print(f'  ATR SL/TP: {ATR_SL_MULT}× / {ATR_TP_MULT}×  |  RR 1:{RR_RATIO}')
