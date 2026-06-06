"""
signal_utils.py — Shared signal generation utilities.

Replaces the hardcoded thresholds scattered across Phases 06, 12, 14g, 23a, 23b, 23c.

Key exports:
    calibrate_thresholds()      Walk-forward threshold calibration on training set
    SignalGenerator             Class with cooldown guard and dual-confirmation logic
    load_calibrated_thresholds() Load saved calibrated thresholds from JSON

Usage in any notebook:
    import sys; sys.path.insert(0, '.')
    from signal_utils import calibrate_thresholds, SignalGenerator, load_calibrated_thresholds
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')


# ── Default (hardcoded) thresholds from Phase 06 / 12 ─────────────────────────
# Used as fallback when calibrated thresholds are not available.
DEFAULT_DAILY_THRESHOLDS = {
    'XAUUSD': {'reg': 0.0004, 'clf_buy': 0.52, 'clf_sell': 0.50},
    'XAGUSD': {'reg': 0.0004, 'clf_buy': 0.52, 'clf_sell': 0.50},
    'USOIL':  {'reg': 0.0008, 'clf_buy': 0.51, 'clf_sell': 0.56},
    'NVDA':   {'reg': 0.0015, 'clf_buy': 0.56, 'clf_sell': 0.55},
    'GOOG':   {'reg': 0.0008, 'clf_buy': 0.52, 'clf_sell': 0.50},
}

DEFAULT_INTRADAY_THRESHOLDS = {
    'XAUUSD': {'reg': 0.00005, 'clf_buy': 0.505, 'clf_sell': 0.495},
    'XAGUSD': {'reg': 0.0001,  'clf_buy': 0.51,  'clf_sell': 0.49},
    'USOIL':  {'reg': 0.0002,  'clf_buy': 0.50,  'clf_sell': 0.50},
    'NVDA':   {'reg': 0.0003,  'clf_buy': 0.51,  'clf_sell': 0.49},
    'GOOG':   {'reg': 0.0002,  'clf_buy': 0.51,  'clf_sell': 0.49},
}

CALIBRATED_THRESHOLDS_PATH = 'models/calibrated_thresholds.json'


# ── Walk-forward threshold calibration ─────────────────────────────────────────

def calibrate_thresholds(
    pred_log_ret: np.ndarray,
    clf_probs: np.ndarray,
    actual_direction: np.ndarray,
    timeframe: str = 'daily',
    n_reg_steps: int = 20,
    n_clf_steps: int = 15,
    min_signals: int = 20,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Walk-forward calibration of signal thresholds on the **training set only**.

    Instead of manually picking thresholds (the current approach), this scans
    a grid of (reg_threshold, clf_buy_threshold) pairs and selects the combination
    that maximizes mean win rate on the training set, subject to a minimum signal
    count. The resulting thresholds are applied to the held-out test set.

    Parameters
    ----------
    pred_log_ret : array-like, shape (n_train,)
        Regressor log-return predictions on the training set.
    clf_probs : array-like, shape (n_train,)
        Classifier P(up) probabilities on the training set.
    actual_direction : array-like, shape (n_train,)
        Binary labels: 1 = price went up, 0 = down.
    timeframe : 'daily' or '15m' or '1m'
        Controls the search range for reg_threshold.
    n_reg_steps : int
        Number of regressor threshold values to scan.
    n_clf_steps : int
        Number of classifier probability threshold values to scan.
    min_signals : int
        Minimum signals required for a threshold pair to be considered valid.
    verbose : bool
        Print calibration results.

    Returns
    -------
    dict with keys 'reg', 'clf_buy', 'clf_sell', 'n_signals', 'train_wr'
    """
    pred_log_ret    = np.asarray(pred_log_ret, dtype=np.float32)
    clf_probs       = np.asarray(clf_probs,    dtype=np.float32)
    actual_direction = np.asarray(actual_direction, dtype=np.int32)

    n = len(pred_log_ret)
    assert len(clf_probs) == n and len(actual_direction) == n, \
        'All arrays must have the same length.'

    # Define search ranges based on timeframe
    if timeframe == 'daily':
        reg_max   = float(np.abs(pred_log_ret).quantile_approx(0.90)
                          if hasattr(pred_log_ret, 'quantile_approx')
                          else np.percentile(np.abs(pred_log_ret), 90))
        reg_range = np.linspace(0.0, max(reg_max, 0.002), n_reg_steps)
    else:
        # Intraday: much smaller log-return magnitudes
        reg_max   = float(np.percentile(np.abs(pred_log_ret), 90))
        reg_range = np.linspace(0.0, max(reg_max, 0.0001), n_reg_steps)

    clf_range = np.linspace(0.50, 0.60, n_clf_steps)

    best_wr        = -1.0
    best_reg       = reg_range[0]
    best_clf_buy   = 0.52
    best_n_signals = 0

    for reg_thresh in reg_range:
        for clf_buy in clf_range:
            # BUY signals only (calibrate buy direction; mirror for sell)
            mask_buy = (pred_log_ret > reg_thresh) & (clf_probs > clf_buy)
            if mask_buy.sum() < min_signals:
                continue
            wr_buy = actual_direction[mask_buy].mean()

            # Also evaluate SELL signals
            clf_sell = 1.0 - clf_buy   # symmetric
            mask_sell = (pred_log_ret < -reg_thresh) & (clf_probs < clf_sell)
            if mask_sell.sum() < min_signals:
                # Accept buy-only calibration if sells too sparse
                combined_wr = wr_buy
                n_sigs      = mask_buy.sum()
            else:
                # Sell direction: win = actual_direction == 0
                wr_sell     = (1 - actual_direction[mask_sell]).mean()
                combined_wr = (wr_buy * mask_buy.sum() + wr_sell * mask_sell.sum()) / \
                               (mask_buy.sum() + mask_sell.sum())
                n_sigs      = mask_buy.sum() + mask_sell.sum()

            if combined_wr > best_wr:
                best_wr        = combined_wr
                best_reg       = float(reg_thresh)
                best_clf_buy   = float(clf_buy)
                best_n_signals = int(n_sigs)

    best_clf_sell = round(1.0 - best_clf_buy, 4)

    result = {
        'reg':       round(best_reg,     6),
        'clf_buy':   round(best_clf_buy,  3),
        'clf_sell':  round(best_clf_sell, 3),
        'n_signals': best_n_signals,
        'train_wr':  round(best_wr,       4),
    }

    if verbose:
        print(f'  Calibrated thresholds ({timeframe}):')
        print(f'    reg_thresh = {result["reg"]:.6f}')
        print(f'    clf_buy    = {result["clf_buy"]:.3f}  |  clf_sell = {result["clf_sell"]:.3f}')
        print(f'    Training signals: {result["n_signals"]}  |  Training WR: {result["train_wr"]:.4f}')

    return result


def save_calibrated_thresholds(
    thresholds: Dict,
    path: str = CALIBRATED_THRESHOLDS_PATH,
) -> None:
    """
    Save calibrated thresholds dict to JSON.

    Expected format:
        {
          'XAUUSD': {'daily': {'reg': ..., 'clf_buy': ..., 'clf_sell': ...},
                     '15m':   {...}, '1m': {...}},
          ...
        }
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(thresholds, f, indent=2)
    print(f'[signal_utils] Saved calibrated thresholds → {path}')


def load_calibrated_thresholds(
    path: str = CALIBRATED_THRESHOLDS_PATH,
    timeframe: str = 'daily',
    fallback: Optional[Dict] = None,
) -> Dict[str, Dict]:
    """
    Load calibrated thresholds from JSON.
    Falls back to DEFAULT_DAILY_THRESHOLDS or DEFAULT_INTRADAY_THRESHOLDS if
    the JSON file does not exist.

    Returns
    -------
    dict: {asset: {'reg': float, 'clf_buy': float, 'clf_sell': float}}
    """
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        # Extract the requested timeframe
        result = {}
        for asset, tfs in data.items():
            if timeframe in tfs:
                result[asset] = tfs[timeframe]
            else:
                # Fallback to defaults for missing timeframe
                fb = DEFAULT_DAILY_THRESHOLDS if timeframe == 'daily' \
                     else DEFAULT_INTRADAY_THRESHOLDS
                result[asset] = fb.get(asset, {'reg': 0.0004, 'clf_buy': 0.52, 'clf_sell': 0.50})
        print(f'[signal_utils] Loaded calibrated thresholds from {path} (timeframe={timeframe})')
        return result

    print(f'[signal_utils] {path} not found — using hardcoded defaults (timeframe={timeframe})')
    if fallback:
        return fallback
    return DEFAULT_DAILY_THRESHOLDS if timeframe == 'daily' else DEFAULT_INTRADAY_THRESHOLDS


# ── Signal generator with cooldown guard ───────────────────────────────────────

class SignalGenerator:
    """
    Stateful signal generator with cooldown guard.

    Enforces a minimum bar gap between consecutive signals on the same asset,
    matching the live bot's 'max 1 open position per asset' constraint.

    Parameters
    ----------
    asset : str
    thresholds : dict
        {'reg': float, 'clf_buy': float, 'clf_sell': float}
        If None, loads from calibrated_thresholds.json or uses defaults.
    cooldown_bars : int
        Minimum bars between signals. Use SIGNAL_COOLDOWN_DAILY from config.
    rsi14_ob, rsi14_os : float
        RSI-14 overbought / oversold guards.
    rsi8_ob, rsi8_os : float
        RSI-8 overbought / oversold guards.
    rr_ratio : float
        Target reward-to-risk ratio.
    atr_sl_mult : float
        SL = ATR × atr_sl_mult.

    Usage
    -----
    gen = SignalGenerator('XAUUSD', cooldown_bars=1)

    for i, row in df_test.iterrows():
        signal = gen.evaluate(
            pred_log_ret = row['pred_log_ret'],
            clf_prob     = row['clf_prob'],
            rsi14        = row['RSI_14'],
            rsi8         = row['RSI_8'],
            atr          = row['ATR'],
            entry_price  = row['Close'],
        )
        if signal is not None:
            # signal = {'direction': 'BUY'/'SELL', 'sl_price': ..., 'tp_price': ...}
            ...
    """

    def __init__(
        self,
        asset: str,
        thresholds: Optional[Dict] = None,
        cooldown_bars: int = 1,
        rsi14_ob: float = 68.0,
        rsi14_os: float = 32.0,
        rsi8_ob: float  = 80.0,
        rsi8_os: float  = 20.0,
        rr_ratio: float = 2.5,
        atr_sl_mult: float = 1.5,
        timeframe: str = 'daily',
    ):
        self.asset        = asset
        self.cooldown     = cooldown_bars
        self._bars_since  = cooldown_bars + 1   # start ready
        self.rsi14_ob     = rsi14_ob
        self.rsi14_os     = rsi14_os
        self.rsi8_ob      = rsi8_ob
        self.rsi8_os      = rsi8_os
        self.rr_ratio     = rr_ratio
        self.atr_sl_mult  = atr_sl_mult

        if thresholds is not None:
            self.thresholds = thresholds
        else:
            defaults = DEFAULT_DAILY_THRESHOLDS if timeframe == 'daily' \
                       else DEFAULT_INTRADAY_THRESHOLDS
            self.thresholds = defaults.get(
                asset, {'reg': 0.0004, 'clf_buy': 0.52, 'clf_sell': 0.50}
            )

        self._signal_count = 0
        self._blocked_count = 0   # signals blocked by cooldown

    def evaluate(
        self,
        pred_log_ret: float,
        clf_prob: float,
        rsi14: float,
        rsi8: float,
        atr: float,
        entry_price: float,
    ) -> Optional[Dict]:
        """
        Evaluate one bar. Returns a signal dict or None.

        The cooldown counter ticks on every call, regardless of whether
        a signal fires. This matches live bot behaviour where time passes
        whether or not a signal is generated.
        """
        self._bars_since += 1

        if pd.isna(atr) or atr <= 0:
            return None

        reg_thresh  = self.thresholds['reg']
        clf_buy     = self.thresholds['clf_buy']
        clf_sell    = self.thresholds['clf_sell']

        # Determine signal direction
        if   pred_log_ret >  reg_thresh and clf_prob >  clf_buy  \
             and rsi14 < self.rsi14_ob and rsi8 < self.rsi8_ob:
            direction = 'BUY'
        elif pred_log_ret < -reg_thresh and clf_prob <  clf_sell \
             and rsi14 > self.rsi14_os and rsi8 > self.rsi8_os:
            direction = 'SELL'
        elif rsi14 > 75 and rsi8 > 82 and pred_log_ret < 0:
            direction = 'SELL'
        elif rsi14 < 25 and rsi8 < 18 and pred_log_ret > 0:
            direction = 'BUY'
        else:
            return None   # no signal

        # Cooldown guard — block if not enough bars since last signal
        if self._bars_since <= self.cooldown:
            self._blocked_count += 1
            return None

        # Signal fires
        self._bars_since  = 0
        self._signal_count += 1

        sl_dist = self.atr_sl_mult * atr
        tp_dist = sl_dist * self.rr_ratio

        if direction == 'BUY':
            sl_price = entry_price - sl_dist
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist
            tp_price = entry_price - tp_dist

        return {
            'direction': direction,
            'entry':     round(entry_price, 5),
            'sl_price':  round(sl_price, 5),
            'tp_price':  round(tp_price, 5),
            'sl_dist':   round(sl_dist, 5),
            'tp_dist':   round(tp_dist, 5),
            'atr':       round(atr, 5),
        }

    @property
    def stats(self) -> Dict:
        return {
            'signals_fired':   self._signal_count,
            'signals_blocked': self._blocked_count,
            'block_rate':      round(
                self._blocked_count / max(self._signal_count + self._blocked_count, 1), 4
            ),
        }

    def reset(self) -> None:
        """Reset state between train/test or between runs."""
        self._bars_since   = self.cooldown + 1
        self._signal_count = 0
        self._blocked_count = 0


# ── Correlation-aware position sizing ─────────────────────────────────────────

def corr_adjusted_risk(
    active_signals: Dict[str, str],
    corr_pairs: list,
    full_risk: float = 0.02,
    reduced_risk: float = 0.01,
) -> Dict[str, float]:
    """
    Returns a {asset: risk_pct} dict, reducing risk for correlated pairs
    that both signal in the same direction simultaneously.

    Parameters
    ----------
    active_signals : {asset: 'BUY' or 'SELL'} — current bar's signals
    corr_pairs     : list of (asset_a, asset_b) pairs to check
    full_risk      : normal risk per trade (2%)
    reduced_risk   : reduced risk when correlated pair co-fires (1%)

    Example
    -------
    active = {'XAUUSD': 'BUY', 'XAGUSD': 'BUY', 'NVDA': 'SELL'}
    risk   = corr_adjusted_risk(active, [('XAUUSD', 'XAGUSD')])
    # → {'XAUUSD': 0.01, 'XAGUSD': 0.01, 'NVDA': 0.02}
    """
    risk = {a: full_risk for a in active_signals}

    for a, b in corr_pairs:
        if a in active_signals and b in active_signals:
            if active_signals[a] == active_signals[b]:
                # Same direction on correlated pair — halve each
                risk[a] = reduced_risk
                risk[b] = reduced_risk

    return risk


# ── Quick diagnostics ──────────────────────────────────────────────────────────

def threshold_impact_report(
    asset: str,
    pred_log_ret: np.ndarray,
    clf_probs: np.ndarray,
    actual_direction: np.ndarray,
    calibrated: Dict,
    default: Dict,
) -> None:
    """
    Print side-by-side comparison of signal quality under default vs calibrated
    thresholds. Run this on the test set to validate calibration improved quality.
    """
    pred_log_ret    = np.asarray(pred_log_ret)
    clf_probs       = np.asarray(clf_probs)
    actual_direction = np.asarray(actual_direction)

    print(f'\n  {asset} — Threshold Impact Report')
    print(f'  {"Config":<14} {"BUY sigs":>9} {"WR (buy)":>10} {"SELL sigs":>10} {"WR (sell)":>11}')
    print(f'  {"-"*60}')

    for label, t in [('Default', default), ('Calibrated', calibrated)]:
        m_buy  = (pred_log_ret > t['reg'])  & (clf_probs > t['clf_buy'])
        m_sell = (pred_log_ret < -t['reg']) & (clf_probs < t['clf_sell'])
        n_buy  = m_buy.sum()
        n_sell = m_sell.sum()
        wr_buy  = actual_direction[m_buy].mean()  if n_buy  > 0 else float('nan')
        wr_sell = (1 - actual_direction[m_sell]).mean() if n_sell > 0 else float('nan')
        print(f'  {label:<14} {n_buy:>9} {wr_buy:>10.4f} {n_sell:>10} {wr_sell:>11.4f}')


if __name__ == '__main__':
    # Smoke test
    np.random.seed(42)
    n = 300
    pred  = np.random.normal(0, 0.001, n).astype(np.float32)
    probs = np.random.uniform(0.45, 0.60, n).astype(np.float32)
    dirs  = (pred + np.random.normal(0, 0.0005, n) > 0).astype(int)

    print('=== Calibrate thresholds (smoke test) ===')
    result = calibrate_thresholds(pred, probs, dirs, timeframe='daily', verbose=True)

    print('\n=== SignalGenerator smoke test ===')
    gen = SignalGenerator('XAUUSD', thresholds=result, cooldown_bars=1)
    signals = []
    for i in range(n):
        s = gen.evaluate(pred[i], probs[i], 55.0, 50.0, 10.0, 2000.0)
        if s:
            signals.append(s)
    print(f'Signals fired: {len(signals)}')
    print(f'Generator stats: {gen.stats}')

    print('\n=== Corr-adjusted risk test ===')
    active = {'XAUUSD': 'BUY', 'XAGUSD': 'BUY', 'NVDA': 'SELL'}
    risk = corr_adjusted_risk(active, [('XAUUSD', 'XAGUSD')])
    print(f'Risk per asset: {risk}')
    assert risk['XAUUSD'] == 0.01
    assert risk['XAGUSD'] == 0.01
    assert risk['NVDA'] == 0.02
    print('All tests passed.')
