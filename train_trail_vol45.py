"""
Phase 11b equivalent — train trail-stop regressor + calibrate thresholds
for vol45 feature set. Produces:
  models/lgb_trail_{asset}_{tf}_vol45.pkl
  models/scaler_trail_{asset}_{tf}_vol45.pkl
  models/trail_thresholds_vol45.json
"""
import json
import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

SEED       = 42
ASSETS     = ['XAUUSD', 'XAGUSD', 'USOIL']
TIMEFRAMES = ['15m', '1m']
MODEL_TAG  = 'vol45'

FEATURES_36 = [
    'RSI_8', 'RSI_14', 'EMA_20', 'EMA_50', 'EMA_200',
    'MACD', 'MACD_signal', 'MACD_hist',
    'VWAP', 'STOCH_k', 'STOCH_d',
    'BB_upper', 'BB_lower', 'BB_mid', 'BB_pct', 'BB_width',
    'Fib_dist_618', 'Fib_dist_382', 'Fib_dist_500',
    'Near_Fib_618', 'Near_Fib_382',
    'Return_lag1', 'Return_lag2', 'Return_lag3',
    'RSI14_lag1',  'RSI14_lag2',  'RSI14_lag3',
    'MACDh_lag1',  'MACDh_lag2',  'MACDh_lag3',
    'BBpct_lag1',  'BBpct_lag2',  'BBpct_lag3',
    'Asia_session', 'London_session', 'NY_session',
]
VOL_FEATURES = [
    'vol_ratio', 'vwap_dist', 'obv_slope', 'vpt',
    'cmf', 'eom', 'buy_vol_est', 'sell_vol_est', 'buy_sell_ratio',
]
FEATURES = FEATURES_36 + VOL_FEATURES

TRAIL_ATR_MULT = 1.5
HARD_TP_R      = 5.0
MAX_BARS       = {'15m': 20, '1m': 10}

LGB_PARAMS = {
    'n_estimators':     800,
    'learning_rate':    0.03,
    'num_leaves':       63,
    'max_depth':        7,
    'min_child_samples': 30,
    'subsample':        0.8,
    'colsample_bytree': 0.8,
    'reg_alpha':        0.1,
    'reg_lambda':       0.1,
    'random_state':     SEED,
    'n_jobs':           -1,
    'verbose':          -1,
}


def compute_atr(df, period=14):
    high, low, close = df['High'], df['Low'], df['Close']
    prev = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_trail_target(closes, atrs, i, direction, tf):
    max_bars = MAX_BARS[tf]
    n        = len(closes)
    entry    = closes[i]
    sl_dist  = atrs[i] * TRAIL_ATR_MULT
    if sl_dist <= 0:
        return 0.0

    if direction == 1:
        trail_stop = entry - sl_dist
        peak = entry
        for j in range(i + 1, min(i + max_bars + 1, n)):
            c = closes[j]
            if c > peak:
                peak = c
                trail_stop = peak - sl_dist
            if c <= trail_stop:
                return float(np.clip((trail_stop - entry) / sl_dist, -1.0, HARD_TP_R))
        exit_i = min(i + max_bars, n - 1)
        return float(np.clip((closes[exit_i] - entry) / sl_dist, -1.0, HARD_TP_R))
    else:
        trail_stop = entry + sl_dist
        trough = entry
        for j in range(i + 1, min(i + max_bars + 1, n)):
            c = closes[j]
            if c < trough:
                trough = c
                trail_stop = trough + sl_dist
            if c >= trail_stop:
                return float(np.clip((entry - trail_stop) / sl_dist, -1.0, HARD_TP_R))
        exit_i = min(i + max_bars, n - 1)
        return float(np.clip((entry - closes[exit_i]) / sl_dist, -1.0, HARD_TP_R))


print('=' * 60)
print('Phase 11b vol45 — Trail regressor + threshold calibration')
print(f'Assets: {ASSETS} | Timeframes: {TIMEFRAMES}')
print('=' * 60)

TRAIL_THRESHOLDS = {}

for tf in TIMEFRAMES:
    TRAIL_THRESHOLDS[tf] = {}
    print(f'\nTimeframe: {tf}')

    for asset in ASSETS:
        reg_out    = f'models/lgb_trail_{asset}_{tf}_{MODEL_TAG}.pkl'
        scaler_out = f'models/scaler_trail_{asset}_{tf}_{MODEL_TAG}.pkl'

        # Load vol-featured CSV
        df = pd.read_csv(
            f'data/intraday/vol_featured/{asset}_{tf}_vol.csv',
            index_col=0, parse_dates=True
        )
        df['ATR'] = compute_atr(df, 14)
        df.dropna(subset=FEATURES + ['ATR'], inplace=True)

        split   = int(len(df) * 0.8)
        df_full = df.reset_index(drop=True)
        closes  = df_full['Close'].values
        atrs    = df_full['ATR'].values

        # Direction from next-bar log return
        log_ret_next = np.log(df_full['Close'].shift(-1) / df_full['Close']).fillna(0).values
        directions   = np.sign(log_ret_next)

        print(f'  [{asset} {tf}] computing trail targets for {split} train bars...')
        targets = np.zeros(len(df_full))
        for i in range(split - 1):
            d = int(directions[i])
            if d == 0:
                d = 1
            targets[i] = compute_trail_target(closes, atrs, i, d, tf)

        # Train set
        mask_train = targets[:split] != 0
        X_train = df_full[FEATURES].iloc[:split][mask_train].values
        y_train = targets[:split][mask_train]

        scaler    = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)

        reg = lgb.LGBMRegressor(**LGB_PARAMS)
        reg.fit(
            X_train_s, y_train,
            eval_set=[(X_train_s, y_train)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)]
        )

        # Test evaluation
        X_test_s  = scaler.transform(df_full[FEATURES].iloc[split:].values)
        pred_test = reg.predict(X_test_s)
        actual_test = np.array([
            compute_trail_target(closes, atrs, split + i,
                                 int(directions[split + i]) if directions[split + i] != 0 else 1,
                                 tf)
            for i in range(len(df_full) - split)
        ])
        rmse    = np.sqrt(mean_squared_error(actual_test, pred_test))
        dir_acc = (np.sign(pred_test) == np.sign(actual_test)).mean()

        # Calibrate threshold on training predictions
        pred_all_train = reg.predict(scaler.transform(df_full[FEATURES].iloc[:split].values))
        min_sigs = max(50, int(split * (1.0 / 50.0)))
        best_thresh, best_mean_r = 0.0, -999.0
        for thresh in np.arange(0.0, 4.0, 0.05):
            mask = pred_all_train > thresh
            if mask.sum() < min_sigs:
                continue
            mean_r = targets[:split][mask].mean()
            if mean_r > best_mean_r:
                best_mean_r = mean_r
                best_thresh = thresh

        TRAIL_THRESHOLDS[tf][asset] = round(best_thresh, 4)

        joblib.dump(reg,    reg_out)
        joblib.dump(scaler, scaler_out)
        print(f'  {asset}: RMSE={rmse:.4f}R | DirAcc={dir_acc:.1%} | '
              f'Threshold={best_thresh:.3f}R → saved')

# Save thresholds JSON
out_json = f'models/trail_thresholds_{MODEL_TAG}.json'
with open(out_json, 'w') as f:
    json.dump(TRAIL_THRESHOLDS, f, indent=2)
print(f'\nSaved: {out_json}')
print('TRAIL_THRESHOLDS =', TRAIL_THRESHOLDS)
print('\nDone.')
