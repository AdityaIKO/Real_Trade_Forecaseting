"""
Train missing lgb_clf_*_vol45.pkl classifiers for 14b.
Targets: XAUUSD, XAGUSD, USOIL at 15m and 1m (6 models).
"""
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score

SEED = 42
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


def prepare_data(asset, timeframe):
    path = f'data/intraday/vol_featured/{asset}_{timeframe}_vol.csv'
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df['log_return_target'] = np.log(df['target_price'] / df['Close'])
    df['direction'] = (df['log_return_target'] > 0).astype(int)
    df.dropna(subset=FEATURES + ['log_return_target'], inplace=True)

    split = int(len(df) * 0.8)
    X_train = df[FEATURES].iloc[:split]
    y_train = df['direction'].iloc[:split].values
    X_test  = df[FEATURES].iloc[split:]
    y_test  = df['direction'].iloc[split:].values

    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f'  [{asset} {timeframe}] {len(df)} rows | train={split} test={len(df)-split}')
    return X_train_s, X_test_s, y_train, y_test


print('=' * 60)
print('Training missing lgb_clf_*_vol45.pkl classifiers')
print(f'Assets: {ASSETS} | Timeframes: {TIMEFRAMES}')
print('=' * 60)

for tf in TIMEFRAMES:
    print(f'\nTimeframe: {tf}')
    for asset in ASSETS:
        out_path = f'models/lgb_clf_{asset}_{tf}_{MODEL_TAG}.pkl'
        if os.path.exists(out_path):
            print(f'  {asset}: already exists, skipping.')
            continue

        X_train_s, X_test_s, y_train, y_test = prepare_data(asset, tf)
        tscv = TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                'n_estimators':     trial.suggest_int('n_estimators', 100, 500),
                'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
                'num_leaves':       trial.suggest_int('num_leaves', 15, 63),
                'max_depth':        trial.suggest_int('max_depth', 3, 8),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
                'lambda_l2':        trial.suggest_float('lambda_l2', 0.0, 1.0),
                'random_state': SEED, 'verbosity': -1, 'n_jobs': -1,
                'class_weight': 'balanced',
            }
            model  = lgb.LGBMClassifier(**params)
            scores = cross_val_score(model, X_train_s, y_train,
                                     cv=tscv, scoring='accuracy')
            return -scores.mean()

        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=SEED)
        )
        study.optimize(objective, n_trials=30, show_progress_bar=False)

        best = study.best_params
        best.update({'random_state': SEED, 'verbosity': -1,
                     'n_jobs': -1, 'class_weight': 'balanced'})
        model = lgb.LGBMClassifier(**best)
        model.fit(X_train_s, y_train)

        acc = accuracy_score(y_test, model.predict(X_test_s))
        joblib.dump(model, out_path)
        print(f'  {asset}: Accuracy={acc:.4f} → saved {out_path}')

print('\nDone.')
