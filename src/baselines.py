import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from tqdm import tqdm
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.base import ForecastingHorizon

from config import DATA_PROCESSED_DIR, RESULTS_DIR, HORIZON

def smape(y_true, y_pred):
    return 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

def run_baselines():
    df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet'))
    results = []
    for series_id, group in tqdm(df.groupby('unique_id')):
        train = group[group['split']=='train'].sort_values('ds')['y'].values
        test = group[group['split']=='test'].sort_values('ds')['y'].values
        
        if len(train) < 10:  
            continue
        fh = ForecastingHorizon(np.arange(1, len(test)+1), is_relative=True)
        preds = {}
        try:
            m = NaiveForecaster(strategy='last')
            m.fit(train)
            preds['naive'] = m.predict(fh)
        except:
            preds['naive'] = np.full(len(test), np.nan)
        try:
            m = NaiveForecaster(strategy='last', sp=7)
            m.fit(train)
            preds['seasonal_naive'] = m.predict(fh)
        except:
            preds['seasonal_naive'] = np.full(len(test), np.nan)
        try:
            m = ThetaForecaster(sp=7)
            m.fit(train)
            preds['theta'] = m.predict(fh)
        except:
            preds['theta'] = np.full(len(test), np.nan)
        try:
            m = AutoETS(auto=True, sp=7)
            m.fit(train)
            preds['ets'] = m.predict(fh)
        except:
            preds['ets'] = np.full(len(test), np.nan)
        for name, pred in preds.items():
            if not np.isnan(pred).any():
                results.append({
                    'series_id': series_id,
                    'model': name,
                    'smape': smape(test, pred)
                })
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(RESULTS_DIR, 'baselines_smape.csv'), index=False)

    print("\nСредние SMAPE:")
    print(pd.DataFrame(results).groupby('model')['smape'].mean().round(2))

if __name__ == '__main__':
    run_baselines()