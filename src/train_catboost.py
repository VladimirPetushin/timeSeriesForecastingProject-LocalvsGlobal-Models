import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import DATA_PROCESSED_DIR, RESULTS_DIR, CATBOOST_PARAMS, LAGS, HORIZON

def smape(y_true, y_pred):
    eps = 1e-8
    return 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + eps))

def add_calendar_features(df):
    df['dayofweek'] = df['ds'].dt.dayofweek
    df['month'] = df['ds'].dt.month
    df['dayofyear'] = df['ds'].dt.dayofyear
    return df

def create_windows(series_df, horizon, lags):
    values = series_df['y'].values
    X_list = []
    y_list = []
    start_idx = max(lags)
    for i in range(start_idx, len(values) - horizon):
        row_feat = {}
        for lag in lags:
            row_feat[f'lag_{lag}'] = values[i - lag]
        row_feat['dayofweek'] = series_df.iloc[i]['dayofweek']
        row_feat['month'] = series_df.iloc[i]['month']
        row_feat['dayofyear'] = series_df.iloc[i]['dayofyear']
        target = values[i+1 : i+1+horizon]
        if len(target) == horizon:
            X_list.append(row_feat)
            y_list.append(target)
    X_df = pd.DataFrame(X_list)
    y_arr = np.array(y_list)
    return X_df, y_arr

def prepare_all_windows(df, series_ids, horizon, lags):
    X_all = []
    y_all = []
    for sid in tqdm(series_ids, desc="Подготовка окон"):
        series = df[df['unique_id'] == sid].sort_values('ds')
        if len(series) < horizon + max(lags):
            continue
        X, y = create_windows(series, horizon, lags)
        X['series_id'] = sid
        X_all.append(X)
        y_all.append(y)
    X_all = pd.concat(X_all, ignore_index=True)
    y_all = np.vstack(y_all)
    return X_all, y_all

def train_and_evaluate():
    df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet'))
    df = add_calendar_features(df)
    clusters = pd.read_csv(os.path.join(RESULTS_DIR, 'clusters.csv'))
    df = df.merge(clusters, left_on='unique_id', right_on='series_id')
    df = df[df['cluster'] != 2].copy()
    
    train_df = df[df['split'] == 'train'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    all_series = train_df['unique_id'].unique()
    results = []
    
# локальные модели
    for sid in tqdm(all_series):
        series = train_df[train_df['unique_id'] == sid].sort_values('ds')
        if len(series) < HORIZON + max(LAGS):
            continue
        X_train, y_train = create_windows(series, HORIZON, LAGS)
        if len(X_train) == 0:
            continue
        X_train = X_train.fillna(0)
        model = CatBoostRegressor(**CATBOOST_PARAMS, loss_function='MultiRMSE')
        model.fit(X_train, y_train, verbose=False)
        
        test_series = test_df[test_df['unique_id'] == sid].sort_values('ds')
        if len(test_series) != HORIZON:
            continue
        train_values = series['y'].values
        last_idx = len(train_values) - 1
        feat = {}
        for lag in LAGS:
            if last_idx >= lag - 1: 
                feat[f'lag_{lag}'] = train_values[last_idx - (lag - 1)]
            else:
                feat[f'lag_{lag}'] = 0
        first_test = test_series.iloc[0]
        feat['dayofweek'] = first_test['dayofweek']
        feat['month'] = first_test['month']
        feat['dayofyear'] = first_test['dayofyear']
        X_test = pd.DataFrame([feat]).fillna(0)
        pred = model.predict(X_test)[0]
        true = test_series['y'].values
        smape_val = smape(true, pred)
        results.append({'series_id': sid, 'model': 'local', 'smape': smape_val})
    
    # глобальная модель
    X_global, y_global = prepare_all_windows(train_df, all_series, HORIZON, LAGS)
    X_global = X_global.fillna(0)
    model_global = CatBoostRegressor(**CATBOOST_PARAMS, loss_function='MultiRMSE')
    model_global.fit(X_global, y_global, cat_features=['series_id'], verbose=False)
    
    for sid in tqdm(all_series, desc="Глобальная модель"):
        test_series = test_df[test_df['unique_id'] == sid].sort_values('ds')
        if len(test_series) != HORIZON:
            continue
        train_series = train_df[train_df['unique_id'] == sid].sort_values('ds')
        if len(train_series) < max(LAGS):
            continue
        train_values = train_series['y'].values
        last_idx = len(train_values) - 1
        feat = {}
        for lag in LAGS:
            if last_idx >= lag - 1:
                feat[f'lag_{lag}'] = train_values[last_idx - (lag - 1)]
            else:
                feat[f'lag_{lag}'] = 0
        first_test = test_series.iloc[0]
        feat['dayofweek'] = first_test['dayofweek']
        feat['month'] = first_test['month']
        feat['dayofyear'] = first_test['dayofyear']
        feat['series_id'] = sid
        X_test = pd.DataFrame([feat]).fillna(0)
        pred = model_global.predict(X_test)[0]
        true = test_series['y'].values
        smape_val = smape(true, pred)
        results.append({'series_id': sid, 'model': 'global', 'smape': smape_val})
    
    # 4 кластерные модели
    for cluster_id in sorted(train_df['cluster'].unique()):
        series_in_cluster = train_df[train_df['cluster'] == cluster_id]['unique_id'].unique()
        if len(series_in_cluster) == 0:
            continue
        X_cluster, y_cluster = prepare_all_windows(train_df, series_in_cluster, HORIZON, LAGS)
        if len(X_cluster) == 0:
            continue
        X_cluster = X_cluster.fillna(0)
        model_cluster = CatBoostRegressor(**CATBOOST_PARAMS, loss_function='MultiRMSE')
        model_cluster.fit(X_cluster, y_cluster, cat_features=['series_id'], verbose=False)
        
        for sid in series_in_cluster:
            test_series = test_df[test_df['unique_id'] == sid].sort_values('ds')
            if len(test_series) != HORIZON:
                continue
            train_series = train_df[train_df['unique_id'] == sid].sort_values('ds')
            if len(train_series) < max(LAGS):
                continue
            train_values = train_series['y'].values
            last_idx = len(train_values) - 1
            feat = {}
            for lag in LAGS:
                if last_idx >= lag - 1:
                    feat[f'lag_{lag}'] = train_values[last_idx - (lag - 1)]
                else:
                    feat[f'lag_{lag}'] = 0
            first_test = test_series.iloc[0]
            feat['dayofweek'] = first_test['dayofweek']
            feat['month'] = first_test['month']
            feat['dayofyear'] = first_test['dayofyear']
            feat['series_id'] = sid
            X_test = pd.DataFrame([feat]).fillna(0)
            pred = model_cluster.predict(X_test)[0]
            true = test_series['y'].values
            smape_val = smape(true, pred)
            results.append({'series_id': sid, 'model': f'cluster_{cluster_id}', 'smape': smape_val})
    
    results_df = pd.DataFrame(results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'catboost_mimo_results_no_cluster2.csv'), index=False)
    means = results_df.groupby('model')['smape'].mean().round(2)
    print("средние SMAPE CatBoost MIMO:")
    print(means)
    summary = results_df.groupby('model').agg(mean_smape=('smape','mean'), count=('smape','count')).round(2)
    summary.to_csv(os.path.join(RESULTS_DIR, 'catboost_mimo_summary_no_cluster2.csv'))
    
    return results_df

if __name__ == '__main__':
    train_and_evaluate()