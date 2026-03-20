import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import DATA_PROCESSED_DIR, RESULTS_DIR, HORIZON

WINDOW = 14
HIDDEN_SIZE = 32
NUM_LAYERS = 2
EPOCHS = 100
LR = 0.001
BATCH_SIZE = 32
USE_CALENDAR = True   

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def add_calendar_features(df):
    df['dayofweek'] = df['ds'].dt.dayofweek
    df['month'] = df['ds'].dt.month
    df['dayofyear'] = df['ds'].dt.dayofyear
    return df

def create_sequences_multi(values, calendar, window, horizon):
    X, y = [], []
    input_size = 1 + (calendar.shape[1] if calendar is not None else 0)
    for i in range(len(values) - window - horizon + 1):
        seq = []
        for t in range(i, i+window):
            row = [values[t]]
            if calendar is not None:
                row.extend(calendar[t])
            seq.append(row)
        X.append(seq)
        y.append(values[i+window:i+window+horizon])
    return np.array(X), np.array(y)

class LSTMWithCalendar(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, horizon)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def smape(y_true, y_pred):
    eps = 1e-8
    return 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + eps))

def main():
    df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet'))
    df = add_calendar_features(df)
    
    train_df = df[df.split == 'train'].sort_values(['unique_id','ds'])
    test_df = df[df.split == 'test'].sort_values(['unique_id','ds'])
    
    all_series = train_df['unique_id'].unique()
    
    results = []
    
    for sid in tqdm(all_series):
        series_train = train_df[train_df.unique_id == sid].sort_values('ds')
        if len(series_train) < WINDOW + HORIZON:
            continue
        
        scaler = StandardScaler()
        values = series_train['y'].values
        values_scaled = scaler.fit_transform(values.reshape(-1,1)).flatten()
        
        if USE_CALENDAR:
            calendar = series_train[['dayofweek','month','dayofyear']].values.astype(np.float32)
            cal_scaler = StandardScaler()
            calendar_scaled = cal_scaler.fit_transform(calendar)
        else:
            calendar_scaled = None
        
        X, y = create_sequences_multi(values_scaled, calendar_scaled, WINDOW, HORIZON)
        if len(X) == 0:
            continue
        
        X_t = torch.FloatTensor(X).to(device)
        y_t = torch.FloatTensor(y).to(device)
        
        input_size = X.shape[2]
        model = LSTMWithCalendar(input_size, HIDDEN_SIZE, NUM_LAYERS, HORIZON).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        criterion = nn.MSELoss()
        
        model.train()
        for epoch in range(EPOCHS):
            optimizer.zero_grad()
            pred = model(X_t)
            loss = criterion(pred, y_t)
            loss.backward()
            optimizer.step()
        
        series_test = test_df[test_df.unique_id == sid].sort_values('ds')
        if len(series_test) != HORIZON:
            continue
        
        last_window = values_scaled[-WINDOW:].reshape(1, WINDOW, 1)
        if USE_CALENDAR:
            last_cal = calendar_scaled[-WINDOW:]
            seq = []
            for t in range(WINDOW):
                row = [last_window[0,t,0]]
                row.extend(last_cal[t])
                seq.append(row)
            X_test = np.array([seq])
        else:
            X_test = last_window
        
        X_test_t = torch.FloatTensor(X_test).to(device)
        model.eval()
        with torch.no_grad():
            pred_scaled = model(X_test_t).cpu().numpy()[0]
        pred = scaler.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
        true = series_test['y'].values
        smape_val = smape(true, pred)
        results.append({'series_id': sid, 'model': 'local_lstm', 'smape': smape_val})
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'lstm_local_results.csv'), index=False)
    mean_local = results_df['smape'].mean()
    
    clusters = pd.read_csv(os.path.join(RESULTS_DIR, 'clusters.csv'))
    results_df = results_df.merge(clusters, left_on='series_id', right_on='series_id')
    local_by_cluster = results_df.groupby('cluster')['smape'].mean().round(2)
    print(local_by_cluster)

if __name__ == '__main__':
    main()