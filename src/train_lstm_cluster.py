import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import DATA_PROCESSED_DIR, RESULTS_DIR, HORIZON

WINDOW = 14 
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 256
EPOCHS = 100
LR = 0.001
PATIENCE = 15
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

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMWithCalendar(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, horizon)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def smape(y_true, y_pred):
    eps = 1e-8
    return 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + eps))

def train_model(X_train, y_train, X_val, y_val):
    input_size = X_train.shape[2]
    model = LSTMWithCalendar(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, HORIZON).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                pred = model(Xb)
                loss = criterion(pred, yb)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, train loss: {train_loss:.4f}, val loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
    
    model.load_state_dict(best_model_state)
    return model

def prepare_cluster_data(train_df, series_ids):
    X_all, y_all = [], []
    scalers = {}
    cal_scalers = {}
    for sid in series_ids:
        series = train_df[train_df.unique_id == sid].sort_values('ds')
        if len(series) < WINDOW + HORIZON:
            continue
        values = series['y'].values
        scaler = StandardScaler()
        values_scaled = scaler.fit_transform(values.reshape(-1,1)).flatten()
        scalers[sid] = scaler
        
        if USE_CALENDAR:
            calendar = series[['dayofweek','month','dayofyear']].values.astype(np.float32)
            cal_scaler = StandardScaler()
            calendar_scaled = cal_scaler.fit_transform(calendar)
            cal_scalers[sid] = cal_scaler
        else:
            calendar_scaled = None
        
        X, y = create_sequences_multi(values_scaled, calendar_scaled, WINDOW, HORIZON)
        if len(X) == 0:
            continue
        X_all.append(X)
        y_all.append(y)
    
    if not X_all:
        return None, None, None, None
    X_all = np.vstack(X_all)
    y_all = np.vstack(y_all)
    return X_all, y_all, scalers, cal_scalers

def main():
    df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet'))
    clusters = pd.read_csv(os.path.join(RESULTS_DIR, 'clusters.csv'))
    df = df.merge(clusters, left_on='unique_id', right_on='series_id')
    df = add_calendar_features(df)
    
    train_df = df[df.split == 'train'].sort_values(['unique_id','ds'])
    test_df = df[df.split == 'test'].sort_values(['unique_id','ds'])
    
    all_results = []
    
    for cluster in sorted(train_df.cluster.unique()):
        series_ids = train_df[train_df.cluster == cluster].unique_id.unique()
        
        X_all, y_all, scalers, cal_scalers = prepare_cluster_data(train_df, series_ids)

        
        n_val = int(0.2 * len(X_all))
        indices = np.random.permutation(len(X_all))
        train_idx, val_idx = indices[n_val:], indices[:n_val]
        X_train, X_val = X_all[train_idx], X_all[val_idx]
        y_train, y_val = y_all[train_idx], y_all[val_idx]
        
        model = train_model(X_train, y_train, X_val, y_val)
        
        for sid in series_ids:
            if sid not in scalers:
                continue
            series_train = train_df[train_df.unique_id == sid].sort_values('ds')
            values = series_train['y'].values
            scaler = scalers[sid]
            values_scaled = scaler.transform(values.reshape(-1,1)).flatten()
            last_window = values_scaled[-WINDOW:].reshape(1, WINDOW, 1)
            
            if USE_CALENDAR:
                calendar = series_train[['dayofweek','month','dayofyear']].values.astype(np.float32)
                cal_scaler = cal_scalers[sid]
                calendar_scaled = cal_scaler.transform(calendar)
                last_calendar = calendar_scaled[-WINDOW:]
                seq = []
                for t in range(WINDOW):
                    row = [last_window[0,t,0]]
                    row.extend(last_calendar[t])
                    seq.append(row)
                X_test = np.array([seq])
            else:
                X_test = last_window
            
            with torch.no_grad():
                pred_scaled = model(torch.FloatTensor(X_test).to(device)).cpu().numpy()[0]
            pred = scaler.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
            true = test_df[test_df.unique_id == sid].sort_values('ds')['y'].values
            if len(true) == HORIZON:
                smape_val = smape(true, pred)
                all_results.append({'series_id': sid, 'model': f'cluster_{cluster}', 'smape': smape_val})
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'lstm_full_results.csv'), index=False)
    means = results_df.groupby('model')['smape'].mean().round(2)
    print(means)

if __name__ == '__main__':
    main()