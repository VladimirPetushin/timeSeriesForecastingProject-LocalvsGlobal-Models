import pandas as pd
import numpy as np
import os
from config import DATA_RAW_DIR, DATA_PROCESSED_DIR, N_SERIES, FREQ, HORIZON
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def parse_tsf_file(filepath):
    series_list = []
    series_names = []
    
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    
    lines = None
    used_encoding = None
    for enc in encodings:
        try:
            with open(filepath, 'r', encoding=enc) as f:
                lines = f.readlines()
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    data_start = None
    for i, line in enumerate(lines):
        if line.strip().startswith('@data'):
            data_start = i + 1
            break
    
    if data_start is None:
        for i, line in enumerate(lines):
            if not line.startswith('@'):
                data_start = i
                break
    
    if data_start is None:
        data_start = 0  
    
    for line in lines[data_start:]:
        line = line.strip()
        if not line:
            continue
        
        if ':' in line:
            parts = line.split(':', 1)
            name = parts[0].strip()
            rest = parts[1].strip()
            
            items = rest.split(',')
            values = []
            for item in items:
                item = item.strip()
                if not item:
                    continue
                last_colon = item.rfind(':')
                if last_colon != -1:
                    val_str = item[last_colon+1:].strip()
                else:
                    val_str = item 
            
            if values:
                series_names.append(name)
                series_list.append(values)
        else:
            values = []
            for x in line.split(','):
                x = x.strip()
            if values:
                series_names.append(f"series_{len(series_names)}")
                series_list.append(values)
    
    return series_names, series_list

def load_m4_daily():
    tsf_path = os.path.join(DATA_RAW_DIR, 'm4_daily_dataset.tsf')
    series_names, series_values = parse_tsf_file(tsf_path)
    
    series_names = series_names[:N_SERIES]
    series_values = series_values[:N_SERIES]
    
    df_list = []
    for idx, (name, values) in enumerate(zip(series_names, series_values)):
        
        train_values = values[:-HORIZON]
        test_values = values[-HORIZON:]
        
        dates_train = pd.date_range(start='2000-01-01', periods=len(train_values), freq=FREQ)
        dates_test = pd.date_range(start=dates_train[-1] + pd.Timedelta(days=1), periods=len(test_values), freq=FREQ)
        
        df_train = pd.DataFrame({
            'unique_id': name,
            'ds': dates_train,
            'y': train_values,
            'split': 'train'
        })
        df_test = pd.DataFrame({
            'unique_id': name,
            'ds': dates_test,
            'y': test_values,
            'split': 'test'
        })
        
        df_series = pd.concat([df_train, df_test], ignore_index=True)
        df_list.append(df_series)
    
    df_all = pd.concat(df_list, ignore_index=True)
    
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    output_path = os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet')
    df_all.to_parquet(output_path)
    return df_all

if __name__ == '__main__':
    load_m4_daily()