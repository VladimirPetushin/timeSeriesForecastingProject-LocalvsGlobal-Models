import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

from config import DATA_PROCESSED_DIR, RESULTS_DIR, N_CLUSTERS_RANGE, N_CLUSTERS

def extract_features(series_values):
    if len(series_values) == 0:
        return None
    features = {}
    features['length'] = len(series_values)
    features['mean'] = np.mean(series_values)
    features['std'] = np.std(series_values)
    features['min'] = np.min(series_values)
    features['max'] = np.max(series_values)
    features['cv'] = features['std'] / (features['mean'] + 1e-8)
    
    if len(series_values) > 1:
        features['acf1'] = np.corrcoef(series_values[:-1], series_values[1:])[0, 1]
    else:
        features['acf1'] = 0
    
    t = np.arange(len(series_values))
    if len(series_values) > 1:
        slope = np.polyfit(t, series_values, 1)[0]
        features['trend'] = slope
    else:
        features['trend'] = 0
    
    return features

def run_clustering():
    df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, 'm4_daily.parquet'))
    series_data = {}
    for sid, group in df.groupby('unique_id'):
        series_data[sid] = group.sort_values('ds')['y'].values
    
    features_list = []
    ids = []
    for sid, values in series_data.items():
        feat = extract_features(values)
        if feat is not None:
            features_list.append([
                feat['length'], feat['mean'], feat['std'],
                feat['min'], feat['max'], feat['cv'],
                feat['acf1'], feat['trend']
            ])
            ids.append(sid)
    features = np.array(features_list)
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
# поиск оптимального числа кластеров
    K_range = N_CLUSTERS_RANGE if N_CLUSTERS_RANGE is not None else range(2, 11)
    inertias = []
    sil_scores = []
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(features_scaled)
        inertias.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(features_scaled, kmeans.labels_))
    
    # Выбор k
    best_k = K_range[np.argmax(sil_scores)]
    final_k = N_CLUSTERS if N_CLUSTERS else best_k
    print(f"используем {final_k} кластеров.")
    
    kmeans = KMeans(n_clusters=final_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features_scaled)
    
    cluster_df = pd.DataFrame({'series_id': ids, 'cluster': labels})
    cluster_df.to_csv(os.path.join(RESULTS_DIR, 'clusters.csv'), index=False)
    
    np.save(os.path.join(RESULTS_DIR, 'features_scaled.npy'), features_scaled)
    np.save(os.path.join(RESULTS_DIR, 'feature_names.npy'), np.array(['length','mean','std','min','max','cv','acf1','trend']))
    
    return cluster_df, features_scaled, labels

if __name__ == '__main__':
    run_clustering()