import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

N_SERIES = 200     
HORIZON = 14 
FREQ = 'D'      

LAGS = [1, 2, 3, 7, 14, 21, 28]

N_CLUSTERS_RANGE = range(2, 11) 
N_CLUSTERS = 5           

CATBOOST_PARAMS = {
    'iterations': 1000,
    'learning_rate': 0.1,
    'depth': 8,
    'verbose': False,
    'random_seed': 42
}