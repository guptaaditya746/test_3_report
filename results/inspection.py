
import numpy as np
import joblib

query = np.load('tmp/query.npy')
model = joblib.load('data/model.joblib')
threshold = 1.3885

print(f'Query shape: {query.shape}')
print(f'Query score: {model.decision_function([query])[0]}')
print(f'Query value range: [{query.min()}, {query.max()}]')
print(f'query : {query}')

cfs = np.load('tmp/cfs_out.npy')
cf_scores = model.decision_function(cfs)
print(f'CF scores: {cf_scores}')
print(f'Any below threshold? {any(cf_scores < threshold)}')
print(f'CFs shape: {cfs.shape}')
for i, cf in enumerate(cfs):
    print(f'CF {i} value range: [{cf.min()}, {cf.max()}]')
print(f'Number of CFs below threshold: {np.sum(cf_scores < threshold)} out of {len(cf_scores)}')
print(f'CFs below threshold indices: {np.where(cf_scores < threshold)[0]}')
print(f'CFs above threshold indices: {np.where(cf_scores >= threshold)[0]}')
print(f'CFs mean score: {np.mean(cf_scores)}')
print(f'CFs min score: {np.min(cf_scores)}')
print(f'CFs max score: {np.max(cf_scores)}')
scaler = joblib.load('data/scaler.joblib')
cfs_scaled = scaler.transform(cfs)
print(f'Scaled CFs value range: [{cfs_scaled.min()}, {cfs_scaled.max()}]')  
query_scaled = scaler.transform([query])
print(f'Scaled Query value range: [{query_scaled.min()}, {query_scaled.max()}]')
print(f'cfs_scaled : {cfs_scaled}')
print(f'query_scaled : {query_scaled}')
