# -*- coding: utf-8 -*-
"""Fast LORO: Ridge + EBM (reduced bins) leave-one-refrigerant-out test."""
import pandas as pd, numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from interpret.glassbox import ExplainableBoostingRegressor

SEED = 42
df = pd.read_excel('boiling_data.xlsx', sheet_name='All_Data', header=1)
df = df.drop_duplicates().reset_index(drop=True)
df = df.drop(columns=['T_sat_C', 'P_sat_Pa'])
df['log_h'] = np.log10(df['h_W_m2K'])
FEATS = ['T_sat_K', 'P_sat_MPa', 'G_kg_m2s', 'q_kW_m2', 'Dh_mm', 'quality']
X = df[FEATS].astype(float); y = df['log_h']

rows = []
for i, ref in enumerate(sorted(df['refrigerant'].unique()), 1):
    m = df['refrigerant'] == ref
    for name, mk in [('Ridge', lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                     ('EBM', lambda: ExplainableBoostingRegressor(random_state=SEED, max_bins=32))]:
        model = mk(); model.fit(X[~m], y[~m])
        r2l = r2_score(y[m], model.predict(X[m]))
        rows.append({'refrigerant': ref, 'model': name, 'n_test': int(m.sum()), 'R2': round(r2l, 3)})
    print(f"[{i}/14] {ref} done", flush=True)   # 每练完一个工质打印一行，能看到进度

loro = pd.DataFrame(rows)
loro.to_csv('LORO_results.csv', index=False)
print("\n", loro.pivot(index='refrigerant', columns='model', values='R2'))