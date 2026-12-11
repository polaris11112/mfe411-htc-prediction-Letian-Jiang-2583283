# -*- coding: utf-8 -*-
"""MFE411TC Coursework: Interpretable ML for micro-channel flow boiling HTC prediction.
Pipeline: audit -> preprocess -> grouped split -> 4 models -> evaluate ->
leakage demo -> parity/residual plots -> EBM/SHAP interpretability -> LORO test.
Random seed fixed at 42 throughout for reproducibility.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import (GroupShuffleSplit, GroupKFold, GridSearchCV,
                                     train_test_split)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from interpret.glassbox import ExplainableBoostingRegressor

SEED = 42
rng = np.random.RandomState(SEED)

# ---------- 1. Load and audit ----------
df = pd.read_excel('boiling_data.xlsx', sheet_name='All_Data', header=1)
n_raw = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"[1] Loaded {n_raw} rows, {len(df)} after removing {n_raw-len(df)} exact duplicates")
print(f"    Missing values: {int(df.isna().sum().sum())}")

# ---------- 2. Preprocess ----------
df = df.drop(columns=['T_sat_C', 'P_sat_Pa'])          # redundant unit-conversion copies
df['log_h'] = np.log10(df['h_W_m2K'])                   # correct right skew (1.64)
print(f"    Skewness of h: {df['h_W_m2K'].skew():.2f} -> "
      f"{df['log_h'].skew():.2f} after log10")

FEATS = ['T_sat_K', 'P_sat_MPa', 'G_kg_m2s', 'q_kW_m2', 'Dh_mm', 'quality']
X_phys = df[FEATS].astype(float)
X_oh = pd.get_dummies(df[['refrigerant'] + FEATS], columns=['refrigerant'], dtype=float)
y_log, y_raw = df['log_h'], df['h_W_m2K']

# ---------- 3. Grouped split (leakage-resistant, by publication source) ----------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, te_idx = next(gss.split(X_phys, y_log, df['source_sheet']))
ytr, yte = y_log.iloc[tr_idx], y_log.iloc[te_idx]
print(f"[3] Grouped split by source: train {len(tr_idx)} / test {len(te_idx)}")

# ---------- 4. Train models ----------
cv = GroupKFold(5).split(X_phys.iloc[tr_idx], ytr, df['source_sheet'].iloc[tr_idx])
models = {}
models['Linear (one-hot)'] = (LinearRegression().fit(X_oh.iloc[tr_idx], ytr),
                              X_oh.iloc[te_idx])
models['Ridge (physical)'] = (make_pipeline(StandardScaler(),
                              Ridge(alpha=1.0, random_state=SEED)).fit(X_phys.iloc[tr_idx], ytr),
                              X_phys.iloc[te_idx])
xgb = GridSearchCV(XGBRegressor(random_state=SEED, tree_method='hist'),
                   {'n_estimators': [300, 600], 'max_depth': [4, 6],
                    'learning_rate': [0.05, 0.1], 'subsample': [0.8],
                    'reg_lambda': [1.0]},
                   cv=cv, scoring='r2', n_jobs=1)
xgb.fit(X_phys.iloc[tr_idx], ytr)
models['XGBoost'] = (xgb.best_estimator_, X_phys.iloc[te_idx])
print(f"[4] XGBoost best params: {xgb.best_params_}, CV R2 = {xgb.best_score_:.3f}")

ebm = ExplainableBoostingRegressor(random_state=SEED)
ebm.fit(X_phys.iloc[tr_idx], ytr)
models['EBM'] = (ebm, X_phys.iloc[te_idx])

mlp = make_pipeline(StandardScaler(),
                    MLPRegressor(hidden_layer_sizes=(128, 64), learning_rate_init=0.001,
                                 alpha=0.01, max_iter=800, early_stopping=True,
                                 n_iter_no_change=30, random_state=SEED))
mlp.fit(X_phys.iloc[tr_idx], ytr)
models['MLP'] = (mlp, X_phys.iloc[te_idx])
print("    MLP trained.")

# ---------- 5. Evaluate -> Table 2 ----------
def metrics_of(m, Xt):
    p = m.predict(Xt)
    pr, tr_ = 10**p, 10**yte.values
    return [r2_score(yte, p), mean_squared_error(yte, p)**0.5,
            mean_absolute_error(yte, p), r2_score(tr_, pr),
            mean_squared_error(tr_, pr)**0.5, mean_absolute_error(tr_, pr),
            np.mean(np.abs(pr - tr_) / tr_) * 100]

table2 = pd.DataFrame({k: metrics_of(m, Xt) for k, (m, Xt) in models.items()},
                      index=['R2_log', 'RMSE_log', 'MAE_log',
                             'R2', 'RMSE', 'MAE', 'MAPE%']).T.round(4)
print("\n[5] === Table 2: test-set performance (grouped split) ===")
print(table2)
table2.to_csv('Table2_model_comparison.csv')

# ---------- 6. Leakage demonstration (random split control) ----------
Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(X_phys, y_log, test_size=0.2,
                                              random_state=SEED)
xgb_r = XGBRegressor(random_state=SEED, tree_method='hist', **xgb.best_params_)
xgb_r.fit(Xtr_r, ytr_r)
print(f"\n[6] Leakage demo, XGBoost R2: grouped split = "
      f"{r2_score(yte, xgb.best_estimator_.predict(X_phys.iloc[te_idx])):.3f} "
      f"vs random split = {xgb_r.score(Xte_r, yte_r):.3f}")

# ---------- 7. Figure 2: parity plots ----------
order = ['Linear (one-hot)', 'Ridge (physical)', 'XGBoost', 'EBM', 'MLP']
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, name in zip(axes.flat, order):
    m, Xt = models[name]
    t, p = 10**yte.values, 10**m.predict(Xt)
    ax.scatter(t, p, s=3, alpha=0.3)
    lim = [min(t.min(), p.min()), max(t.max(), p.max())]
    ax.plot(lim, lim, 'k-', lw=1)
    ax.plot(lim, [v*0.7 for v in lim], 'r--', lw=0.8)
    ax.plot(lim, [v/0.7 for v in lim], 'r--', lw=0.8)
    ax.set_title(f"{name}\n$R^2$={r2_score(t, p):.3f}", fontsize=10)
    ax.set_xlabel('Measured h [W/(m2K)]'); ax.set_ylabel('Predicted h')
axes.flat[-1].axis('off')
plt.tight_layout(); plt.savefig('Fig2_parity.png', dpi=300)
print("[7] Fig2_parity.png saved")

# ---------- 8. Figure 3: residuals (EBM vs XGBoost) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, name in zip(axes, ['EBM', 'XGBoost']):
    m, Xt = models[name]
    res = m.predict(Xt) - yte.values
    ax.scatter(10**yte.values, res, s=3, alpha=0.3)
    ax.axhline(0, color='k', lw=1)
    ax.set_xscale('log'); ax.set_title(f'Residuals vs measured h ({name})')
    ax.set_xlabel('Measured h'); ax.set_ylabel('Residual (log10 scale)')
plt.tight_layout(); plt.savefig('Fig3_residuals.png', dpi=300)
print("[8] Fig3_residuals.png saved")

# ---------- 9. Figure 4: EBM global explanations ----------
try:
    from interpret import show
    show(ebm.explain_global())   # opens interactive dashboard; screenshot the plots
    print("[9] EBM dashboard opened in browser - screenshot feature effects")
except Exception as e:
    print(f"[9] EBM dashboard failed ({e}); use ebm.explain_global() manually")

# ---------- 10. Figure 5: SHAP (XGBoost) ----------
try:
    import shap
    explainer = shap.TreeExplainer(xgb.best_estimator_)
    sv = explainer.shap_values(X_phys.iloc[te_idx].sample(2000, random_state=SEED))
    plt.figure()
    shap.summary_plot(sv, X_phys.iloc[te_idx].sample(2000, random_state=SEED),
                      show=False)
    plt.tight_layout(); plt.savefig('Fig5_shap.png', dpi=300)
    print("[10] Fig5_shap.png saved")
except Exception as e:
    print(f"[10] SHAP failed ({e})")

# ---------- 11. LORO: leave-one-refrigerant-out generalisation ----------
print("\n[11] Running LORO (this is the slow part, ~10-20 min)...")
rows = []
for ref in sorted(df['refrigerant'].unique()):
    te_m = df['refrigerant'] == ref
    Xtr_l, Xte_l = X_phys[~te_m], X_phys[te_m]
    ytr_l, yte_l = y_log[~te_m], y_log[te_m]
    for name, maker in [('Ridge', lambda: make_pipeline(StandardScaler(),
                        Ridge(alpha=1.0, random_state=SEED))),
                        ('EBM', lambda: ExplainableBoostingRegressor(random_state=SEED))]:
        mk = maker(); mk.fit(Xtr_l, ytr_l)
        r2l = r2_score(yte_l, mk.predict(Xte_l))
        rows.append({'refrigerant': ref, 'model': name,
                     'n_test': int(te_m.sum()), 'R2': round(r2l, 3)})
loro = pd.DataFrame(rows)
loro.to_csv('LORO_results.csv', index=False)
print(loro.pivot(index='refrigerant', columns='model', values='R2'))
print("\nAll done. Check Table2_model_comparison.csv, Fig2/3/5, LORO_results.csv")