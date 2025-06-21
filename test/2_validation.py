import numpy as np
import pandas as pd

idx = pd.read_excel('data/BH_validation.xlsx', sheet_name = 'Final', index_col = [0], parse_dates = True).round(2)
idx = idx.drop(['ENSO_drought'], axis = 1).astype(np.float32)

idx_detect = idx.where(idx.isna(), 1).fillna(0)[['x_GK2018','x_S2021','x_P2019r','x_P2019s','x_BHindex','x']].copy()

## Cuantitative validation
idx_x = idx[['x_GK2018','x_S2021','x_P2019r','x_P2019s','x_BHindex']]; error_x = idx_x - idx['x'].values.reshape(-1,1)
idx_y = idx[['y_GK2018','y_S2021','y_P2019r','y_P2019s','y_BHindex']]; error_y = idx_y - idx['y'].values.reshape(-1,1)

metric = pd.DataFrame(index = ['GK2018','S2021','P2019r','P2019s','BHindex'])
metric['mae_x'] = error_x.abs().mean().values; metric['bias_x'] = error_x.mean().values; metric['rho_x'] = idx_x.corrwith(idx['x'], method='spearman').values
metric['mae_y'] = error_y.abs().mean().values; metric['bias_y'] = error_y.mean().values; metric['rho_y'] = idx_y.corrwith(idx['y'], method='spearman').values

print('Metrics:')
print(metric.round(2), '\n')

"""
         mae_x  bias_x  rho_x  mae_y  bias_y  rho_y
GK2018    5.30    1.89   0.48   2.28    0.42   0.84
S2021     8.96    4.02  -0.14   3.57    2.45   0.51
P2019r    5.56    1.61   0.40   2.39    0.23   0.80
P2019s    2.63    1.12   0.70   0.98   -0.14   0.89
BHindex   1.28   -0.03   0.90   0.49    0.15   0.97
"""

## Categorical validation
from sklearn.metrics import matthews_corrcoef
print('Matthews correlation coefficient:')
print('x_GK2018:\t',    np.round( matthews_corrcoef(idx_detect.x, idx_detect.x_GK2018), 2) )
print('x_S2021:\t',     np.round( matthews_corrcoef(idx_detect.x, idx_detect.x_S2021), 2) )
print('x_P2019r:\t',    np.round( matthews_corrcoef(idx_detect.x, idx_detect.x_P2019r), 2) )
print('x_P2019s:\t',    np.round( matthews_corrcoef(idx_detect.x, idx_detect.x_P2019s), 2) )
print('x_BHindex:\t',   np.round( matthews_corrcoef(idx_detect.x, idx_detect.x_BHindex), 2),'\n')
""" Best metrics
Matthews Correlation Coeficient:
x_GK2018:        0.0
x_S2021:         0.09
x_P2019r:        -0.04
x_P2019s:        0.14
x_BHindex:       0.51
"""

from sklearn.metrics import f1_score
print('F1 Score:')
print('x_GK2018:\t',    np.round( f1_score(idx_detect.x, idx_detect.x_GK2018,   pos_label = 0), 2) )
print('x_S2021:\t',     np.round( f1_score(idx_detect.x, idx_detect.x_S2021,    pos_label = 0), 2) )
print('x_P2019r:\t',    np.round( f1_score(idx_detect.x, idx_detect.x_P2019r,   pos_label = 0), 2) )
print('x_P2019s:\t',    np.round( f1_score(idx_detect.x, idx_detect.x_P2019s,   pos_label = 0), 2) )
print('x_BHindex:\t',   np.round( f1_score(idx_detect.x, idx_detect.x_BHindex,  pos_label = 0), 2),'\n')
"""
F1 Score:
x_GK2018:        0.0
x_S2021:         0.17
x_P2019r:        0.03
x_P2019s:        0.18
x_BHindex:       0.52 
"""

from sklearn.metrics import balanced_accuracy_score
print('Balanced accuracy score:')
print('x_GK2018:\t',    np.round( balanced_accuracy_score(idx_detect.x, idx_detect.x_GK2018, adjusted=False), 2) )
print('x_S2021:\t',     np.round( balanced_accuracy_score(idx_detect.x, idx_detect.x_S2021,  adjusted=False), 2) )
print('x_P2019r:\t',    np.round( balanced_accuracy_score(idx_detect.x, idx_detect.x_P2019r, adjusted=False), 2) )
print('x_P2019s:\t',    np.round( balanced_accuracy_score(idx_detect.x, idx_detect.x_P2019s, adjusted=False), 2) )
print('x_BHindex:\t',   np.round( balanced_accuracy_score(idx_detect.x, idx_detect.x_BHindex,adjusted=False), 2),'\n')

"""
Balanced accuracy score:
x_GK2018:        0.5
x_S2021:         0.58
x_P2019r:        0.48
x_P2019s:        0.62
x_BHindex:       0.7
"""
