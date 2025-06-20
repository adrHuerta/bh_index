import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr

D_SHP = {'xmin':-74.0,'xmax':-68.0,'ymin':-18.5,'ymax':-12.0}   # Domain in Southern Highlands of Peru (SHP)

###=== Load the PISCO precipitation dataset
# Source (original): Aybar et al 2020. https://iridl.ldeo.columbia.edu/SOURCES/.SENAMHI/.HSR/.PISCO/.Prec/.v2p1/
# Source (copy of original): Llauca, Harold. 2023. “Gridded Hydro-Meteorological Data for Peru.” June 4, 2023. https://hllauca.github.io/posts/2023-06-04-quarto-blogs/.
pisco_pdaily = xr.open_dataset('data/pisco_dpr_v2.1.nc', decode_times = False).rename({'z':'time','variable':'Prec'})['Prec']
pisco_pdaily['time'] = pd.date_range('1981-01-01', '2016-12-31', freq = 'd')

pisco_pdaily = pisco_pdaily.sel(latitude  = slice(D_SHP['ymax'],D_SHP['ymin']),     # filter by domain and time
                                longitude = slice(D_SHP['xmin'],D_SHP['xmax']),
                                time = pisco_pdaily.time.dt.month.isin([11,12,1,2,3,4])).loc['1981-11':'2016-04-30']

###=== Load the PISCO streamflow dataset
# Source: Llauca, H. (2025). The PISCO_HyD_ARNOVIC (v1.0) product, HydroShare, http://www.hydroshare.org/resource/f723d6c762ca45b6936dd9489bc44842
# first, load and filter the comids shapefile in SHP
comids = gpd.read_file('pisco_arnovic_comid.zip').set_index('COMID')
comids_shp = comids.clip_by_rect(D_SHP['xmin'],D_SHP['ymin'],D_SHP['xmax'],D_SHP['ymax'])   # clip comids in SHP
comids_shp = comids_shp[~comids_shp.is_empty & ~comids.order_.isin([1])]    # remove empty geometries and order 1 (headwaters)

# then, load the streamflow dataset and select comids in SHP
pisco_qdaily = xr.open_dataset('PISCO_HyD_ARNOVIC_v1.0.nc', decode_times = True)['qr']
pisco_qdaily = pisco_qdaily.sel(comid = comids_shp.index).to_dataframe()['qr'].unstack()    # convert to DataFrame
pisco_qdaily = pisco_qdaily.loc[pisco_qdaily.index.month.isin([11,12,1,2,3,4])].loc['1981-11':'2020-04-30']     # filter by time

###=== Load BH index and filter by time
BH_index = pd.read_csv('data/BH_index.csv', index_col = 0, parse_dates = True).loc['1981-11':'2020-04-30']    # load the BH index

###=== Calculate the Spearman correlation
from scipy.stats import spearmanr, false_discovery_control

# In the periods NDJFMA and DJF
ref_period = ['1981-11','2016-04']    # reference period for the correlation analysis

### Precipitation
data_xr = pisco_pdaily.sel(time = slice(*ref_period)).copy()    # filter data by reference period
bh_idx = BH_index.loc[slice(*ref_period)].copy()

shape = (2,4,65,60) # PISCO
corr_daily = xr.Dataset(data_vars = {'x_rho':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan), # spearman rho
                                    'x_pval':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan), # spearman p-value
                                    'x_pvalcorr':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan), # p-value adjusted by FDR

                                    'y_rho':(['season','lag','latitude','longitude'], np.zeros(shape = shape) * np.nan),
                                    'y_pval':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan),
                                    'y_pvalcorr':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan),

                                    'z_rho':(['season','lag','latitude','longitude'], np.zeros(shape = shape) * np.nan),
                                    'z_pval':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan),
                                    'z_pvalcorr':(['season','lag','latitude','longitude'],np.zeros(shape = shape) * np.nan)},
                    coords = {'season':['NDJFMA','DJF'], 'lag':[0,1,2,3],'latitude':data_xr.latitude.values,'longitude':data_xr.longitude.values})

for idx in ['x','y','z']:       # Loop through the variables: x (longitude), y (latitude), z (altitude)
    for m,m_ in zip(['NDJFMA','DJF'],[[11,12,1,2,3,4],[12,1,2]]):   # Loop through the seasons
        for lag in [0,1,2,3]:                                       # Loop through the lags
            data   = data_xr.sel(time = data_xr['time'].dt.month.isin(m_))
            indice = bh_idx.shift(-lag)[bh_idx.index.month.isin(m_)].loc[slice(*ref_period), idx] # Add lag
            if (m == 4) & (lag != 0):  indice[indice.index[(indice.index.month == 4) & (indice.index.day.isin(np.arange(30-lag+1,30+1)))]] = np.nan

            corr_daily[f'{idx}_rho'].loc[m,lag,:,:], corr_daily[f'{idx}_pval'].loc[m,lag,:,:] = xr.apply_ufunc(spearmanr, data, indice.values,
                                                                                                               0, 'omit',  # Arg complementarios de spearmanr
                                                                                                               vectorize = True, output_core_dims = [[],[]],
                                                                                                               input_core_dims = [['time'],['time'],[],[]])
            # Applying False Discovery Rate correction
            pval = corr_daily[f'{idx}_pval'].sel(season = m, lag = lag).values.flatten()
            nan_idx = np.isnan(pval)

            pval_adjust = pval.copy() * np.nan
            pval_adjust[~nan_idx] = false_discovery_control(pval[~nan_idx], method='bh')
            corr_daily[f'{idx}_pvalcorr'].loc[m,lag,:,:] = pval_adjust.reshape((shape[2],shape[3]))

# corr_daily.to_netcdf('corr_pdaily.nc')    # Export

### Streamflow
ref_period = ['1981-11','2020-04']

bh_df = BH_index.loc[slice(*ref_period)].copy()
corr_q = gpd.GeoDataFrame(index = comids_shp.index, geometry = comids_shp, crs = 'epsg:4326')

spearman_sig = lambda x,y: spearmanr(x, y, nan_policy='omit')
for idx in ['x','y','z']:
    for m,m_ in zip(['NDJFMA','DJF'],[[11,12,1,2,3,4],[12,1,2]]):
        indice = bh_df[bh_df.index.month.isin(m_)].loc[slice(*ref_period), idx]
        corr_q[[f'{idx}_{m}_rho',f'{idx}_{m}_pval']] = pisco_qdaily.loc[pisco_qdaily.index.month.isin(m_)].loc[slice(*ref_period)].corrwith(indice,method=spearman_sig).T

for col in corr_q.columns[['pval' in col for col in corr_q.columns]]:   # False Discovery Rate
    pval = corr_q[col].values
    nan_idx = np.isnan(pval)

    pval_adjust = pval.copy() * np.nan
    pval_adjust[~nan_idx] = false_discovery_control(pval[~nan_idx], method='bh')
    corr_q[col+'corr'] = pval_adjust

# corr_q.to_file('corr_qdaily.shp.zip', driver='ESRI Shapefile')    # Export