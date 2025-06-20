import numpy as np, xarray as xr
from windspharm.standard import VectorWind
# Note: windspharm requires a Conda environment for installation.
#       conda install -c conda-forge windspharm

###===== 1. Calculate the non-divergent component of the wind by Helmholtz decomposition

# sample data: wind components (U and V) every six hours during January 2021, from ERA5.
data = xr.open_dataset('data/uv_hourly.nc')

data = data.transpose('latitude','longitude','time')    # required order

data_ndc = data.copy() * np.nan

for dt in data.time.values:
    DailyData = data.sel(time = dt)
    vw = VectorWind(DailyData['u'].values, DailyData['v'].values, gridtype = 'regular')

    data_ndc['u'].loc[:,:,dt], data_ndc['v'].loc[:,:,dt] = vw.nondivergentcomponent()

data_ndc = data_ndc.transpose('time','latitude','longitude')    # return to the original order
# data_ndc.to_netcdf('Repository/data_ndc.nc')  # export data (optional)

###===== 2. Resample to daily data
data_final = data_ndc.resample({'time':'1D'}).mean()
# data_final.to_netcdf('Repository/uv_preprocessed.nc')  # export data