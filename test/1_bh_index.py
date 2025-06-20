import numpy as np
import pandas as pd
import xarray as xr

exec(open("src/bh_index.py").read())

###===== 0. Load the data
# BH_ClimaPosition.txt: BH position (latitude, longitude) in the monthly climatology of the non-divergent component of the wind at 200 hPa
BH_clim = pd.read_csv('data/BH_ClimaPosition.txt', sep='\t', header=0, index_col=0)

# uv_daily.nc: Daily data with non-divergent components of the wind at 200 hPa
daily_data = xr.open_dataset('data/uv_ndc_daily.nc')  # November 2020 to April 2021

###===== 1. Identify the BH position in the monthly data
monthly_data = daily_data.resample(time='1MS').mean() # resample to monthly data

# Identify Closed Anticyclonic Circulation (CAC) in the monthly data
monthly_cac = identify_CAC(monthly_data, var_names={'zonal':'u', 'meridional':'v'}) 

# Convert the xarray.DataArray to a DataFrame, where the CAC is identified as 1
monthly_cac_df = monthly_cac.where(monthly_cac == 1, drop = True).to_dataframe(name = 'CAC').dropna()

# Return the latitude and longitude of the CAC most nearest to the BH position for each month
BH_monthly = distance_to_climatology(monthly_cac_df, BH_clim).reset_index().sort_values('d_clim').groupby('time').first()
# BH_monthly.to_csv('data/BH_monthly.txt', sep='\t')  # Export (optional)

###===== 2. Identify the BH position in the daily data

BH_monthly.index = BH_monthly.index + pd.Timedelta(14, 'd')   # Adjust the index to the middle of the month

# Identify CAC in the daily data
daily_cac = identify_CAC(daily_data, var_names={'zonal':'u', 'meridional':'v'}) 

# Convert the xarray.DataArray to a DataFrame, where the CAC is identified as 1
daily_cac_df = daily_cac.where(daily_cac == 1, drop = True).to_dataframe(name = 'CAC').dropna()

# Interpolating the monthly position to daily scale using Mean Preserving Interpolation (Ruiz-Arias, 2022)
# pip install git+https://github.com/jararias/mpsplines.git
from mpsplines import MeanPreservingInterpolation as MPI

BH_month2day = BH_monthly.copy()  # Create a copy of the monthly DataFrame to interpolate to daily scale
BH_month2day.loc[pd.Timestamp('2020-11-01')] = BH_month2day.loc['2020-11-15']   # Set the first day of November to the middle value of the monthly data
BH_month2day.loc[pd.Timestamp('2021-04-30')] = BH_month2day.loc['2021-04-15']   # and the last day of April to the middle value of the monthly data
BH_month2day = BH_month2day.sort_index().copy() * -1                            # To simplify the calculation, reverse the sign of the BH position.

monthly_reference = pd.DataFrame(index = pd.date_range('2020-11-01','2021-04-30', freq = 'd'), 
                                 columns = ['longitude','latitude'])    # # Create a DataFrame to store the interpolated values

xi = BH_month2day.index                         # Get the index of the monthly DataFrame
x = pd.date_range(xi[0], xi[-1], freq = 'd')    # Create a daily date range for interpolation
for var in ['longitude', 'latitude']:
    yi = BH_month2day[var].values

    mpi = MPI(yi = yi, xi = xi, periodic = False, min_val = 0.0)

    monthly_reference[var] = -mpi(x)

# Estimate the BH daily position by identifying the closest CAC to the interpolated monthly reference and the previous day's position.
BH_daily = pd.DataFrame(index = x, columns = ['longitude', 'latitude'])  # Create a DataFrame to store the daily BH position

t = daily_cac_df.index.get_level_values(0)
y = daily_cac_df.index.get_level_values('latitude')
x = daily_cac_df.index.get_level_values('longitude')

daily_cac_df = daily_cac_df.reset_index().set_index(['time'])  # Reset the index to have a single index level for time
print(daily_cac_df)
for dt in t.unique():
    x_month = monthly_reference.loc[dt,'longitude']
    y_month = monthly_reference.loc[dt,'latitude']

    print(dt.month, dt.day)
    if (dt.month == 11) & (dt.day == 1):    # if the date is the first day of November, use only the monthly position as reference
        x_ref, y_ref = x_month, y_month
    else:
        x_pd, y_pd = BH_daily.loc[(dt - pd.Timedelta(1, 'd'), ['longitude','latitude'])].values  # else, use the previous day's position as reference

        x_ref = (x_month + x_pd) / 2    # Average between the monthly position and the previous day's position
        y_ref = (y_month + y_pd) / 2

    ########
    mask_time = t == dt

    daily_min = (( (x[mask_time] - x_ref)**2 + (y[mask_time] - y_ref)**2 )**0.5).argmin(skipna=True)   # Find the index of the CAC with minimum distance
    x_dt, y_dt = x[mask_time][daily_min], y[mask_time][daily_min]
    # z_dt = ds_hgt.sel(time = dt, longitude = x_dt, latitude = y_dt, method = 'nearest').values    # Get the height at the BH position (not used in this example)
    # Note: ds_hgt must be a xarray.Dataset or xarray.DataArray with the height data at 200 hPa

    BH_daily.loc[dt,'longitude'] = x_dt
    BH_daily.loc[dt,'latitude'] = y_dt
    # BH_daily.loc[dt,'altitude'] = z_dt

BH_daily.to_csv("data/bh_index.csv", sep='\t')  # Export
