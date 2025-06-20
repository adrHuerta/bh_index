import numpy as np

### To compute the BH index
def neighbouring_grids(ds, var_names = {'zonal':'u', 'meridional':'v'}):
    """
    Returns the sign of the neighbouring grids at 0°, 90°, 180° and 270° relative to north. Processed as numpy.array

    Parameters
    ----------
    ds: xarray.DataSet
        Dataset with meridional and zonal wind data and ordered as (time, latitude, longitude).
    var_names: dict
        A dictionary containing the variable names in the dataset.
    """
    u, v = ds[var_names['zonal']].values,  ds[var_names['meridional']].values

    # Sign function
    u_cat = np.where(u > 0, 1, -1); u_cat = np.where(u == 0, 0, u_cat)
    v_cat = np.where(v > 0, 1, -1); v_cat = np.where(v == 0, 0, v_cat)

    nan = (u * np.nan).copy()

    u_W = nan.copy(); u_W[:,:,1:] = u_cat[:,:,:-1]
    u_E = nan.copy(); u_E[:,:,:-1] = u_cat[:,:,1:]
    u_N = nan.copy(); u_N[:,1:,:] = u_cat[:,:-1,:]
    u_S = nan.copy(); u_S[:,:-1,:] = u_cat[:,1:,:]

    v_W = nan.copy(); v_W[:,:,1:] = v_cat[:,:,:-1]
    v_E = nan.copy(); v_E[:,:,:-1] = v_cat[:,:,1:]
    v_N = nan.copy(); v_N[:,1:,:] = v_cat[:,:-1,:]
    v_S = nan.copy(); v_S[:,:-1,:] = v_cat[:,1:,:]

    return u_W, u_E, u_N, u_S, v_W, v_E, v_N, v_S

def identify_CAC(ds, var_names = {'zonal':'u', 'meridional':'v'}):
    """
    Identify Closed Anticyclonic Circulation (CAC) in a xarrat.Dataset.
    The reference algorithm is based on the 'four-point filter' described by Pinheiro et al. (2019), but adapted to an anticyclonic circulation.

    Parameters
    ----------
    ds: xarray.DataSet
        Dataset with meridional and zonal wind data and ordered as (time, latitude, longitude).
    var_names: dict
        A dictionary containing the variable names in the dataset
    
    Reference
    ----------
    Pinheiro HR, Hodges KI, Gan MA (2019) Sensitivity of identifying cut-off lows in the Southern Hemisphere using multiple criteria: implications for numbers, seasonality and intensity. Clim Dyn 53:6699–6713. https://doi.org/10.1007/s00382-019-04984-x
    """
    u, v = ds[var_names['zonal']].values,  ds[var_names['meridional']].values
    ##########################################
    u_W, u_E, u_N, u_S, v_W, v_E, v_N, v_S = neighbouring_grids(ds, var_names)

    ds_cac = (ds[var_names['zonal']] * np.nan).copy()  # xarray.Dataset with CAC identified: 1--CAC, 0--not CAC

    ds_cac.loc[:,:,:] = np.where((u_S ==  1) & (v_E ==  1) & (v_W == -1) & (u_N == -1), 1, 0)
    
    return ds_cac

def distance_to_climatology(df, df_clim):
    """
    Calculate the euclidean distance of each CAC and the climatological position of the BH for each month.
    
    Parameters
    ----------
    df: pandas.DataFrame
        DataFrame with the CAC positions (latitude, longitude) indexed by time, latitude and longitude.
    df_clim: pandas.DataFrame
        DataFrame with the climatological positions of the BH for each month.
    """
    df_dist = df.copy()

    t = df_dist.index.get_level_values('time')
    y = df_dist.index.get_level_values('latitude')
    x = df_dist.index.get_level_values('longitude')

    for m in [11,12,1,2,3,4]:
        x_clim, y_clim = df_clim.loc[m,['x','y']].values

        mask_time = t.month == m

        df_dist.loc[mask_time,'d_clim'] = ( (x[mask_time] - x_clim)**2 + (y[mask_time] - y_clim)**2 )**0.5

    return df_dist


### Complementary functions for statistical analysis
def bootstrap_median_ci(x, n_bootstraps = 1000, ci = 95):
    """
    Calculate median and confidence interval using bootstrapping
    
    Parameters
    ----------
    x: array-like
        Input data for which to calculate the median and confidence interval.
    n_bootstraps: int, optional
        Number of bootstrap samples to generate. Default is 1000.
    ci: float, optional
        Confidence interval percentage. Default is 95.
    """
    bootstraps = np.random.choice(x, size=(n_bootstraps, len(x)), replace=True)
    medians = np.nanmedian(bootstraps, axis=1)
    lower = np.percentile(medians, (100 - ci) / 2)
    upper = np.percentile(medians, (100 + ci) / 2)

    return np.nanmedian(x), lower, upper

def df_like(df_ref, df_values):
    """
    Create a DataFrame similar to df_ref, but with values from df_values. Merge by the month in the index.

    Parameters
    ----------
    df_ref: pandas.DataFrame
        Reference DataFrame to copy the index from.
    df_values: pandas.DataFrame
        DataFrame with values to update in the new DataFrame.
    """
    dF = df_ref.copy()
    idx = dF.index
    dF.index = dF.index.month
    dF.update(df_values)
    dF.index = idx
    return dF
