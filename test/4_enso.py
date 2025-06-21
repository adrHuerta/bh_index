import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import median_test, false_discovery_control

exec(open("src/bh_index.py").read())

# load the BH index
BH_idx = pd.read_csv('data/BHidx_sample.txt', sep='\t', index_col = 0, parse_dates = True)    # load the BH index

EN_D  = [1983, 1987, 1992, 2016]     # Years of ENSO-droughts
EN_ND = [1988, 1995, 1998, 2003, 2005, 2007, 2010, 2015]
LN    = [1984, 1985, 1989, 1996, 1999, 2000, 2001, 2006, 2008, 2009, 2011, 2012]
N     = [1982, 1986, 1990, 1991, 1993, 1994, 1997, 2002, 2004, 2013, 2014]

ENSO_years = {y:'EN - Drought' for y in EN_D} | {y:'EN - No drought' for y in EN_ND} | {y:'La Niña' for y in LN} | {y:'Normal' for y in np.arange(1979,2016+1) if y not in (EN_D + EN_ND + LN)}

BH_idx['Month'] = BH_idx.index.month    # Metadata
BH_idx['YearH'] = BH_idx.index.year     # hidrological year
BH_idx.loc[BH_idx.index.month.isin([11,12]), 'YearH'] += 1
BH_idx['ENSO'] = BH_idx['YearH'].replace(ENSO_years)

# Identify significant differences of median BH position between ENSO-drought categories
# Note: Mood's median test
cats = ['EN - Drought', 'EN - No drought', 'La Niña']
months = [11,12,1,2,3,4]
diff = pd.DataFrame(columns = months, index = pd.MultiIndex.from_tuples([(c,v) for v in ['x','y','z'] for c in cats]), dtype = float).sort_index()
diff_sig = diff.copy()
for m in months:
    subset = BH_idx.query(f'Month == {m}').dropna()

    bh1 = subset.query('ENSO == "Normal"')      # Normal ENSO category
    for c in cats:
        bh2 = subset.query(f'ENSO == "{c}"')    # Other ENSO categories
        for v in ['x','y','z']:
            pval = median_test(bh1[v], bh2[v]).pvalue   # Mood's median test p-value
            diff.loc[(c,v), m] = pval

    diff_sig[m] = false_discovery_control(diff[m].values, method='bh')    # FDR correction

diff_sig.loc[:,:] = np.where(diff < 0.05, np.where(diff < 0.01, 0.01, 0.05), np.nan)    # # Significance levels for the differences

# Calculate the anomalies of the BH index respect to the climatology 1981-2020
BH_clim = pd.DataFrame({'y':[-12.8,-15.8,-18.1,-17.5,-15.9,-11.7],  # climatological values
                        'x':[-63.1,-63.5,-65.3,-66.3,-65.7,-62.8],
                        'z':[12436.2,12448.7,12456.6,12457.1,12456.4,12452.6]},
                       index = months)

BH_anom = BH_idx.copy()
BH_anom[['x','y','z']] = BH_anom[['x','y','z']] - df_like(BH_anom, BH_clim)[['x','y','z']]

###=== Plotting ===###
color_cat = {'Normal':'k','EN - Drought':'xkcd:sandy brown','EN - No drought':'xkcd:bluey green','La Niña':'royalblue'}

fig, Ax = plt.subplots(nrows=3, figsize = (8,6.75), sharex=True)
for ax,var,var_name,yt,iyt in zip(Ax.flatten(),['x','y','z'],['Longitude','Latitude','Altitude'],['a','b','c'],[6.5,3.6,40]):
    # Calculate the median and confidence intervals for each ENSO category
    median_ci = BH_anom.groupby(['ENSO', 'Month'])[var].apply(bootstrap_median_ci).apply(pd.Series)
    median_ci.columns = ['median', 'lower', 'upper']
    median_ci = median_ci.reset_index()

    for cat, zor, ls, lw in zip(['EN - Drought','EN - No drought','La Niña','Normal'],[2,2,2,1],['-']*3+['--'],[1.1]*3+[0.75]):

        val = median_ci.set_index('Month').query(f'ENSO == "{cat}"').loc[months]

        ax.plot([0,1,2,3,4,5], val['median'], color=color_cat[cat], label=cat, lw=lw, zorder=zor, ls=ls, marker='o', ms=2)

        if cat != 'Normal':
            pval = diff_sig.loc[(cat,var)]
            for sig, mark in zip([0.05, 0.01],['o','s']):
                val_sig = np.where(np.isnan(pval), np.nan, np.where(pval == sig, val['median'], np.nan))
                ax.scatter([0,1,2,3,4,5], val_sig, fc = 'white', ec=color_cat[cat], marker = mark, zorder=3)

        else:
            ax.fill_between([0,1,2,3,4,5], val['lower'], val['upper'], color = color_cat[cat], alpha=0.15, zorder = 1)

    ax.axhline(0, lw=0.75, ls='--', color='dimgray', zorder=0)
    sns.despine(ax=ax, trim = False); ax.margins(x=0.035)
    ax.text(-0.1,iyt, f'({yt}) {var_name}', fontsize = 11, ha='left', va='center')

W,H = 0,1.25
arrow_style = {"head_width": 0.05, "head_length": 0.5, "color":"k",'lw':0.75,'color':'dimgray'}
annot_style = dict(color='dimgray',rotation='vertical',ha='center', fontsize = 9)#, xytext=(10, -10), textcoords='offset points')
Ax[0].arrow(x=5.175, y=1, dx=W, dy=H, **arrow_style); Ax[0].annotate('East',   xy=(5.3,H/2), va='bottom', **annot_style)
Ax[0].arrow(x=5.175, y=-1, dx=W, dy=-H, **arrow_style); Ax[0].annotate('West', xy=(5.3,-H/2),va='top', **annot_style)

W,H = 0,.75
arrow_style = {"head_width": 0.05, "head_length": 0.25, "color":"k",'lw':0.75,'color':'dimgray'}
Ax[1].arrow(x=5.175, y=.5, dx=W, dy=H, **arrow_style); Ax[1].annotate('North',   xy=(5.3,H/2), va='bottom', **annot_style)
Ax[1].arrow(x=5.175, y=-.5, dx=W, dy=-H, **arrow_style); Ax[1].annotate('South', xy=(5.3,-H/2),va='top', **annot_style)

W,H = 0,10
arrow_style = {"head_width": 0.05, "head_length": 3, "color":"k",'lw':0.75,'color':'dimgray'}
Ax[2].arrow(x=5.175, y=5, dx=W, dy=H, **arrow_style); Ax[2].annotate('Higher',   xy=(5.3,H/2), va='bottom', **annot_style)
Ax[2].arrow(x=5.175, y=-5, dx=W, dy=-H, **arrow_style); Ax[2].annotate('Lower', xy=(5.3,-H/2),va='top', **annot_style)

fig.subplots_adjust(hspace = 0.115)
Ax[0].set_ylim(-6,7.5); Ax[1].set_ylim(-2,4); Ax[2].set_ylim(-30,50)
Ax[0].legend(bbox_to_anchor=(0.5, 1.25), loc='upper center', borderaxespad=0., ncols = 4); Ax[0].set_xlabel('')
Ax[2].set_xticklabels(['','Nov','Dec','Jan','Feb','Mar','Apr'])

# fig.savefig('data/ENSO_droughts_median_difference.png',transparent = False, pad_inches = 0.02, dpi = 500, bbox_inches = 'tight')
