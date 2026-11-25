"""
marconi_nc_runup.py
csherwood@usgs.gov, 2026-11-25, generated with Claude Opus 5.5

Runup and rundown statistics from the SegFormer runup timestacks (*_runup.nc) mapped onto the daily
contour-line (waterline) DEMs.

For each .nc file:
1. Sample that day's DEM (MWL, converted to NAVD88 with cfg['z_offset']) at the transect pixel coordinates
   (eastings_transect, northings_transect) to get the profile z(i) along the pixel index i (X_dim).
2. Map the waterline index Ri(t) onto the profile: z(t) = z(Ri(t)), linear between pixels, with interior DEM gaps
   bridged linearly. Samples beyond the ends of the defined DEM profile are NaN.
3. Swash maxima and minima are the max and min of z(t) between successive zero up-crossings of z - mean(z)
   (Holman, 1986; Stockdon et al., 2006). R2 is the 98th percentile of the maxima, Rd2 the 2nd percentile of the
   minima, S = 4 std(z).

A file is skipped (status != 'ok') when there is no DEM for the day, when less than cfg['min_cover'] of the pixels
between the lowest and highest Ri have DEM elevations, when more than cfg['max_off_dem'] of the Ri samples fall
beyond the ends of the DEM profile, or when there are fewer than cfg['min_peaks'] swash events.

Requires: numpy, pandas, xarray, rioxarray, netCDF4, scipy, matplotlib.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import matplotlib.pyplot as plt

NCRUN = {'z_offset': 0.105,      # (m) MWL -> NAVD88: 0 m MWL = 0.105 m NAVD88 (NOAA VDatum)
         'datum': 'NAVD88',
         'min_cover': 0.8,       # min fraction of pixels between min(Ri) and max(Ri) with DEM elevations
         'max_off_dem': 0.02,    # max fraction of finite Ri beyond the ends of the DEM profile
         'min_peaks': 15,        # min number of swash events
         'hs_col': 'wh_4061', 'wl_col': 'water_level',
         'nc_cols': ['TWLstats_2exceedence_peaks', 'TWLstats_setup', 'TWLstats_Ssig', 'TWLstats_beta', 'twl_tide'],
         'sand': '#b8915a', 'water': '#2c6fb7', 'water_fill': '#d6e8f7',
         'figsize': (8, 6.5), 'margin_s': 5., 'margin_z': 0.3}


def parse_name(f):
    """Start time, station, camera and transect from a name like
    1733054400.Sun.Dec.01_12_00_00.GMT.2024.CACO03.c1.ras_transect20_runup.nc"""
    p = Path(f).name.split('.')
    return dict(file=Path(f).name, start=pd.to_datetime(int(p[0]), unit='s'), station=p[6], cam=p[7],
                transect=p[8].split('_')[1])


def read_dem(dem_dir, day, cfg=NCRUN):
    """Daily DEM (MWL) + cfg['z_offset'] (NAVD88) as a 2-D DataArray with ascending x, y; None if there is no file."""
    p = Path(dem_dir, f'dem_{day:%Y-%m-%d}.tif')
    if not p.exists():
        return None
    dem = rioxarray.open_rasterio(p, masked=True).isel(band=0, drop=True) + cfg['z_offset']
    return dem.sortby('x').sortby('y')


def seconds(t):
    """Times as float seconds since 2000-01-01 (avoids datetime resolution mismatches)."""
    return (pd.to_datetime(t) - pd.Timestamp('2000-01-01')) / pd.Timedelta('1s')


def interp_waves(t, waves, cfg=NCRUN):
    """Nanopod water level (converted to NAVD88) and Hs at time t; NaN outside the record."""
    tw = seconds(waves.time)
    ts = seconds(pd.DatetimeIndex([t]))[0]
    wl = np.interp(ts, tw, waves[cfg['wl_col']], left=np.nan, right=np.nan) + cfg['z_offset']
    hs = np.interp(ts, tw, waves[cfg['hs_col']], left=np.nan, right=np.nan)
    return wl, hs


def load(f, dem):
    """Profile along the .nc transect and the swash series.
    prof: i (pixel), x, y (UTM), s (m from the landward end), z (DEM, NAVD88), z_nc (elevation_transect)
    ser: t (s from start), Ri, s, z (DEM elevation of the waterline), Zr (Zrunup from the .nc)
    Also returns the mid-record time and the stored .nc statistics."""
    nc = xr.open_dataset(f)
    Ri = nc['Ri'].values.astype(float)
    T = nc['T'].values
    X = nc['X_dim'].values.astype(float)
    E, N = nc['eastings_transect'].values, nc['northings_transect'].values
    prof = pd.DataFrame(dict(i=X, x=E, y=N, z_nc=nc['elevation_transect'].values))
    ser = pd.DataFrame(dict(t=(T - T[0]) / np.timedelta64(1, 's'), Ri=Ri, Zr=nc['Zrunup'].values))
    ncst = {'nc_' + k.replace('TWLstats_', ''): float(nc[k]) for k in NCRUN['nc_cols']}
    nc.close()
    tmid = pd.Timestamp(T[0]) + (pd.Timestamp(T[-1]) - pd.Timestamp(T[0])) / 2
    prof['z'] = dem.interp(x=xr.DataArray(E, dims='i'), y=xr.DataArray(N, dims='i')).values
    sp = np.r_[0, np.cumsum(np.hypot(np.diff(E), np.diff(N)))]
    ok = np.isfinite(prof.z.values)
    if ok.sum() < 10:                     # transect essentially outside the DEM
        prof['s'] = sp
        ser['s'], ser['z'] = np.interp(Ri, X, sp), np.nan
        return prof, ser, tmid, ncst
    land0 = np.polyfit(X[ok], prof.z.values[ok], 1)[0] < 0        # z falls with index: landward end at i = 0
    prof['s'] = sp if land0 else sp[-1] - sp
    ser['s'] = np.interp(Ri, X, prof.s)
    ser['z'] = np.interp(Ri, X[ok], prof.z.values[ok], left=np.nan, right=np.nan)
    ser.loc[~np.isfinite(Ri), ['s', 'z']] = np.nan
    return prof, ser, tmid, ncst


def swash_extrema(z):
    """Maxima and minima of z between successive zero up-crossings of z - mean(z), NaNs dropped."""
    z = z[np.isfinite(z)]
    zp = z - z.mean()
    up = np.where((zp[:-1] < 0) & (zp[1:] >= 0))[0] + 1
    seg = list(zip(up[:-1], up[1:]))
    return np.array([z[a:b].max() for a, b in seg]), np.array([z[a:b].min() for a, b in seg])


def swash_stats(z):
    """high, low, mean, R2, Rd2, S, npeaks of an elevation series (NaN for R2, Rd2 if no swash events)."""
    mx, mn = swash_extrema(z)
    zz = z[np.isfinite(z)]
    return dict(z_high=zz.max(), z_low=zz.min(), z_mean=zz.mean(),
                R2=np.percentile(mx, 98) if len(mx) else np.nan,
                Rd2=np.percentile(mn, 2) if len(mn) else np.nan, S=4 * zz.std(), npeaks=len(mx))


def swash_zone(prof, ser):
    """Mask of profile pixels between the lowest and highest Ri."""
    return (prof.i >= np.nanmin(ser.Ri)) & (prof.i <= np.nanmax(ser.Ri))


def s_at(z0, prof, sw):
    """Distance along the profile (within the swash zone sw) where the DEM reaches elevation z0."""
    p = prof[sw & np.isfinite(prof.z)].sort_values('z')
    return np.interp(z0, p.z, p.s) if len(p) > 1 else np.nan


def file_stats(f, dem, waves, cfg=NCRUN):
    """One row of statistics for an .nc file; status 'ok' or the reason it was skipped."""
    r = parse_name(f)
    if dem is None:
        return r | {'status': 'no_dem'}
    prof, ser, tmid, ncst = load(f, dem)
    r['time'] = tmid
    r['wl'], r['Hs'] = interp_waves(tmid, waves, cfg)
    r |= ncst
    sw = swash_zone(prof, ser)
    fin = np.isfinite(ser.Ri.values)
    r['dem_cover'] = np.isfinite(prof.z[sw]).mean()
    r['off_dem'] = np.isnan(ser.z.values[fin]).mean()
    if r['dem_cover'] < cfg['min_cover']:
        return r | {'status': 'dem_cover'}
    if r['off_dem'] > cfg['max_off_dem']:
        return r | {'status': 'off_dem'}
    r |= swash_stats(ser.z.values)
    if r['npeaks'] < cfg['min_peaks']:
        return r | {'status': 'few_peaks'}
    # positions on the profile, beach-face slope between Rd2 and R2, and diagnostics against the .nc profile
    for k in ['R2', 'Rd2', 'z_mean']:
        r['s_' + k] = s_at(r[k], prof, sw)
    r['s_high'], r['s_low'] = ser.s[ser.z.idxmax()], ser.s[ser.z.idxmin()]
    bf = sw & prof.z.between(r['Rd2'], r['R2'])
    r['slope'] = -np.polyfit(prof.s[bf], prof.z[bf], 1)[0] if bf.sum() > 2 else np.nan
    r['dz_prof'] = np.nanmedian((prof.z - prof.z_nc)[sw])           # DEM - elevation_transect in the swash zone
    r |= {k + '_Zr': v for k, v in swash_stats(ser.Zr.values).items() if k in ['R2', 'Rd2', 'S', 'z_mean']}
    for k in ['R2', 'Rd2', 'z_mean', 'z_high', 'z_low']:
        r['eta_' + k] = r[k] - r['wl']                                # relative to the water level
    return r | {'status': 'ok'}


def process(files, dem_dir, waves, out_csv, cfg=NCRUN):
    """Statistics for all files (sorted by time), saved to out_csv. Keeps one day's DEM in memory."""
    rows, dems = [], {}
    for f in sorted(files, key=lambda f: parse_name(f)['start']):
        day = parse_name(f)['start'].floor('D')
        if day not in dems:
            dems = {day: read_dem(dem_dir, day, cfg)}
        rows.append(file_stats(f, dems[day], waves, cfg))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, float_format='%.4f')
    return df


# ------------------------------------------------------------------ figures
def transect_limits(df, cfg=NCRUN):
    """Fixed axis limits for each (cam, transect) from all its 'ok' records."""
    lims = {}
    for (c, t), g in df[df.status == 'ok'].groupby(['cam', 'transect']):
        z0 = min(np.nanpercentile(g.z_low, 1), np.nanmin(g.wl)) - cfg['margin_z']
        z1 = max(np.nanpercentile(g.z_high, 99), np.nanmax(g.wl)) + cfg['margin_z']
        s0 = np.nanpercentile(g.s_high, 1) - cfg['margin_s']
        s1 = np.nanpercentile(g.s_low, 99) + cfg['margin_s']
        lims[(c, t)] = dict(s=(s0, s1), z=(z0, z1))
    return lims


def plot_file(path, prof, ser, r, lims, cfg=NCRUN):
    """a. DEM profile with the swash range, R2, Rd2, mean and water level; b. waterline elevation series."""
    fig, (a, b) = plt.subplots(2, 1, figsize=cfg['figsize'], gridspec_kw={'height_ratios': [2, 1]})
    s, z = prof.s.values, prof.z.values
    ok = np.isfinite(z)
    sw = swash_zone(prof, ser).values & ok
    zlo = lims['z'][0]
    a.fill_between(s, np.where(ok, z, np.nan), zlo, color=cfg['sand'], alpha=0.3, lw=0)
    a.fill_between(s, z, r.wl, where=ok & (z < r.wl), color=cfg['water_fill'], lw=0)
    a.plot(s, z, c=cfg['sand'], lw=1.5, label='DEM profile')
    a.plot(s, prof.z_nc, ':', c='0.4', lw=1, label='elevation_transect (.nc)')
    a.axhline(r.wl, ls='--', c=cfg['water'], lw=1, label='Water level')
    a.plot(np.where(sw, s, np.nan), np.where(sw, z, np.nan), c=cfg['water'], lw=5, alpha=0.5,
           solid_capstyle='butt', label='Swash range')
    a.plot(r.s_z_mean, r.z_mean, 'D', ms=5, c='k', label='Mean')
    a.plot(r.s_R2, r.R2, 'o', ms=8, mfc=cfg['water'], mec='k', label='$R_{2\\%}$')
    a.plot(r.s_Rd2, r.Rd2, 'o', ms=8, mfc='w', mec='k', label='$R_{d,2\\%}$')
    a.set_xlim(lims['s'])
    a.set_ylim(lims['z'])
    a.set_xlabel('Distance seaward along transect (m)')
    a.set_ylabel(f"Elevation (m, {cfg['datum']})")
    a.legend(loc='lower left', fontsize=7, framealpha=0.8)
    b.plot(ser.t, ser.z, c=cfg['water'], lw=0.6)
    b.axhline(r.wl, ls='--', c=cfg['water'], lw=1)
    for v, ls in [(r.R2, '-'), (r.z_mean, '--'), (r.Rd2, ':')]:
        b.axhline(v, c='k', ls=ls, lw=0.8)
    b.set_xlim(0, ser.t.max())
    b.set_ylim(lims['z'])
    b.set_xlabel('Time since start (s)')
    b.set_ylabel(f"Waterline (m, {cfg['datum']})")
    for ax, lab in zip((a, b), 'ab'):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11)
    fig.tight_layout()
    bb = a.get_position()
    w, h = fig.get_size_inches()
    ve = (np.diff(lims['s'])[0] / (bb.width * w)) / (np.diff(lims['z'])[0] / (bb.height * h))
    a.text(0.98, 0.96, f"{r.station} {r.cam} {r.transect}\n{r.time:%Y-%m-%d %H:%M} UTC\n"
           f"$H_s$ {r.Hs:.2f} m, slope {r.slope:.3f}\n"
           f"$R_{{2\\%}}$ {r.R2:.2f} m, $R_{{d,2\\%}}$ {r.Rd2:.2f} m\n"
           f"Mean {r.z_mean:.2f} m, $S$ {r.S:.2f} m\nVertical exaggeration {ve:.0f}x",
           transform=a.transAxes, ha='right', va='top', fontsize=8,
           bbox=dict(fc='w', ec='0.7', alpha=0.9))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_files(df, nc_dir, dem_dir, fig_dir, lims, cfg=NCRUN):
    """Profile figures for the rows of df (status 'ok'), in fig_dir/<cam>_<transect>/. Returns the PNG paths."""
    paths, dems = [], {}
    for r in df[df.status == 'ok'].itertuples():
        day = r.start.floor('D')
        if day not in dems:
            dems = {day: read_dem(dem_dir, day, cfg)}
        prof, ser, _, _ = load(Path(nc_dir, r.file), dems[day])
        p = Path(fig_dir, f'{r.cam}_{r.transect}', f'{r.cam}_{r.transect}_{r.time:%Y%m%d_%H%M}.png')
        plot_file(p, prof, ser, r, lims[(r.cam, r.transect)], cfg)
        paths.append(p)
    return paths


def plot_summary(df, path, cfg=NCRUN):
    """Time series of R2, mean, Rd2 (band: high to low) and water level, one panel per transect."""
    g = df[df.status == 'ok']
    keys = sorted(g.groupby(['cam', 'transect']).groups)
    fig, axs = plt.subplots(len(keys), 1, figsize=(10, 2.2 * len(keys) + 0.6), sharex=True, squeeze=False)
    for a, k, lab in zip(axs[:, 0], keys, 'abcdefghijklmnopqrstuvwxyz'):
        d = g[(g.cam == k[0]) & (g.transect == k[1])].sort_values('time')
        a.vlines(d.time, d.z_low, d.z_high, color=cfg['water'], alpha=0.25, lw=2, label='Low to high')
        a.plot(d.time, d.R2, 'o', ms=3, c=cfg['water'], label='$R_{2\\%}$')
        a.plot(d.time, d.z_mean, 'D', ms=2.5, c='k', label='Mean')
        a.plot(d.time, d.Rd2, 'o', ms=3, mfc='w', mec=cfg['water'], label='$R_{d,2\\%}$')
        a.plot(d.time, d.wl, '.', ms=2, c='0.5', label='Water level')
        a.set_ylabel(f"Elevation (m, {cfg['datum']})", fontsize=8)
        if len(keys) > 1:
            a.text(0.005, 0.95, lab, transform=a.transAxes, ha='left', va='top', fontsize=11)
        a.text(0.995, 0.95, f'{k[0]} {k[1]}', transform=a.transAxes, ha='right', va='top', fontsize=8)
    axs[0, 0].legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=7, ncol=5, frameon=False)
    axs[-1, 0].set_xlabel('Time (UTC)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
