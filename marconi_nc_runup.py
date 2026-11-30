"""
marconi_nc_runup.py
csherwood@usgs.gov, 2026-11-25 (pixel-space rectification 2026-11-27), generated with Claude Opus 5.5

Runup and rundown statistics from the SegFormer runup timestacks (*_runup.nc) mapped onto the daily contour-line
(waterline) DEMs. Only the pixel-space results in the .nc files are used: the waterline index Ri(t) and the transect
pixel coordinates U_transect, V_transect. The UTM coordinates and elevations in the .nc files (rectified onto a survey
surface) are ignored.

For each .nc file:
1. Look up the IO/EO calibration for its station, camera and time (marconi_scan.calib_files).
2. Fill small gaps in that day's DEM (MWL + cfg['z_offset'] = NAVD88, from marconi_runup.read_dem): empty cells
   within cfg['max_fill'] m of DEM data are filled by linear (Delaunay) interpolation of the DEM. Nothing is filled
   outside the convex hull of the data, so the DEM is extended by at most max_fill at its edges.
3. Trace each transect pixel (U, V) onto the filled DEM (marconi_runup.pix_profile: utils_CIRN ray-DEM intersection)
   to get x, y (UTM), z (NAVD88) and s (horizontal distance from the camera). Profiles depend only on the day,
   calibration, camera and transect; they are computed once and saved.
4. z(t) = z(Ri(t)), linear between pixels; NaN where a neighboring pixel's ray misses the DEM.
5. Swash maxima and minima are the max and min of z(t) between successive zero up-crossings of z - mean(z)
   (Holman, 1986; Stockdon et al., 2006). R2 is the 98th percentile of the maxima, Rd2 the 2nd percentile of the
   minima, S = 4 std(z).

A file is skipped (status != 'ok') when there is no calibration for its time ('no_calib'), no DEM for its day
('no_dem'), more than cfg['max_off_dem'] of its Ri samples where the profile is undefined ('off_dem'), or fewer than
cfg['min_peaks'] swash events ('few_peaks').

Requires: numpy, pandas, xarray, rioxarray, netCDF4, scipy, matplotlib, and marconi_runup.py, marconi_scan.py,
utils_CIRN.py in the same folder.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.ndimage import distance_transform_edt

import marconi_runup as mr
import marconi_scan as ms

NCRUN = mr.RUNUP | {
    'z_offset': 0.105,      # (m) MWL -> NAVD88: 0 m MWL = 0.105 m NAVD88 (NOAA VDatum)
    'datum': 'NAVD88',
    'max_fill': 3.0,        # (m) fill empty DEM cells within this distance of DEM data
    'max_off_dem': 0.02,    # max fraction of finite Ri where the profile is undefined
    'min_peaks': 15,        # min number of swash events
    'hs_col': 'wh_4061', 'wl_col': 'water_level',
    'status_colors': {'ok': '#2c6fb7', 'off_dem': '#d62728', 'few_peaks': '#ff7f0e'},
    'map_zlim': (-2., 5.),  # (m) color limits of the map DEM
    'map_margin': 20.,      # (m) map extent beyond the DEM data
    'sand': '#b8915a', 'water': '#2c6fb7', 'water_fill': '#d6e8f7',
    'figsize': (8, 6.5), 'margin_s': 5., 'margin_z': 0.3}


def parse_name(f):
    """Start time, station, camera and transect from a name like
    1733054400.Sun.Dec.01_12_00_00.GMT.2024.CACO03.c1.ras_transect20_runup.nc"""
    p = Path(f).name.split('.')
    return dict(file=Path(f).name, start=pd.to_datetime(int(p[0]), unit='s'), station=p[6], cam=p[7],
                transect=p[8].split('_')[1])


def read_dem_filled(dem_dir, day, cfg=NCRUN):
    """Daily DEM in NAVD88 (marconi_runup.read_dem) with empty cells within cfg['max_fill'] m of data filled by
    linear interpolation, and the mask of filled cells. (None, None) if there is no DEM."""
    dem = mr.read_dem(dem_dir, day, cfg)
    if dem is None:
        return None, None
    z = dem.values[0]
    ok = np.isfinite(z)
    dx, dy = abs(float(dem.x[1] - dem.x[0])), abs(float(dem.y[1] - dem.y[0]))
    near = ~ok & (distance_transform_edt(~ok, sampling=(dy, dx)) <= cfg['max_fill'])
    xx, yy = np.meshgrid(dem.x.values, dem.y.values)
    z[near] = griddata((xx[ok], yy[ok]), z[ok], (xx[near], yy[near]), method='linear')
    dem.values[0] = z
    return dem, near & np.isfinite(z)


def read_nc(f):
    """Ri (pixel index), time (s from start), mid-record time, and the transect pixels U, V of a runup file."""
    nc = xr.open_dataset(f)
    Ri, T = nc['Ri'].values.astype(float), nc['T'].values
    U, V = nc['U_transect'].values.astype(float), nc['V_transect'].values.astype(float)
    nc.close()
    tmid = pd.Timestamp(T[0]) + (pd.Timestamp(T[-1]) - pd.Timestamp(T[0])) / 2
    return Ri, (T - T[0]) / np.timedelta64(1, 's'), tmid, U, V


def transect_profile(U, V, io, eo, dem, filled, cfg=NCRUN):
    """Pixels traced onto the DEM (marconi_runup.pix_profile: i, u, v, x, y, z, s) plus 'filled' (the pixel lands on
    a filled DEM cell)."""
    p = mr.pix_profile(U, V, io, eo, dem, cfg)
    fm = xr.DataArray(filled, coords=dict(y=dem.y.values, x=dem.x.values), dims=('y', 'x'))
    f = fm.sel(x=xr.DataArray(np.nan_to_num(p.x.values), dims='i'),
               y=xr.DataArray(np.nan_to_num(p.y.values), dims='i'), method='nearest').values
    p['filled'] = f.astype(bool) & np.isfinite(p.z.values)
    return p


def swash_series(Ri, t, prof):
    """Waterline position s (m from the camera) and elevation z (NAVD88) at each time."""
    X = prof.i.values.astype(float)
    ser = pd.DataFrame(dict(t=t, Ri=Ri, s=np.interp(Ri, X, prof.s.values), z=np.interp(Ri, X, prof.z.values)))
    ser.loc[~np.isfinite(Ri), ['s', 'z']] = np.nan
    return ser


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
    """Distance from the camera (within the swash zone sw) where the profile reaches elevation z0."""
    p = prof[sw & np.isfinite(prof.z)].sort_values('z')
    return np.interp(z0, p.z, p.s) if len(p) > 1 else np.nan


def file_stats(r, prof, ser, tmid, waves, cfg=NCRUN):
    """Add statistics to the record r of one file; status 'ok' or the reason it was skipped."""
    r = r | {'time': tmid}
    r['wl'], r['Hs'] = interp_waves(tmid, waves, cfg)
    sw = swash_zone(prof, ser)
    fin = np.isfinite(ser.Ri.values)
    for k, ri in [('a', np.nanmin(ser.Ri)), ('b', np.nanmax(ser.Ri))]:      # swash-zone ends (UTM), for maps
        r['x' + k], r['y' + k] = np.interp(ri, prof.i, prof.x), np.interp(ri, prof.i, prof.y)
    r['filled'] = prof.filled[sw].mean()                    # fraction of the swash zone on filled DEM cells
    r['off_dem'] = np.isnan(ser.z.values[fin]).mean()
    if r['off_dem'] > cfg['max_off_dem']:
        return r | {'status': 'off_dem'}
    r |= swash_stats(ser.z.values)
    if r['npeaks'] < cfg['min_peaks']:
        return r | {'status': 'few_peaks'}
    for k in ['R2', 'Rd2', 'z_mean']:
        r['s_' + k] = s_at(r[k], prof, sw)
    r['s_high'], r['s_low'] = ser.s[ser.z.idxmax()], ser.s[ser.z.idxmin()]
    bf = sw & prof.z.between(r['Rd2'], r['R2'])
    r['slope'] = -np.polyfit(prof.s[bf], prof.z[bf], 1)[0] if bf.sum() > 2 else np.nan
    for k in ['R2', 'Rd2', 'z_mean', 'z_high', 'z_low']:
        r['eta_' + k] = r[k] - r['wl']                       # relative to the water level
    return r | {'status': 'ok'}


def process(files, dem_dir, calib_dir, calib_table, waves, out_csv, prof_csv, cfg=NCRUN):
    """Statistics for all files (sorted by time), saved to out_csv; the traced profiles go to prof_csv (one set of
    rows per key = day|EO file|camera|transect). Keeps one day's DEM in memory."""
    rows, profs, cal, day0 = [], [], {}, None
    for f in sorted(files, key=lambda f: parse_name(f)['start']):
        r = parse_name(f)
        day = r['start'].floor('D')
        if day != day0:
            (dem, filled), cache, day0 = read_dem_filled(dem_dir, day, cfg), {}, day
        eo_f, io_f = ms.calib_files(calib_table, r['start'], r['station'], r['cam'])
        if eo_f is None:
            rows.append(r | {'status': 'no_calib'})
            continue
        if dem is None:
            rows.append(r | {'status': 'no_dem'})
            continue
        Ri, t, tmid, U, V = read_nc(f)
        key = f"{day:%Y-%m-%d}|{eo_f}|{r['cam']}|{r['transect']}"
        if key not in cache:
            if eo_f not in cal:
                cal[eo_f] = (ms.read_yaml(Path(calib_dir, io_f)), ms.read_yaml(Path(calib_dir, eo_f)))
            cache[key] = transect_profile(U, V, *cal[eo_f], dem, filled, cfg)
            profs.append(cache[key].assign(key=key))
        rows.append(file_stats(r | {'key': key}, cache[key], swash_series(Ri, t, cache[key]), tmid, waves, cfg))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, float_format='%.4f')
    pd.concat(profs).to_csv(prof_csv, index=False, float_format='%.3f')
    return df


def daily_summary(qa, df, dem_dir):
    """Per day: number of .nc files, number passing QA, whether a DEM exists, and counts of each status in df."""
    q = qa.assign(day=[parse_name(f)['start'].floor('D') for f in qa.file])
    t = q.groupby('day').agg(n_nc=('file', 'size'), qa_good=('good', 'sum'))
    t['dem'] = [Path(dem_dir, f'dem_{d:%Y-%m-%d}.tif').exists() for d in t.index]
    st = df.assign(day=pd.to_datetime(df.start).dt.floor('D')).groupby(['day', 'status']).size().unstack(fill_value=0)
    return t.join(st).fillna(0).astype({c: int for c in st.columns})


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
    """a. DEM profile (filled parts dashed) with the swash range, R2, Rd2, mean and water level;
    b. waterline elevation series."""
    fig, (a, b) = plt.subplots(2, 1, figsize=cfg['figsize'], gridspec_kw={'height_ratios': [2, 1]})
    prof = prof.sort_values('s')
    s, z, fl = prof.s.values, prof.z.values, prof.filled.values.astype(bool)
    ok = np.isfinite(z)
    sw = swash_zone(prof, ser).values & ok
    a.fill_between(s, np.where(ok, z, np.nan), lims['z'][0], color=cfg['sand'], alpha=0.3, lw=0)
    a.fill_between(s, z, r.wl, where=ok & (z < r.wl), color=cfg['water_fill'], lw=0)
    a.plot(s, np.where(fl, np.nan, z), c=cfg['sand'], lw=1.5, label='DEM profile')
    if fl.any():
        edge = fl | np.r_[fl[1:], False] | np.r_[False, fl[:-1]]
        a.plot(s, np.where(edge, z, np.nan), '--', c=cfg['sand'], lw=1.5,
               label=f"Filled DEM (≤ {cfg['max_fill']:g} m from data)")
    a.axhline(r.wl, ls='--', c=cfg['water'], lw=1, label='Water level')
    a.plot(np.where(sw, s, np.nan), np.where(sw, z, np.nan), c=cfg['water'], lw=5, alpha=0.5,
           solid_capstyle='butt', label='Swash range')
    a.plot(r.s_z_mean, r.z_mean, 'D', ms=5, c='k', label='Mean')
    a.plot(r.s_R2, r.R2, 'o', ms=8, mfc=cfg['water'], mec='k', label='$R_{2\\%}$')
    a.plot(r.s_Rd2, r.Rd2, 'o', ms=8, mfc='w', mec='k', label='$R_{d,2\\%}$')
    a.set_xlim(lims['s'])
    a.set_ylim(lims['z'])
    a.set_xlabel('Distance from camera (m)')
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
           transform=a.transAxes, ha='right', va='top', fontsize=8, bbox=dict(fc='w', ec='0.7', alpha=0.9))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_files(df, nc_dir, profs, fig_dir, lims, cfg=NCRUN):
    """Profile figures for the 'ok' rows of df, in fig_dir/<cam>_<transect>/, using the saved profiles profs
    (DataFrame read from prof_csv). Returns the PNG paths."""
    pk = dict(tuple(profs.groupby('key')))
    paths = []
    for r in df[df.status == 'ok'].itertuples():
        Ri, t, _, _, _ = read_nc(Path(nc_dir, r.file))
        p = Path(fig_dir, f'{r.cam}_{r.transect}', f'{r.cam}_{r.transect}_{r.time:%Y%m%d_%H%M}.png')
        plot_file(p, pk[r.key], swash_series(Ri, t, pk[r.key]), r, lims[(r.cam, r.transect)], cfg)
        paths.append(p)
    return paths


def plot_map(path, day, dem_dir, df, qa, profs, cfg=NCRUN, xlim=None, ylim=None):
    """Map of the day's filled DEM (NAVD88; filled cells shaded gray) with 1 m contours, the transect pixels traced
    onto it (dark gray), and the swash zone of each processed file colored by status. Labels give
    ok / QA-passed / all files per transect."""
    day = pd.Timestamp(day).floor('D')
    dem, filled = read_dem_filled(dem_dir, day, cfg)
    d = df[pd.to_datetime(df.start).dt.floor('D') == day]
    q = qa.assign(**pd.DataFrame([parse_name(f) for f in qa.file])[['start', 'cam', 'transect']])
    q = q[q.start.dt.floor('D') == day]
    pday = profs[profs.key.str.startswith(f'{day:%Y-%m-%d}|')]
    fig, ax = plt.subplots(figsize=(8, 8))
    if dem is not None:
        z = dem.values[0]
        im = ax.pcolormesh(dem.x, dem.y, z, cmap='terrain', vmin=cfg['map_zlim'][0], vmax=cfg['map_zlim'][1],
                           shading='nearest')
        ax.pcolormesh(dem.x, dem.y, np.where(filled, 0., np.nan), cmap='gray', vmin=0, vmax=1, alpha=0.45,
                      shading='nearest')
        cs = ax.contour(dem.x, dem.y, z, levels=np.arange(-4, 8), colors='k', linewidths=0.5)
        ax.clabel(cs, fmt='%g', fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.6, label=f"Elevation (m, {cfg['datum']})")
        ok = np.isfinite(z)
        xx, yy = np.meshgrid(dem.x, dem.y)
        m = cfg['map_margin']
        xlim = xlim or (xx[ok].min() - m, xx[ok].max() + m)
        ylim = ylim or (yy[ok].min() - m, yy[ok].max() + m)
    for key, p in pday.groupby('key'):
        hit = np.isfinite(p.z.values)
        ax.plot(np.where(hit, p.x, np.nan), np.where(hit, p.y, np.nan), c='0.25', lw=1)
    for (c, t), g in q.groupby(['cam', 'transect']):
        gd = d[(d.cam == c) & (d.transect == t)]
        for r in gd.dropna(subset=['xa']).itertuples():
            ax.plot([r.xa, r.xb], [r.ya, r.yb], c=cfg['status_colors'][r.status], lw=5, alpha=0.35,
                    solid_capstyle='butt')
        p = pday[pday.key.str.endswith(f'|{c}|{t}')]
        if len(p) and np.isfinite(p.z).any():                 # label at the seaward end of the traced transect
            j = p.s.where(np.isfinite(p.z)).idxmax()
            ax.text(p.x[j] + 2, p.y[j], f"{c} {t}\n{(gd.status == 'ok').sum()}/{int(g.good.sum())}/{len(g)}",
                    fontsize=7, ha='left', va='center', bbox=dict(fc='w', ec='none', alpha=0.7, pad=1))
    for k, col in cfg['status_colors'].items():
        ax.plot([], [], c=col, lw=5, alpha=0.5, label=k)
    ax.plot([], [], c='0.25', lw=1, label='Transect on DEM')
    ax.fill_between([], [], color='k', alpha=0.45, label='Filled DEM cells')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.ticklabel_format(useOffset=False, style='plain')
    ax.set_xlabel('Easting (m, UTM 19N)')
    ax.set_ylabel('Northing (m, UTM 19N)')
    ax.set_title(f"{day:%Y-%m-%d}{'' if dem is not None else ' (no DEM)'}: labels are ok / QA passed / all files",
                 fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(df, path, cfg=NCRUN, waves=None, xlim=None):
    """Time series of R2, mean, Rd2 (band: high to low) and water level, one panel per transect. With waves, the full
    nanopod water level (NAVD88) is drawn as a line; xlim sets the time axis (e.g. the nanopod record)."""
    g = df[df.status == 'ok']
    keys = sorted(g.groupby(['cam', 'transect']).groups)
    fig, axs = plt.subplots(len(keys), 1, figsize=(10, 2.2 * len(keys) + 0.6), sharex=True, squeeze=False)
    for a, k, lab in zip(axs[:, 0], keys, 'abcdefghijklmnopqrstuvwxyz'):
        d = g[(g.cam == k[0]) & (g.transect == k[1])].sort_values('time')
        a.vlines(d.time, d.z_low, d.z_high, color=cfg['water'], alpha=0.25, lw=2, label='Low to high')
        a.plot(d.time, d.R2, 'o', ms=3, c=cfg['water'], label='$R_{2\\%}$')
        a.plot(d.time, d.z_mean, 'D', ms=2.5, c='k', label='Mean')
        a.plot(d.time, d.Rd2, 'o', ms=3, mfc='w', mec=cfg['water'], label='$R_{d,2\\%}$')
        if waves is not None:
            a.plot(waves.time, waves[cfg['wl_col']] + cfg['z_offset'], c='0.6', lw=0.5, zorder=0, label='Water level')
        else:
            a.plot(d.time, d.wl, '.', ms=2, c='0.5', label='Water level')
        a.set_ylabel(f"Elevation (m, {cfg['datum']})", fontsize=8)
        if len(keys) > 1:
            a.text(0.005, 0.95, lab, transform=a.transAxes, ha='left', va='top', fontsize=11)
        a.text(0.995, 0.95, f'{k[0]} {k[1]}', transform=a.transAxes, ha='right', va='top', fontsize=8)
    axs[0, 0].legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=7, ncol=5, frameon=False)
    axs[-1, 0].set_xlabel('Time (UTC)')
    if xlim is not None:
        axs[-1, 0].set_xlim(xlim)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
