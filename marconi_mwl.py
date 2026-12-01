"""
marconi_mwl.py
csherwood@usgs.gov, 2026-11-30, generated with Claude Opus 5.5

Intertidal beach profiles from the mean shoreline in CoastCam timestacks (pixel instruments), in the spirit of
Plant and Holman (1997) and Aarninkhof et al. (2003), but with 600 s timestacks instead of timex images.

For each timestack and one transect of its pixel instrument:
1. The nanopod water level at mid-record, converted from MWL to NAVD88 (+cfg['z_offset']), is the elevation zeta
   assigned to the mean shoreline. Wave setup is ignored for now, so zeta is too low by the setup at the shoreline.
2. The transect pixels (U, V) are rectified onto the horizontal plane z = zeta (utils_CIRN.dist_uv_to_xyz, with the
   calibration valid at that time from marconi_scan.calib_files). That gives x, y (UTM) and the horizontal distance s
   from the camera for every pixel; the transect is ordered by increasing s (landward to seaward).
3. Three cross-shore profiles are computed from the timestack I(t, s): the time-mean gray level, its standard
   deviation sigma(s), and the fraction of time wet p(s), where a pixel is wet when the color index
   (R - B) / (R + G + B) is below an Otsu (1979) threshold for that transect and timestack (sand is redder than
   water or foam).
4. If x_s(t) is the shoreline position (distance from the camera), a pixel at s is wet when x_s(t) <= s, so p(s) is the
   cumulative distribution of x_s. Four estimates of the mean shoreline position:
     wet_mean  mean of x_s:  s_a + integral from s_a to s_b of (1 - p) ds, between p = p_lo and p = p_hi
     wet_med   median of x_s: p = 0.5 (the up-crossing with the strongest land-to-sea contrast in p)
     std       landward-most peak of sigma(s). For a pixel that switches between a dry and a wet state that differ
               by dI, sigma^2 = dI^2 p (1 - p), largest at p = 0.5, so this is another estimate of the median.
     slim      shoreline intensity maximum (Plant and Holman, 1997): the maximum of the time-mean gray level within
               cfg['slim_win'] m of wet_med (or of std if wet_med is undefined).
   An estimate within cfg['edge_px'] pixels of either end of the transect is set to NaN (the shoreline may lie
   beyond the transect).

Each (x, y, zeta) is then one point on the beach. Over a tidal cycle, the points along a transect trace its profile.

References
Aarninkhof, S.G.J., Turner, I.L., Dronkers, T.D.T., Caljouw, M., Nipius, L., 2003. A video-based technique for
  mapping intertidal beach bathymetry. Coastal Engineering 49, 275-289. https://doi.org/10.1016/S0378-3839(03)00064-4
Otsu, N., 1979. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and
  Cybernetics 9, 62-66. https://doi.org/10.1109/TSMC.1979.4310076
Plant, N.G., Holman, R.A., 1997. Intertidal beach profile estimation using video images. Marine Geology 140, 1-24.
  https://doi.org/10.1016/S0025-3227(97)00019-4

Ri test (SegFormer *_runup.nc files): the .nc transect that matches the pixel-instrument transect is found by
comparing pixel coordinates; Ri(t) is mapped onto the same (oriented) pixel axis as the timestack, and both the Ri series
and a timestack waterline series (landward-most run of cfg['n_wet'] wet pixels in each frame) give the mean, median,
R2 (2% exceedance of the landward swash maxima), Rd2 and S = 4 std, in distance from the camera and, where there is a
contour DEM for the day, in elevation (NAVD88) with setup = mean(z) - water level (Holman, 1986; Stockdon et al., 2006).

Holman, R.A., 1986. Extreme value statistics for wave run-up on a natural beach. Coastal Engineering 9, 527-544.
  https://doi.org/10.1016/0378-3839(86)90002-5
Stockdon, H.F., Holman, R.A., Howd, P.A., Sallenger, A.H., 2006. Empirical parameterization of setup, swash, and
  runup. Coastal Engineering 53, 573-588. https://doi.org/10.1016/j.coastaleng.2005.12.005

Requires: numpy, pandas, scipy, opencv (cv2), xarray, netCDF4, rioxarray, matplotlib, and marconi_runup.py, marconi_scan.py, utils_CIRN.py
(and what they import) in the same folder.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import xarray as xr
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.integrate import trapezoid

import utils_CIRN
import marconi_runup as mr
import marconi_scan as ms

METHODS = ['wet_mean', 'wet_med', 'std', 'slim']

MWL = mr.RUNUP | {
    'z_offset': 0.105,        # (m) MWL -> NAVD88: 0 m MWL = 0.105 m NAVD88 (NOAA VDatum)
    'datum': 'NAVD88',
    'wl_col': 'water_level', 'hs_col': 'wh_4061',
    'hz': 2.,                 # timestack sample rate (Hz)
    'dark': 40.,              # mean gray (0-255) below which a timestack is skipped (night)
    'smooth_px': 9,           # running mean (px) along the transect for the cross-shore profiles
    'contrast_px': 30,        # half-window (px) for choosing the p = 0.5 crossing
    'p_lo': 0.05, 'p_hi': 0.95,   # limits of the wet_mean integral
    'std_frac': 0.3,          # sigma peaks lower than this fraction of max(sigma) are ignored
    'slim_win': (-5., 10.),   # (m) SLIM search window relative to wet_med (negative = landward)
    'edge_px': 10,            # estimates this close to the transect ends are NaN
    'n_wet': 5,               # wet pixels in a row that mark the instantaneous waterline (timestack series)
    't_med': 5,               # median filter (samples) on the timestack waterline series
    'max_match_px': 3.,       # median pixel distance for a .nc transect to match the .pix transect
    'colors': {'wet_mean': '#1f77b4', 'wet_med': '#2ca02c', 'std': '#d62728', 'slim': '#9467bd'},
    'sand': '#b8915a'}


# ------------------------------------------------------------------ helpers
def seconds(t):
    """Times as float seconds since 2000-01-01 (avoids datetime resolution mismatches)."""
    return (pd.to_datetime(t) - pd.Timestamp('2000-01-01')) / pd.Timedelta('1s')


def interp_waves(t, waves, cfg=MWL):
    """Nanopod water level (converted to NAVD88) and Hs at time t; NaN outside the record."""
    tw = seconds(waves.time)
    ts = seconds(pd.DatetimeIndex([t]))[0]
    wl = np.interp(ts, tw, waves[cfg['wl_col']], left=np.nan, right=np.nan) + cfg['z_offset']
    hs = np.interp(ts, tw, waves[cfg['hs_col']], left=np.nan, right=np.nan)
    return wl, hs


def otsu(x, nbins=256):
    """Otsu (1979) threshold of the finite values of x."""
    h, e = np.histogram(x[np.isfinite(x)], nbins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    hc = np.cumsum(h * c)
    m0 = hc / np.maximum(w0, 1)
    m1 = (hc[-1] - hc) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def read_transect(r, transect, cam_set, png_dir, yaml_dir, cfg=MWL):
    """Timestack of one transect (time, pixel, RGB as float 0-255) and its pixels U, V, split with the ShoreScan
    routines (marconi_runup.split_pix, split_stack; files are reused if they exist). Also returns the .pix path."""
    pix, rev = mr.pix_for(r, cam_set)
    U, V = mr.split_pix(pix, yaml_dir, rev, cfg)[transect]
    png = mr.split_stack(r.path, pix, png_dir, rev, cfg)[transect]
    I = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB).astype(float)
    return I, U, V, pix


def rectify(U, V, io, eo, z):
    """x, y (UTM) and horizontal distance s from the camera of pixels U, V on the plane at elevation z."""
    xyz = utils_CIRN.dist_uv_to_xyz(io, eo, U, V, 'z', z)
    return xyz[:, 0], xyz[:, 1], np.hypot(xyz[:, 0] - eo['x'], xyz[:, 1] - eo['y'])


# ------------------------------------------------------------------ shoreline estimates
def shoreline(I, s, cfg=MWL):
    """Mean-shoreline estimates from the timestack I (time, pixel, RGB) of one transect with pixels ordered by
    increasing s (landward to seaward). Returns the cross-shore profiles (DataFrame: s, gray, sd, p) and a dict with
    the Otsu threshold and the fractional pixel index i_<method> of each estimate (NaN if undefined)."""
    k, n = cfg['smooth_px'], len(s)
    g = I.mean(2)
    ci = (I[..., 0] - I[..., 2]) / (I.sum(2) + 1.)
    thr = otsu(ci)
    pr = pd.DataFrame(dict(s=s, gray=uniform_filter1d(g.mean(0), k), sd=uniform_filter1d(g.std(0), k),
                           p=uniform_filter1d((ci < thr).mean(0), k)))
    p, idx = pr.p.values, np.arange(n)
    est = {'ci_thr': thr} | {f'i_{m}': np.nan for m in METHODS}

    # median: p = 0.5 up-crossing with the largest land-to-sea contrast in p
    up = np.where((p[:-1] < 0.5) & (p[1:] >= 0.5))[0]
    if len(up):
        w = cfg['contrast_px']
        j = up[np.argmax([p[j + 1:j + 1 + w].mean() - p[max(j - w, 0):j + 1].mean() for j in up])]
        est['i_wet_med'] = j + (0.5 - p[j]) / (p[j + 1] - p[j])
        # mean: s_a + integral (1 - p) ds between p_lo (landward) and p_hi (seaward) of the median
        a = np.where(p[:j + 1] <= cfg['p_lo'])[0]
        b = np.where(p[j + 1:] >= cfg['p_hi'])[0]
        if len(a) and len(b):
            a, b = a[-1], j + 1 + b[0]
            sm = s[a] + trapezoid(1 - p[a:b + 1], s[a:b + 1])
            est['i_wet_mean'] = np.interp(sm, s, idx)

    # std: landward-most peak of sigma above std_frac * max
    pk, _ = find_peaks(pr.sd.values, height=cfg['std_frac'] * pr.sd.max())
    if len(pk):
        est['i_std'] = float(pk[0])

    # SLIM: max of the mean gray level near the median (or the std peak)
    ref = est['i_wet_med'] if np.isfinite(est['i_wet_med']) else est['i_std']
    if np.isfinite(ref):
        s0 = np.interp(ref, idx, s)
        win = (s >= s0 + cfg['slim_win'][0]) & (s <= s0 + cfg['slim_win'][1])
        if win.any():
            est['i_slim'] = float(idx[win][np.argmax(pr.gray.values[win])])

    for m in METHODS:
        if not cfg['edge_px'] <= est[f'i_{m}'] <= n - 1 - cfg['edge_px']:
            est[f'i_{m}'] = np.nan
    return pr, est


# ------------------------------------------------------------------ driver
def process(ts, transect, cam_set, calib_table, calib_dir, waves, png_dir, yaml_dir, out_csv, cfg=MWL,
            fig_dir=None, fig_every=0):
    """Mean-shoreline points for one transect of every timestack in ts (from marconi_runup.list_timestacks), saved to
    out_csv. status: ok, no_calib, no_wl (outside the nanopod record), dark, width (timestack and .pix disagree).
    With fig_dir and fig_every > 0, a diagnostic figure for every fig_every-th processed timestack."""
    rows, cal, k = [], {}, 0
    for r in ts.itertuples():
        rec = dict(start=r.time, station=r.station, camera=r.camera, transect=transect, file=Path(r.path).name)
        eo_f, io_f = ms.calib_files(calib_table, r.time, r.station, r.camera)
        if eo_f is None:
            rows.append(rec | {'status': 'no_calib'})
            continue
        I, U, V, pix = read_transect(r, transect, cam_set, png_dir, yaml_dir, cfg)
        tmid = r.time + pd.Timedelta(seconds=I.shape[0] / cfg['hz'] / 2)
        wl, hs = interp_waves(tmid, waves, cfg)
        rec |= dict(time=tmid, wl=wl, Hs=hs, eo_file=eo_f, io_file=io_f, pix_file=pix.name, gray=I.mean())
        if np.isnan(wl):
            rows.append(rec | {'status': 'no_wl'})
            continue
        if I.mean() < cfg['dark']:
            rows.append(rec | {'status': 'dark'})
            continue
        if I.shape[1] != len(U):
            rows.append(rec | {'status': 'width'})
            continue
        if eo_f not in cal:
            cal[eo_f] = (ms.read_yaml(Path(calib_dir, io_f)), ms.read_yaml(Path(calib_dir, eo_f)))
        io, eo = cal[eo_f]
        x, y, s = rectify(U, V, io, eo, wl)
        if s[0] > s[-1]:                                     # landward (near the camera) first
            I, x, y, s = I[:, ::-1], x[::-1], y[::-1], s[::-1]
        pr, est = shoreline(I, s, cfg)
        idx = np.arange(len(s))
        rec |= {'status': 'ok', 'ci_thr': est['ci_thr'], 's_min': s[0], 's_max': s[-1]}
        for m in METHODS:
            i = est[f'i_{m}']
            rec |= {f'i_{m}': i, f's_{m}': np.interp(i, idx, s), f'x_{m}': np.interp(i, idx, x),
                    f'y_{m}': np.interp(i, idx, y)}
        rows.append(rec)
        if fig_dir is not None and fig_every and k % fig_every == 0:
            plot_stack(Path(fig_dir, f"{rec['file'].rsplit('.', 1)[0]}_transect{transect}.png"), I, pr, rec, cfg)
        k += 1
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, float_format='%.4f')
    return df


def contour_profile(rec, transect, cam_set, calib_dir, yaml_dir, dem_dir, cfg=MWL):
    """The transect traced onto the contour DEM of rec's day (marconi_runup.pix_profile, NAVD88): DataFrame with
    s (m from camera) and z, or None if there is no DEM. rec: a processed row (needs time, station, camera,
    eo_file, io_file)."""
    dem = mr.read_dem(dem_dir, pd.Timestamp(rec.time).floor('D'), cfg)
    if dem is None:
        return None
    pix, rev = mr.pix_for(rec, cam_set)
    U, V = mr.split_pix(pix, yaml_dir, rev, cfg)[transect]
    io, eo = ms.read_yaml(Path(calib_dir, rec.io_file)), ms.read_yaml(Path(calib_dir, rec.eo_file))
    return mr.pix_profile(U, V, io, eo, dem, cfg).sort_values('s')


def day_fits(df, cfg=MWL):
    """Per day and method: number of points, z range, and least-squares beach slope -dz/ds (1/m) of the
    (s, zeta) points."""
    ok = df[df.status == 'ok'].assign(day=lambda d: pd.to_datetime(d.time).dt.floor('D'))
    rows = []
    for (d, m), g in ok.melt(id_vars=['day', 'wl'], value_vars=[f's_{m}' for m in METHODS]).dropna().groupby(
            ['day', 'variable']):
        sl = -np.polyfit(g.value, g.wl, 1)[0] if len(g) > 2 else np.nan
        rows.append(dict(day=d, method=m[2:], n=len(g), z_min=g.wl.min(), z_max=g.wl.max(), slope=sl))
    return pd.DataFrame(rows).pivot(index='day', columns='method', values=['n', 'slope'])


# ------------------------------------------------------------------ figures
def plot_stack(path, I, pr, rec, cfg=MWL):
    """a. timestack (s from the camera across, time down) with the estimates; b. cross-shore profiles of time-mean
    gray level, its standard deviation, and the fraction of time wet."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, gridspec_kw={'height_ratios': [1.6, 1]})
    t = np.arange(I.shape[0]) / cfg['hz']
    a.pcolormesh(pr.s, t[::2], I[::2].astype(np.uint8), shading='nearest', rasterized=True)
    a.invert_yaxis()
    a.set_ylabel('Time (s)')
    b.plot(pr.s, pr.gray / 255, c='k', lw=1, label='Mean gray / 255')
    b.plot(pr.s, pr.sd / pr.sd.max(), c='0.5', lw=1, label='$\\sigma$ / max($\\sigma$)')
    b.plot(pr.s, pr.p, c=cfg['colors']['wet_med'], lw=1, ls='--', label='Fraction wet $p$')
    for m in METHODS:
        v = rec[f's_{m}']
        if np.isfinite(v):
            a.axvline(v, c=cfg['colors'][m], lw=1.2)
            b.axvline(v, c=cfg['colors'][m], lw=1.2, label=f'{m} ({v:.1f} m)')
    b.set_ylim(0, 1.05)
    b.set_xlabel('Distance from camera (m)')
    b.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
    a.set_title(f"{rec['station']} {rec['camera']} transect {rec['transect']}  {pd.Timestamp(rec['time']):%Y-%m-%d %H:%M}"
                f" UTC  water level {rec['wl']:.2f} m {cfg['datum']}, $H_s$ {rec['Hs']:.2f} m", fontsize=9)
    for ax, lab in zip((a, b), 'ab'):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11,
                bbox=dict(fc='w', ec='none', alpha=0.7, pad=1))
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_day(path, df, day, cfg=MWL, prof=None, ndays=1, slim=None):
    """a. Assigned elevation (water level, NAVD88) vs distance from the camera for each method: points from day
    (filled) and +/- ndays (open), with the contour-DEM profile prof of day (DataFrame s, z) if given;
    b. the estimates and the water level vs time over the same days."""
    day = pd.Timestamp(day).floor('D')
    ok = df[df.status == 'ok'].copy()
    ok['time'] = pd.to_datetime(ok.time)
    ok = ok[(ok.time >= day - pd.Timedelta(days=ndays)) & (ok.time < day + pd.Timedelta(days=ndays + 1))]
    today = ok.time.dt.floor('D') == day
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [1.4, 1]})
    if prof is not None:
        a.plot(prof.s, prof.z, c=cfg['sand'], lw=2.5, alpha=0.8, label=f'Contour DEM {day:%Y-%m-%d}')
    for m in METHODS:
        c = cfg['colors'][m]
        a.plot(ok[f's_{m}'][~today], ok.wl[~today], 'o', ms=4, mfc='none', mec=c, alpha=0.6)
        g = ok[today].dropna(subset=[f's_{m}'])
        lab = m
        if len(g) > 2:
            lab += f', slope {-np.polyfit(g[f"s_{m}"], g.wl, 1)[0]:.3f}'
        a.plot(g[f's_{m}'], g.wl, 'o', ms=5, c=c, label=lab)
        b.plot(ok.time, ok[f's_{m}'], '.', ms=5, c=c)
    a.set_xlabel('Distance from camera (m)')
    a.set_ylabel(f"Water level (m, {cfg['datum']})")
    a.legend(fontsize=7, loc='upper right', title=f'filled: {day:%Y-%m-%d}; open: ±{ndays} d', title_fontsize=7)
    if slim is not None:
        a.set_xlim(slim)
        b.set_ylim(slim)
    b.invert_yaxis()
    b.set_ylabel('Distance from camera (m)')
    b.set_xlabel('Time (UTC)')
    bb = b.twinx()
    w = df.dropna(subset=['wl']).assign(time=lambda d: pd.to_datetime(d.time))
    w = w[(w.time >= ok.time.min()) & (w.time <= ok.time.max())] if len(ok) else w.iloc[:0]
    bb.plot(w.time, w.wl, c='0.6', lw=1)
    bb.set_ylabel(f"Water level (m, {cfg['datum']}, gray)")
    b.axvspan(day, day + pd.Timedelta('1D'), color='0.93', zorder=0)
    for ax, lab in zip((a, b), 'ab'):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11)
    t = ok.iloc[0] if len(ok) else None
    if t is not None:
        a.set_title(f"{t.station} {t.camera} transect {t.transect}", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(path, df, method='wet_mean', cfg=MWL):
    """a. All estimates vs time; b. assigned elevation vs distance from the camera for one method, colored by day."""
    ok = df[df.status == 'ok'].assign(time=lambda d: pd.to_datetime(d.time))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 8))
    for m in METHODS:
        a.plot(ok.time, ok[f's_{m}'], '.', ms=4, c=cfg['colors'][m], label=m)
    a.invert_yaxis()
    a.set_ylabel('Distance from camera (m)')
    a.set_xlabel('Time (UTC)')
    a.legend(fontsize=7, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False)
    d = (ok.time - ok.time.min()) / pd.Timedelta('1D')
    sc = b.scatter(ok[f's_{method}'], ok.wl, c=d, s=10, cmap='viridis')
    fig.colorbar(sc, ax=b, label=f'Days since {ok.time.min():%Y-%m-%d}')
    b.set_xlabel('Distance from camera (m)')
    b.set_ylabel(f"Water level (m, {cfg['datum']})")
    b.set_title(f'Points from {method}', fontsize=9)
    for ax, lab in zip((a, b), 'ab'):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ Ri test (SegFormer *_runup.nc)
def parse_name(f):
    """Start time, station, camera and transect from a name like
    1733054400.Sun.Dec.01_12_00_00.GMT.2024.CACO03.c1.ras_transect20_runup.nc"""
    p = Path(f).name.split('.')
    return dict(nc_file=Path(f).name, start=pd.to_datetime(int(p[0]), unit='s'), station=p[6], camera=p[7],
                nc_transect=p[8].split('_')[1])


def read_nc(f):
    """Ri (pixel index), time (s from start) and the transect pixels U, V of a runup file."""
    nc = xr.open_dataset(f)
    Ri, T = nc['Ri'].values.astype(float), nc['T'].values
    U, V = nc['U_transect'].values.astype(float), nc['V_transect'].values.astype(float)
    nc.close()
    return Ri, (T - T[0]) / np.timedelta64(1, 's'), U, V


def map_pixels(Un, Vn, U, V):
    """For each .nc pixel, the index of the nearest (U, V) pixel of the transect, and the distances (px)."""
    d = np.hypot(Un[:, None] - U[None, :], Vn[:, None] - V[None, :])
    j = d.argmin(1)
    return j.astype(float), d[np.arange(len(Un)), j]


def nc_transects(nc_dir, camera, transect, cam_set, yaml_dir, cfg=MWL):
    """Each .nc transect name of the camera with its file count and the median pixel distance between its pixels
    (first file) and the pixel-instrument transect valid at that time; match = distance <= cfg['max_match_px']."""
    files = pd.DataFrame([parse_name(f) for f in Path(nc_dir).glob(f'*.{camera}.ras_transect*_runup.nc')])
    rows = []
    for name, g in files.groupby('nc_transect'):
        r = g.sort_values('start').iloc[0]
        pix, rev = mr.pix_for(pd.Series(dict(time=r.start, station=r.station, camera=camera)), cam_set)
        U, V = mr.split_pix(pix, yaml_dir, rev, cfg)[transect]
        _, _, Un, Vn = read_nc(Path(nc_dir, r.nc_file))
        d = np.median(map_pixels(Un, Vn, U, V)[1])
        rows.append(dict(nc_transect=name, n_files=len(g), first=g.start.min(), last=g.start.max(),
                         pix_file=pix.name, median_px=d, match=d <= cfg['max_match_px']))
    return pd.DataFrame(rows).sort_values('median_px').reset_index(drop=True)


def pair_files(nc_dir, camera, names, ts, qa=None, tol='60s'):
    """.nc files of the matching transect names paired with the timestack (row of ts) that starts within tol."""
    f = pd.DataFrame([parse_name(p) for n in names for p in Path(nc_dir).glob(f'*.{camera}.ras_{n}_runup.nc')])
    f = f.sort_values('start')
    t = ts[ts.camera == camera].rename(columns={'time': 'ts_time'}).sort_values('ts_time')
    f = pd.merge_asof(f, t[['ts_time', 'path']], left_on='start', right_on='ts_time', direction='nearest',
                      tolerance=pd.Timedelta(tol))
    if qa is not None:
        f = f.merge(qa[['file', 'good', 'fail']].rename(columns={'file': 'nc_file'}), on='nc_file', how='left')
    return f.reset_index(drop=True)


def waterline(I, thr, cfg=MWL):
    """Fractional pixel index of the instantaneous waterline in each frame: the landward-most pixel that starts a run of
    cfg['n_wet'] wet pixels (color index below thr), median filtered in time; NaN if none."""
    ci = (I[..., 0] - I[..., 2]) / (I.sum(2) + 1.)
    n = cfg['n_wet']
    run = uniform_filter1d((ci < thr).astype(float), n, axis=1, origin=-(n // 2)) > 0.999
    j = np.where(run.any(1), run.argmax(1), -1).astype(float)
    j[j < 0] = np.nan
    return median_filter(j, cfg['t_med'], mode='nearest')


def swash_extrema(z):
    """Maxima and minima of z between successive zero up-crossings of z - mean(z), NaNs dropped."""
    z = z[np.isfinite(z)]
    zp = z - z.mean()
    up = np.where((zp[:-1] < 0) & (zp[1:] >= 0))[0] + 1
    seg = list(zip(up[:-1], up[1:]))
    return np.array([z[a:b].max() for a, b in seg]), np.array([z[a:b].min() for a, b in seg])


def series_stats(p, v):
    """mean, median, R2, Rd2, S, number of events and valid fraction of a series where up (landward) is larger
    (elevation, or minus distance from the camera); prefixed with p."""
    ok = np.isfinite(v)
    if ok.sum() < 20:
        return {f'{p}_valid': ok.mean()}
    mx, mn = swash_extrema(v)
    return {f'{p}_mean': v[ok].mean(), f'{p}_med': np.median(v[ok]),
            f'{p}_R2': np.percentile(mx, 98) if len(mx) else np.nan,
            f'{p}_Rd2': np.percentile(mn, 2) if len(mn) else np.nan,
            f'{p}_S': 4 * v[ok].std(), f'{p}_n': len(mx), f'{p}_valid': ok.mean()}


def compare_ri(pr_row, transect, cam_set, calib_table, calib_dir, waves, png_dir, yaml_dir, nc_dir, dem_dir=None,
               cfg=MWL, dems=None, fig_path=None):
    """One paired .nc file and timestack: the timestack estimates (s_<method>), and statistics of the Ri and timestack
    waterline series as minus distance from the camera (ri_*, ts_*: R2 is the landward 2% position, as -s) and, with a
    DEM for the day, as elevation (zri_*, zts_*, NAVD88). dems: dict cache {day: (dem or None)}."""
    r = pr_row
    rec = r.to_dict()
    if pd.isna(r.path):
        return rec | {'status': 'no_timestack'}
    eo_f, io_f = ms.calib_files(calib_table, r.ts_time, r.station, r.camera)
    if eo_f is None:
        return rec | {'status': 'no_calib'}
    tsr = pd.Series(dict(time=r.ts_time, station=r.station, camera=r.camera, path=r.path))
    I, U, V, pix = read_transect(tsr, transect, cam_set, png_dir, yaml_dir, cfg)
    tmid = r.ts_time + pd.Timedelta(seconds=I.shape[0] / cfg['hz'] / 2)
    wl, hs = interp_waves(tmid, waves, cfg)
    rec |= dict(time=tmid, wl=wl, Hs=hs, gray=I.mean(), eo_file=eo_f)
    if np.isnan(wl) or I.mean() < cfg['dark'] or I.shape[1] != len(U):
        return rec | {'status': 'no_wl' if np.isnan(wl) else 'dark' if I.mean() < cfg['dark'] else 'width'}
    io, eo = ms.read_yaml(Path(calib_dir, io_f)), ms.read_yaml(Path(calib_dir, eo_f))
    x, y, s = rectify(U, V, io, eo, wl)
    if s[0] > s[-1]:
        I, U, V, x, y, s = I[:, ::-1], U[::-1], V[::-1], x[::-1], y[::-1], s[::-1]
    idx = np.arange(len(s))
    pr, est = shoreline(I, s, cfg)
    for m in METHODS:
        rec[f's_{m}'] = np.interp(est[f'i_{m}'], idx, s)
    # Ri on the same pixel axis and time base
    Ri, tn, Un, Vn = read_nc(Path(nc_dir, r.nc_file))
    jmap, dpx = map_pixels(Un, Vn, U, V)
    jr = np.interp(Ri, np.arange(len(jmap)), jmap)
    jr[~np.isfinite(Ri)] = np.nan
    t = np.arange(I.shape[0]) / cfg['hz']
    f = np.isfinite(jr)
    jr = np.interp(t, tn[f], jr[f], left=np.nan, right=np.nan) if f.sum() > 1 else np.full(len(t), np.nan)
    jt = waterline(I, est['ci_thr'], cfg)
    sr, st = np.interp(jr, idx, s), np.interp(jt, idx, s)
    sr[np.isnan(jr)], st[np.isnan(jt)] = np.nan, np.nan
    b = np.isfinite(sr) & np.isfinite(st)
    rec |= dict(match_px=np.median(dpx), corr=np.corrcoef(sr[b], st[b])[0, 1] if b.sum() > 20 else np.nan,
                rms_diff=np.sqrt(np.mean((sr[b] - st[b]) ** 2)) if b.sum() else np.nan)
    rec |= {k: -v if k.split('_')[1] in ('mean', 'med', 'R2', 'Rd2') else v
            for k, v in (series_stats('ri', -sr) | series_stats('ts', -st)).items()}
    # elevations on the day's contour DEM
    z = None
    if dem_dir is not None:
        day = tmid.floor('D')
        if dems is None or day not in dems:
            dem = mr.read_dem(dem_dir, day, cfg)
            dems = {} if dems is None else dems
            dems[day] = dem
        if dems[day] is not None:
            z = mr.pix_profile(U, V, io, eo, dems[day], cfg).z.values
            zr, zt = np.interp(jr, idx, z), np.interp(jt, idx, z)
            zr[np.isnan(jr)], zt[np.isnan(jt)] = np.nan, np.nan
            rec |= series_stats('zri', zr) | series_stats('zts', zt)
            rec |= {'setup_ri': rec.get('zri_mean', np.nan) - wl, 'setup_ts': rec.get('zts_mean', np.nan) - wl}
    rec['status'] = 'ok'
    if fig_path is not None:
        plot_ri(fig_path, I, s, t, sr, st, rec, cfg)
    return rec


def plot_ri(path, I, s, t, sr, st, rec, cfg=MWL):
    """a. timestack (landward left) with the Ri (white) and timestack (black) waterlines and mean positions;
    b. the two waterline series."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [1.6, 1]})
    a.pcolormesh(s, t[::2], I[::2].astype(np.uint8), shading='nearest', rasterized=True)
    a.plot(sr, t, c='w', lw=0.6, label='Ri')
    a.plot(st, t, c='k', lw=0.6, label='Timestack')
    for v, c, ls in [(rec.get('ri_mean'), 'w', '-'), (rec.get('ts_mean'), 'k', '-'),
                     (rec['s_wet_mean'], cfg['colors']['wet_mean'], '--')]:
        if v is not None and np.isfinite(v):
            a.axvline(v, c=c, ls=ls, lw=1.2)
    a.invert_yaxis()
    a.set_xlim(np.nanmin(np.r_[sr, st]) - 10, np.nanmax(np.r_[sr, st]) + 15)
    a.set_xlabel('Distance from camera (m)')
    a.set_ylabel('Time (s)')
    b.plot(t, sr, c='0.5', lw=0.8, label=f"Ri: mean {rec.get('ri_mean', np.nan):.1f} m, $R_{{2\\%}}$ {rec.get('ri_R2', np.nan):.1f} m")
    b.plot(t, st, c='k', lw=0.8, label=f"Timestack: mean {rec.get('ts_mean', np.nan):.1f} m, $R_{{2\\%}}$ {rec.get('ts_R2', np.nan):.1f} m")
    b.axhline(rec['s_wet_mean'], c=cfg['colors']['wet_mean'], ls='--', lw=1, label=f"wet_mean {rec['s_wet_mean']:.1f} m")
    b.invert_yaxis()
    b.set_xlim(0, t[-1])
    b.set_xlabel('Time since start (s)')
    b.set_ylabel('Waterline, distance from camera (m)')
    b.legend(fontsize=7, loc='lower right')
    a.set_title(f"{rec['station']} {rec['camera']} {rec['nc_transect']}  {pd.Timestamp(rec['time']):%Y-%m-%d %H:%M} UTC  "
                f"water level {rec['wl']:.2f} m {cfg['datum']}  r = {rec['corr']:.2f}", fontsize=9)
    for ax, lab in zip((a, b), 'ab'):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11,
                bbox=dict(fc='w', ec='none', alpha=0.7, pad=1))
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ri_skill(df):
    """Bias and rms (m) of the timestack estimates against the Ri series: positions vs ri_mean (wet_mean, ts_mean)
    or ri_med (wet_med, std, slim, ts_med), runup positions, and elevations where available."""
    ok = df[df.status == 'ok']
    pairs = [('s_wet_mean', 'ri_mean'), ('ts_mean', 'ri_mean'), ('s_wet_med', 'ri_med'), ('ts_med', 'ri_med'),
             ('s_std', 'ri_med'), ('s_slim', 'ri_med'), ('ts_R2', 'ri_R2'), ('ts_Rd2', 'ri_Rd2'), ('ts_S', 'ri_S'),
             ('zts_mean', 'zri_mean'), ('zts_R2', 'zri_R2'), ('zts_Rd2', 'zri_Rd2'), ('zts_S', 'zri_S'),
             ('setup_ts', 'setup_ri')]
    rows = []
    for a, b in pairs:
        if a in ok and b in ok:
            e = (ok[a] - ok[b]).dropna()
            rows.append(dict(estimate=a, reference=b, n=len(e), bias=e.mean(), rms=np.sqrt((e ** 2).mean()),
                             r=ok[[a, b]].dropna().corr().iloc[0, 1] if len(e) > 2 else np.nan))
    return pd.DataFrame(rows)


def plot_ri_summary(path, df, cfg=MWL):
    """a. Timestack mean-shoreline estimates vs the Ri mean (1:1 line); b. R2, Rd2 positions, timestack vs Ri;
    c. elevations R2, mean (and setup) timestack vs Ri where there is a DEM."""
    ok = df[df.status == 'ok']
    hasz = 'zri_mean' in ok and ok.zri_mean.notna().any()
    fig, axs = plt.subplots(1, 3 if hasz else 2, figsize=(13 if hasz else 9, 4.6))
    a, b = axs[0], axs[1]
    for m in METHODS:
        a.plot(ok.ri_mean, ok[f's_{m}'], 'o', ms=4, c=cfg['colors'][m], label=m)
    a.plot(ok.ri_mean, ok.ts_mean, 'x', ms=5, c='k', label='ts_mean')
    for k, mk, lab in [('R2', 'o', '$R_{2\\%}$'), ('Rd2', 's', '$R_{d,2\\%}$'), ('mean', 'x', 'mean')]:
        b.plot(ok[f'ri_{k}'], ok[f'ts_{k}'], mk, ms=4, mfc='none', label=lab)
    a.set_xlabel('Ri mean (m from camera)')
    a.set_ylabel('Timestack estimate (m from camera)')
    b.set_xlabel('Ri (m from camera)')
    b.set_ylabel('Timestack waterline (m from camera)')
    if hasz:
        c = axs[2]
        for k, mk, lab in [('R2', 'o', '$R_{2\\%}$'), ('Rd2', 's', '$R_{d,2\\%}$'), ('mean', 'x', 'mean')]:
            c.plot(ok[f'zri_{k}'], ok[f'zts_{k}'], mk, ms=4, mfc='none', label=lab)
        c.set_xlabel(f"Ri on contour DEM (m, {cfg['datum']})")
        c.set_ylabel(f"Timestack on contour DEM (m, {cfg['datum']})")
    for ax, lab in zip(axs, 'abc'):
        lo, hi = ax.get_xlim()
        lo, hi = min(lo, ax.get_ylim()[0]), max(hi, ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], c='0.6', lw=0.8, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.legend(fontsize=7, loc='lower right')
        ax.text(0.02, 0.98, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
