"""
marconi_runup_plots.py
csherwood@usgs.gov, 2026-11-17, generated with Claude Opus 5.5

Figures of the timestack waterline excursion on the DEM profiles, from the outputs of marconi_runup.py
(runup_excursion.csv, runup_profiles.csv): one figure per valid timestack and transect, in one folder per transect,
with fixed axes for each transect so that slopes look the same in every figure. Animate the folders with the
separate script animate_pngs.py (run from a command prompt, not in the notebook).

Each figure shows the day's DEM profile (light brown), the range of the waterline from its minimum to its maximum
(blue, along the profile), the 98th percentile waterline elevation (dot), and the water level (dashed, with the water
below it shaded). When the waterline ran past the landward (or seaward) edge of the DEM profile often enough that the
98% elevation (or max, min) is beyond it, the value is only known to be above (below) the DEM edge: the blue band
ends at the edge with an arrowhead, the 98% marker is an open triangle at the edge, and the text gives '> z' and the
fraction of time the waterline was beyond the edge (see marconi_runup.excursion).

Distance is measured along a fixed line for each camera and transect (the principal axis of all of its profile points),
positive seaward from the most landward profile point, so the ocean is on the right and the distance is the same
across calibration periods even if the camera position changed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import marconi_runup as mr


PLOT = {'transects': {'c1': [3, 4, 5, 6], 'c2': [0, 1, 2]},
        'hs_col': 'wh_4061',       # significant wave height column of the nanopod wave file
        'margin_s': 10.,           # distance (m) shown beyond the extreme waterline positions
        'margin_z': 0.5,           # elevation (m) shown beyond the extreme waterline elevations
        'pct': (1, 99),            # percentiles of waterline positions and elevations used for the axis limits
        'figsize': (9, 4.5),
        'dpi': 120,
        'datum': 'NAVD88',         # vertical datum of the profiles and water levels in runup_excursion.csv
        'sand': '#b8915a', 'sand_fill': '#efe3cc', 'water': '#1f6fb4', 'water_fill': '#d6e8f5'}


def load_results(out_dir, waves, cfg=PLOT):
    """Valid results (status ok) with the profile key and Hs interpolated from the nanopod waves table
    (time, cfg['hs_col']), and the profiles."""
    res = pd.read_csv(Path(out_dir, 'runup_excursion.csv'))
    res = res[res.status == 'ok'].copy()
    res['time'] = pd.to_datetime(res.time, format='mixed')
    res['transect'] = res.transect.astype(int)
    res['key'] = [f'{t:%Y-%m-%d}|{e}|{Path(p).stem}|{n}' for t, e, p, n in
                  zip(res.time.dt.floor('D'), res.eo_file, res.pix_file, res.transect)]
    w = waves.sort_values('time')
    res['Hs'] = np.interp(mr.ns(res.time), mr.ns(w.time), w[cfg['hs_col']])
    prof = pd.read_csv(Path(out_dir, 'runup_profiles.csv'))
    return res.sort_values('time').reset_index(drop=True), prof


def transect_frame(prof, cam, tn):
    """Origin and seaward unit vector of a fixed line for one camera and transect, from all its profile points."""
    p = prof[(prof.camera == cam) & (prof.transect == tn) & prof.z.notna()]
    xy = p[['x', 'y']].values
    m = xy.mean(0)
    d = np.linalg.svd(xy - m)[2][0]
    d *= -np.sign(np.corrcoef((xy - m) @ d, p.z)[0, 1])      # seaward = toward lower elevations
    return m + d * ((xy - m) @ d).min(), d


def along(x, y, frame):
    o, d = frame
    return (np.column_stack([x, y]) - o) @ d


def limits(rows, frame, cfg=PLOT):
    """Fixed axis limits for one transect from the waterline positions and elevations of all its timestacks."""
    s = np.r_[along(rows.x_min, rows.y_min, frame), along(rows.x_max, rows.y_max, frame)]
    z = np.r_[rows.z_min, rows.z_max]
    s0, s1 = np.nanpercentile(s, cfg['pct'])
    z0, z1 = np.nanpercentile(z, cfg['pct'])
    return (s0 - cfg['margin_s'], s1 + cfg['margin_s']), (z0 - cfg['margin_z'], z1 + cfg['margin_z'])


def plot_one(path, r, p, frame, lims, cfg=PLOT):
    """One timestack and transect: r is a row of the results, p its profile."""
    s, z = along(p.x, p.y, frame), p.z.values
    o = np.argsort(s)
    s, z = s[o], z[o]
    sa, sb = sorted([along(r.x_min, r.y_min, frame)[0], along(r.x_max, r.y_max, frame)[0]])
    sw = (s >= sa) & (s <= sb)
    fig, ax = plt.subplots(figsize=cfg['figsize'])
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.97)   # fixed, so all frames are the same size
    ax.fill_between(s, z, lims[1][0], color=cfg['sand_fill'], lw=0)
    ax.plot(s, z, c=cfg['sand'], lw=2, label='DEM profile')
    wet = z < r.water_level
    ax.fill_between(s, z, r.water_level, where=wet, color=cfg['water_fill'], lw=0)
    s_wl = s[np.argmax(wet)] if wet.any() else lims[0][1]
    ax.plot([s_wl, lims[0][1]], [r.water_level] * 2, c=cfg['water'], ls='--', lw=1, label='water level')
    ax.plot(np.r_[sa, s[sw], sb], np.r_[r.z_max, z[sw], r.z_min], c=cfg['water'], lw=6, alpha=0.7,
            solid_capstyle='butt', label='waterline, min to max')
    if not np.isfinite(r.z_max):           # censored: beyond the landward DEM edge
        ax.plot(sa, z[sw][0] if sw.any() else r.z_dem_top, '<', ms=10, c=cfg['water'])
    if not np.isfinite(r.z_min):           # censored: beyond the seaward DEM edge
        ax.plot(sb, z[sw][-1] if sw.any() else r.z_dem_bot, '>', ms=10, c=cfg['water'])
    if np.isfinite(r.z_p98):
        k = np.argsort(z[sw])
        s98 = np.interp(r.z_p98, z[sw][k], s[sw][k]) if sw.sum() > 1 else np.nan
        ax.plot(s98, r.z_p98, 'o', ms=8, mfc=cfg['water'], mec='k', label='98% elevation')
        t98 = f'98% elevation {r.z_p98:.2f} m'
    else:
        ax.plot(sa, r.z_dem_top, '^', ms=9, mfc='w', mec='k', label='98% above DEM edge')
        t98 = f'98% elevation > {r.z_dem_top:.2f} m'
    if r.frac_land > 0:
        t98 += f'\nBeyond landward DEM edge {100 * r.frac_land:.0f}% of time'
    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_xlabel('Distance along transect, seaward (m)')
    ax.set_ylabel(f"Elevation (m, {cfg['datum']})")
    ax.legend(loc='lower left', fontsize=8)
    w, h = ax.get_window_extent().width, ax.get_window_extent().height
    ve = (np.ptp(lims[0]) / w) / (np.ptp(lims[1]) / h)
    ax.text(0.98, 0.97, f"{r.camera} transect {r.transect}\n{r.time:%Y-%m-%d %H:%M} UTC\n"
            f"Beach-face slope {r.beta_swash:.3f}\n$H_s$ {r.Hs:.2f} m\n"
            f"{t98}\nVertical exaggeration {ve:.0f}x",
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox={'fc': 'w', 'ec': '0.7', 'alpha': 0.9})
    fig.savefig(path, dpi=cfg['dpi'])
    plt.close(fig)
    return path


def plot_transect(res, prof, cam, tn, plot_dir, cfg=PLOT, t0=None, t1=None):
    """Figures for all timestacks of one camera and transect (optionally only t0 to t1, with the axis limits still
    from the whole record) in plot_dir/<camera>_t<transect>/. Returns the figure paths, in time order."""
    rows = res[(res.camera == cam) & (res.transect == tn)]
    if rows.empty:
        return []
    frame = transect_frame(prof, cam, tn)
    lims = limits(rows, frame, cfg)
    d = Path(plot_dir, f'{cam}_t{tn}')
    d.mkdir(parents=True, exist_ok=True)
    if t0 is not None:
        rows = rows[(rows.time >= pd.Timestamp(t0)) & (rows.time < pd.Timestamp(t1) + pd.Timedelta('1D'))]
    pg = prof.groupby('key')
    return [plot_one(d / f'{cam}_t{tn}_{r.time:%Y%m%d_%H%M}.png', r, pg.get_group(r.key), frame, lims, cfg)
            for r in rows.itertuples()]


def plot_samples(res, prof, plot_dir, n=6, cfg=PLOT, seed=1):
    """n figures for random timestacks of the selected transects, in plot_dir/samples (axes as in plot_transect)."""
    sel = res[[t in cfg['transects'].get(c, []) for c, t in zip(res.camera, res.transect)]]
    d = Path(plot_dir, 'samples')
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in sel.sample(min(n, len(sel)), random_state=seed).sort_values('time').itertuples():
        rows = res[(res.camera == r.camera) & (res.transect == r.transect)]
        frame = transect_frame(prof, r.camera, r.transect)
        paths.append(plot_one(d / f'{r.camera}_t{r.transect}_{r.time:%Y%m%d_%H%M}.png', r,
                              prof[prof.key == r.key], frame, limits(rows, frame, cfg), cfg))
    return paths
