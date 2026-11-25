"""Incident wave period from CoastCam timestacks: spectra and coherence of bands of pixels seaward of the rundown.

csherwood@usgs.gov, 2026-11-25, generated with Claude Opus 5.5

Uses only the raw pixel-instrument timestacks (*.ras.tiff, rows = time at 2 Hz, columns = .pix pixels) and the
dated .pix files (e.g. CACO03_c1_timestack_20240827.pix); no SegFormer results, DEMs, or calibrations, so it can
run on the CoastCam computer. Needs numpy, scipy, pandas, and opencv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy import signal, stats
from scipy.integrate import trapezoid
from scipy.ndimage import median_filter

WL = {'blur': 5,          # median filter (px) on the color index
      'land_frac': 0.1,   # landward fraction of the transect used as the dry-sand reference
      't_sand': 61,       # median filter (samples) on the dry-sand reference
      'wet_frac': 0.5,    # wet where c < wet_frac * c_sand
      'c_min': 0.02,      # skip a transect if the dry-sand c is below this (sand and water not separable)
      'n_dry': 5,         # dry pixels in a row that mark the landward edge of the swash
      't_med': 5}         # median filter (samples) on the waterline series


# ------------------------------------------------------------------ files
def list_timestacks(root, stations, t0, t1, cams=('c1', 'c2')):
    """Timestacks under root/<station folder>/<cam>/ (any depth) between t0 and t1, from names like
    1737504000.Wed.Jan.22_00_00_00.GMT.2025.CACO03.c1.ras.tiff (station and camera from the name)."""
    rows = []
    for st in stations:
        for cam in cams:
            for p in Path(root, st, cam).rglob('*.ras.tif*'):
                q = p.name.split('.')
                t = pd.to_datetime(int(q[0]), unit='s')
                if t0 <= t <= t1:
                    rows.append((t, q[6], q[7], str(p)))
    ts = pd.DataFrame(rows, columns=['time', 'station', 'camera', 'path'])
    ts['time'] = ts.time.astype('datetime64[ns]')
    return ts.sort_values('time').reset_index(drop=True)


def pix_file(pix_dir, station, cam, t):
    """Most recent <station>_<cam>_timestack_<YYYYMMDD>.pix starting on or before t (None if there is none)."""
    fs = [(pd.Timestamp(p.stem.split('_')[-1]), p) for p in Path(pix_dir).glob(f'{station}_{cam}_timestack_*.pix')]
    fs = sorted((d, p) for d, p in fs if d <= t)
    return fs[-1][1] if fs else None


def pix_edges(pix_path, jump=100):
    """Column edges of the transects in a timestack: a new transect starts where consecutive .pix pixels
    jump by more than `jump` px (ShoreScan's rule)."""
    p = np.loadtxt(pix_path)[:, :2]
    return np.r_[0, np.where(np.hypot(*np.diff(p, axis=0).T) > jump)[0] + 1, len(p)]


def read_stack(path):
    """RGB timestack (nt, nx, 3) uint8."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]


def gray(I):
    """RGB uint8 -> luminance float."""
    return I.astype(float) @ np.array([0.299, 0.587, 0.114])


# ------------------------------------------------------------------ waterline
def color_index(I, blur=5):
    """c = (R - B) / (R + G + B): sand > 0, foam ~ 0, water < 0."""
    f = I.astype(np.float32)
    return cv2.medianBlur((f[..., 0] - f[..., 2]) / (f.sum(-1) + 1), blur)


def orient(I, cfg=WL):
    """Flip the transect so column 0 is seaward (the end with the lower color index). Returns I, flipped."""
    c = color_index(I, cfg['blur'])
    n = max(5, int(cfg['land_frac'] * c.shape[1]))
    flip = np.median(c[:, :n]) > np.median(c[:, -n:])
    return (I[:, ::-1] if flip else I), flip


def waterline(I, cfg=WL):
    """Waterline column per time row of a seaward-first RGB timestack, and the dry-sand color index.
    The dry-sand c comes from the landward end (75th percentile per row, median filtered in time); a pixel is wet
    where c < wet_frac * c_sand; the waterline is the last wet pixel before the first run of n_dry dry pixels."""
    c = color_index(I, cfg['blur'])
    n = max(5, int(cfg['land_frac'] * c.shape[1]))
    cs = median_filter(np.percentile(c[:, -n:], 75, axis=1), cfg['t_sand'], mode='nearest')
    wet = c < cfg['wet_frac'] * cs[:, None]
    nd = cfg['n_dry']
    run = cv2.filter2D((~wet).astype(np.float32), -1, np.ones((1, nd), np.float32),
                       anchor=(0, 0), borderType=cv2.BORDER_CONSTANT) > nd - 0.5
    run[:, -nd + 1:] = False
    ri = np.where(run.any(1), run.argmax(1) - 1., c.shape[1] - 1.)
    return median_filter(np.clip(ri, 0, None), cfg['t_med'], mode='nearest'), float(np.median(cs))


# ------------------------------------------------------------------ spectra
def welch_kw(fs, nperseg):
    return dict(fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg // 2, detrend='linear', axis=0)


def welch_dof(n, nperseg):
    """Equivalent degrees of freedom for Hann, 50% overlap (Percival and Walden, 1993)."""
    K = (n - nperseg) // (nperseg // 2) + 1
    return 36 * K**2 / (19 * K - 1)


def chi2_ci(nu, p=0.95):
    """Multiplicative (lower, upper) confidence factors for a spectral estimate with nu dof."""
    return nu / stats.chi2.ppf(0.5 + p / 2, nu), nu / stats.chi2.ppf(0.5 - p / 2, nu)


def coh_sig(nu, p=0.95):
    """Coherence-squared significance level for nu dof (Emery and Thomson, 2001): 1 - (1-p)^(2/(nu-2))."""
    return 1 - (1 - p)**(2 / (nu - 2))


def peak_freq(f, S, band=(0.04, 0.33), nb=3):
    """Discrete peak fd in band, and Young (1995) weighted peak fw = sum(f S^4) / sum(S^4) over the nb bins
    on either side of fd (weighting over the whole band lets a second peak or harmonics pull fw away)."""
    m = np.where((f >= band[0]) & (f <= band[1]))[0]
    i = m[np.argmax(S[m])]
    w = np.arange(max(i - nb, m[0]), min(i + nb, m[-1]) + 1)
    return f[i], np.sum(f[w] * S[w]**4) / np.sum(S[w]**4)


def band_signals(G, rd, bw, gap, max_dist):
    """Band-mean gray signals X (nt, nb) for bands bw px wide stepping seaward from gap px seaward of the rundown
    column rd (column 0 is seaward), and the distance (px) of each band center from rd."""
    nb = max(0, int(min(max_dist, rd - gap) // bw))
    i1 = rd - gap - bw * np.arange(nb)
    X = np.stack([G[:, i - bw:i].mean(1) for i in i1], 1) if nb else np.empty((len(G), 0))
    return X, gap + bw * (np.arange(nb) + 0.5)


def band_spectra(X, fs=2., nperseg=256):
    """For band signals X (nt, nb):
      Sn   : auto-spectra, each normalized by its variance (nf, nb)
      C0   : squared coherence of each band with band 0, nearest the rundown (nf, nb)
      Cadj : squared coherence of adjacent bands (nf, nb-1)
      Sx   : mean magnitude of the normalized cross-spectra of adjacent bands (nf); noise that is uncorrelated
             between bands averages toward zero here but not in the auto-spectra."""
    kw = welch_kw(fs, nperseg)
    f, S = signal.welch(X, **kw)
    var = trapezoid(S[1:], f[1:], axis=0)
    _, P01 = signal.csd(X[:, :-1], X[:, 1:], **kw)
    _, P0 = signal.csd(X[:, :1], X, **kw)
    with np.errstate(invalid='ignore', divide='ignore'):    # saturated (constant) bands have zero variance
        Sn = S / var
        C0 = np.abs(P0)**2 / (S[:, :1] * S)
        Cadj = np.abs(P01)**2 / (S[:, :-1] * S[:, 1:])
        Sx = np.nanmean(np.abs(P01) / np.sqrt(var[:-1] * var[1:]), axis=1)
    return f, Sn, C0, Cadj, Sx


# ------------------------------------------------------------------ driver
def stack_transects(path, pix_path, transects, jump=100, reverse=False):
    """{transect number: RGB timestack of that transect}, or a status string if the timestack is unusable."""
    I = read_stack(path)
    e = pix_edges(pix_path, jump)
    if I.shape[1] != e[-1]:
        return f'width {I.shape[1]} != {e[-1]} pix'
    if reverse:
        I = I[:, ::-1]
    tr = {tn: I[:, e[tn]:e[tn + 1]] for tn in transects if tn < len(e) - 1}
    return tr if tr else f'none of transects {transects} in {len(e) - 1}'


def transect_bands(It, bws, gap=5, max_dist=300, rd_pct=2, fs=2., nperseg=256, band=(0.04, 0.33),
                   min_bands=3, cfg=WL):
    """Orient a transect timestack seaward-first, find the waterline and rundown, and for each band width bw
    return the band spectra and Tp estimates. Returns (info dict, {bw: dict}); info['status'] is 'ok' or a reason."""
    It, flip = orient(It, cfg)
    ri, c_sand = waterline(It, cfg)
    rd = int(np.percentile(ri, rd_pct))
    info = dict(flipped=flip, c_sand=c_sand, nx=It.shape[1], rundown=rd, runup=int(np.percentile(ri, 100 - rd_pct)),
                status='ok', I=It, ri=ri)
    if c_sand < cfg['c_min']:
        info['status'] = 'low contrast'
        return info, {}
    G = gray(It)
    out = {}
    for bw in bws:
        X, d = band_signals(G, rd, bw, gap, max_dist)
        if X.shape[1] < min_bands:
            continue
        f, Sn, C0, Cadj, Sx = band_spectra(X, fs, nperseg)
        Sa = np.nanmean(Sn, axis=1)
        fx = peak_freq(f, Sx, band)[1]
        ix = np.argmin(np.abs(f - fx))
        out[bw] = dict(f=f, d=d, Sn=Sn, C0=C0, Cadj=Cadj, Sx=Sx, Sa=Sa, n_bands=X.shape[1],
                       Tp_near=1 / peak_freq(f, Sn[:, 0], band)[1], Tp_auto=1 / peak_freq(f, Sa, band)[1],
                       Tp_cross=1 / fx, coh_adj=np.nanmean(Cadj[ix]),
                       frac_coh0=np.mean(C0[ix, 1:] > coh_sig(welch_dof(len(G), nperseg))))
    if not out:
        info['status'] = 'too few bands'
    return info, out
