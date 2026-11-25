"""Incident wave period from CoastCam timestacks: spectra and coherence of bands of pixels in the surf zone.

csherwood@usgs.gov, 2026-11-25, generated with Claude Opus 5.5

Uses only the raw pixel-instrument timestacks (*.ras.tiff, rows = time at 2 Hz, columns = .pix pixels) and the
dated .pix files (e.g. CACO03_c1_timestack_20240827.pix); no SegFormer results, DEMs, or calibrations, so it can
run on the CoastCam computer. Needs numpy, scipy, pandas, and opencv.

The seaward end of each transect is the end higher in the image (smaller V). The active zone is found from the
cross-shore profile of the time-averaged incident-band intensity variance: its landward edge is the runup extent,
its peak the shorebreak / inner surf zone, and its seaward edge the outer breaker zone.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy import signal, stats
from scipy.integrate import trapezoid
from scipy.ndimage import uniform_filter1d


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


def read_pix(pix_path):
    """U, V pixel coordinates (n, 2) of a .pix file."""
    return np.loadtxt(pix_path)[:, :2]


def pix_edges(p, jump=100):
    """Column edges of the transects: a new transect starts where consecutive .pix pixels jump by more than
    `jump` px (ShoreScan's rule)."""
    return np.r_[0, np.where(np.hypot(*np.diff(p, axis=0).T) > jump)[0] + 1, len(p)]


def read_stack(path):
    """RGB timestack (nt, nx, 3) uint8."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]


def gray(I):
    """RGB uint8 -> luminance float."""
    return I.astype(float) @ np.array([0.299, 0.587, 0.114])


# ------------------------------------------------------------------ cross-shore zones
def bandpass_std(G, fs, f0, f1, order=4):
    """Standard deviation in time of each column of G after a zero-phase Butterworth band-pass f0-f1 (Hz)."""
    sos = signal.butter(order, [f0, f1], btype='band', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, G - G.mean(0), axis=0).std(0)


def activity(G, fs=2., band=(0.04, 0.33), ig=(0.004, 0.04), smooth=9):
    """Cross-shore profiles of the time-mean intensity m, and the incident- and infragravity-band intensity
    standard deviations s_inc and s_ig, each smoothed over `smooth` px."""
    m = uniform_filter1d(G.mean(0), smooth, mode='nearest')
    s_inc = uniform_filter1d(bandpass_std(G, fs, *band), smooth, mode='nearest')
    s_ig = uniform_filter1d(bandpass_std(G, fs, *ig), smooth, mode='nearest')
    return m, s_inc, s_ig


def zones(s, frac=0.25):
    """For a seaward-first profile s: index of the peak, and the seaward and landward edges of the contiguous
    region around the peak where s > frac * max(s) (outer breaker zone and runup extent)."""
    ip = int(np.argmax(s))
    lo = np.where(s <= frac * s[ip])[0]
    i_sea = lo[lo < ip].max() + 1 if np.any(lo < ip) else 0
    i_land = lo[lo > ip].min() - 1 if np.any(lo > ip) else len(s) - 1
    return ip, int(i_sea), int(i_land)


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


def band_signals(G, i0, i_end, bw):
    """Band-mean gray signals X (nt, nb) for bands bw px wide stepping seaward (toward column 0) from column i0
    to no farther than i_end, and the distance (px) of each band center seaward of i0."""
    nb = max(0, (i0 - i_end) // bw)
    i1 = i0 - bw * np.arange(nb)
    X = np.stack([G[:, i - bw:i].mean(1) for i in i1], 1) if nb else np.empty((len(G), 0))
    return X, bw * (np.arange(nb) + 0.5)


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
    """{transect number: (RGB timestack of that transect with the seaward end first, flipped)}, or a status
    string if the timestack is unusable. The seaward end is the one higher in the image (smaller V)."""
    I = read_stack(path)
    p = read_pix(pix_path)
    e = pix_edges(p, jump)
    if I.shape[1] != e[-1]:
        return f'width {I.shape[1]} != {e[-1]} pix'
    if reverse:
        I = I[:, ::-1]
    tr = {}
    for tn in [t for t in transects if t < len(e) - 1]:
        It, v = I[:, e[tn]:e[tn + 1]], p[e[tn]:e[tn + 1], 1]
        flip = v[0] > v[-1]
        tr[tn] = (It[:, ::-1] if flip else It, flip)
    return tr if tr else f'none of transects {transects} in {len(e) - 1}'


def transect_bands(It, bws, frac=0.25, extend=50, max_dist=300, smooth=9, s_min=2., fs=2., nperseg=256,
                   band=(0.04, 0.33), ig=(0.004, 0.04), min_bands=3):
    """Find the active zone of a seaward-first transect timestack from its incident-band variance profile, then
    for each band width bw compute the spectra of bands stepping seaward from the variance peak, through the seaward
    edge of the active zone, and `extend` px beyond it into unbroken waves (at most max_dist px from the peak).
    Returns (info dict, {bw: dict}); info['status'] is 'ok' or why not."""
    G = gray(It)
    m, s_inc, s_ig = activity(G, fs, band, ig, smooth)
    ip, i_sea, i_land = zones(s_inc, frac)
    info = dict(nx=G.shape[1], s_max=s_inc[ip], i_peak=ip, i_sea=i_sea, i_land=i_land, m=m, s_inc=s_inc, s_ig=s_ig,
                I=It, status='ok')
    if s_inc[ip] < s_min:
        info['status'] = 'no activity'
        return info, {}
    out = {}
    for bw in bws:
        X, d = band_signals(G, ip + bw // 2, max(0, i_sea - extend, ip - max_dist), bw)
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
