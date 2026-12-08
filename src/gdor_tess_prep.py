import glob
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.timeseries import LombScargle
from joblib import Parallel, delayed
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

# ---- light curves
TGLC_FLUX    = 'aperture_flux'    # raw flux, detrended here
DETREND_DEG, GAP_D, MIN_SEG_D = 1, 0.5, 1.0   # time polynomial degree; segment gap [d]; min segment [d]
BKG_TERMS    = 2                  # background regressors: b, b^2
CLIP_UP      = 5.0                # upward clipping [robust sigma]
MIN_POINTS   = 100
GAIA_CLIP    = 10.0               # MAD clip of Gaia epochs

# ---- frequency analysis
F_MIN, F_MAX = 0.2, 24.0          # search range [d^-1], capped at 0.98 Nyquist
F_PMODE_MIN  = 5.0
N_PW         = 3                  # prewhitened frequencies per sector
OVERSAMPLE   = 10
NOISE_WIN    = 1.0                # noise: running-median half-width [d^-1],
NOISE_FRAC   = 0.4                # narrowing to NOISE_FRAC x f at low frequency
RED_NOISE_GUARD = True            # prewhiten only peaks with S/N >= SNR_MIN
SNR_MIN      = 4.0
TOL_RES      = 1.5                # frequency tolerance [1/T]
DIP_K        = 4.0                # eclipse screening threshold [MAD]
STACK_GRID   = np.arange(0, 6.0001, 0.02)

PARAMS = ['TGLC_FILES', 'GAIA_EPOCHS', 'TGLC_FLUX', 'DETREND_DEG', 'GAP_D', 'MIN_SEG_D', 'BKG_TERMS', 'CLIP_UP',
          'MIN_POINTS', 'GAIA_CLIP', 'F_MIN', 'F_MAX', 'F_PMODE_MIN', 'N_PW', 'OVERSAMPLE', 'NOISE_WIN', 'NOISE_FRAC',
          'RED_NOISE_GUARD', 'SNR_MIN', 'TOL_RES', 'DIP_K', 'STACK_GRID']


def configure(**kw):
    """Set paths and parameters (names in PARAMS); call before `from gdor_tess_prep import *`."""
    bad = set(kw) - set(PARAMS)
    if bad:
        raise KeyError(f'unknown parameters: {sorted(bad)}')
    globals().update(kw)
    if 'N_PW' in kw:
        globals()['KEYS'] = _keys()


def config():
    return {k: globals()[k] for k in PARAMS}


def describe():
    for k, v in config().items():
        if k != 'STACK_GRID':
            print(f'{k:16s} {v}')


# ---- spectra and prewhitening
def amp_spectrum(t, y, fmax, T=None):
    T = T or (t.max() - t.min())
    f = np.arange(0.02, fmax, 1 / (OVERSAMPLE * T))
    p = LombScargle(t, y).power(f, normalization='psd', assume_regular_frequency=True)
    return f, np.sqrt(4 * np.clip(np.nan_to_num(p), 0, None) / len(t))


def design(tc, fs):
    return np.column_stack([fn(2 * np.pi * f * tc) for f in fs for fn in (np.sin, np.cos)] + [np.ones_like(tc)])


def noise_curve(f, a):
    df = f[1] - f[0]
    lin = median_filter(a, size=max(3, int(2 * NOISE_WIN / df) | 1), mode='nearest')
    fl = np.geomspace(f[0], f[-1], 4000)
    k = max(3, int(2 * np.log1p(NOISE_FRAC) / np.log(fl[1] / fl[0])) | 1)
    lg = np.interp(f, fl, median_filter(np.interp(fl, f, a), size=k, mode='nearest'))
    return np.where(NOISE_FRAC * f < NOISE_WIN, lg, lin)


def prewhiten(tc, y, n, fmin, fmax, T):
    def resid(fs):
        X = design(tc, fs)
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    fs, r = [], y
    for _ in range(n):
        f, a = amp_spectrum(tc, r, fmax, T)
        m = f >= fmin
        for x in fs:                       # no unresolved pairs
            m &= np.abs(f - x) >= TOL_RES / T
        if RED_NOISE_GUARD:                # highest peak with S/N >= SNR_MIN, else highest S/N
            snr = a / noise_curve(f, a)
            ok_ = m & (snr >= SNR_MIN)
            pick = f[ok_][np.argmax(a[ok_])] if ok_.any() else f[m][np.argmax(snr[m])]
        else:
            pick = f[m][np.argmax(a[m])]
        fs = fs + [pick]
        x0 = np.asarray(fs)
        fs = list(least_squares(resid, x0, bounds=(x0 - 0.25 / T, x0 + 0.25 / T), x_scale=0.1 / T).x)
        r = resid(fs)
    c = np.linalg.lstsq(design(tc, fs), y, rcond=None)[0]
    return np.array(fs), np.hypot(c[0:2 * n:2], c[1:2 * n:2]), r


# ---- light curves
def detrend_raw(t, flux, bkg):
    # per segment: poly(t) + background terms, 4-sigma clipped fit; ppt of the median flux
    med = np.median(flux)
    if not med > 0:
        return None, None
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_D)])
    keep, y = np.ones(len(t), bool), np.full(len(t), np.nan)
    for s in np.unique(seg):
        m = seg == s
        if np.ptp(t[m]) < MIN_SEG_D:
            keep[m] = False
            continue
        x = (t[m] - t[m].mean()) / np.ptp(t[m])
        b = bkg[m] - np.median(bkg[m])
        b = b / (np.std(b) or 1.0)
        X = np.column_stack([x ** k for k in range(DETREND_DEG + 1)] + [b ** k for k in range(1, BKG_TERMS + 1)])
        w = np.ones(m.sum(), bool)
        for _ in range(3):
            c = np.linalg.lstsq(X[w], flux[m][w], rcond=None)[0]
            r = flux[m] - X @ c
            mad = 1.4826 * np.median(np.abs(r[w] - np.median(r[w])))
            if not mad > 0:
                break
            w_new = np.abs(r - np.median(r[w])) < 4 * mad
            if w_new.sum() <= X.shape[1]:
                break
            w = w_new
        y[m] = r
    t, y = t[keep], 1e3 * y[keep] / med
    if CLIP_UP and len(y):                    # upward only: eclipses stay
        s_ = 1.4826 * np.median(np.abs(y - np.median(y)))
        up = (y < np.median(y) + CLIP_UP * s_) if s_ > 0 else np.ones(len(y), bool)
        t, y = t[up], y[up]
    return t, y


def clean_sector(t, flux, fl1, fl2, bkg):
    t, flux, fl1, fl2, bkg = (np.asarray(x, float) for x in (t, flux, fl1, fl2, bkg))
    ok = (fl1 == 0) & (fl2 == 0) & np.isfinite(t) & np.isfinite(flux) & np.isfinite(bkg)
    t, flux, bkg = t[ok], flux[ok], bkg[ok]
    if len(t) < MIN_POINTS:
        return t[:0], flux[:0]
    if TGLC_FLUX.startswith('cal_'):
        return t, 1e3 * (flux / np.median(flux) - 1)
    td, y = detrend_raw(t, flux, bkg)                     # (None, None) if the median flux is not positive
    return (td, y) if y is not None else (t[:0], flux[:0])


def tglc_paths():
    return sorted(glob.glob(TGLC_FILES)) if any(ch in TGLC_FILES for ch in '*?[') else [TGLC_FILES]


def tglc_sectors_for(gids):
    # {gaia_id: {sector: (t, y_ppt)}}
    q = pl.concat([pl.scan_parquet(p_).filter(pl.col('gaia_id').is_in(list(gids)))
                     .select('gaia_id', 'sector', 'time', TGLC_FLUX, 'TESS_flags', 'TGLC_flags', 'background')
                   for p_ in tglc_paths()]).collect()
    out = {}
    for r in q.iter_rows(named=True):
        out.setdefault(r['gaia_id'], {})[r['sector']] = clean_sector(r['time'], r[TGLC_FLUX], r['TESS_flags'],
                                                                     r['TGLC_flags'], r['background'])
    return out


# ---- Gaia epochs
GAIA_CACHE = {}


def preload_gaia(source_ids):
    need = [int(x) for x in set(source_ids) if x not in GAIA_CACHE]
    if not need:
        return
    e = (pl.scan_parquet(GAIA_EPOCHS)
           .filter(pl.col('source_id').is_in(need))
           .select('source_id', 'g_obs_time', 'g_mag', 'g_mag_error')
           .filter(pl.col('g_obs_time').is_not_null() & pl.col('g_mag').is_not_null()
                   & pl.col('g_obs_time').is_not_nan() & pl.col('g_mag').is_not_nan())
           .sort('source_id', 'g_obs_time').collect())
    for (sid,), q in e.partition_by('source_id', as_dict=True).items():
        GAIA_CACHE[sid] = (q['g_obs_time'].to_numpy().astype(float), q['g_mag'].to_numpy().astype(float),
                           q['g_mag_error'].to_numpy().astype(float))
    for sid in need:
        GAIA_CACHE.setdefault(sid, None)


def load_gaia_epochs(sid, clip='default'):
    clip = GAIA_CLIP if clip == 'default' else clip       # None or 0: no clipping
    preload_gaia([sid])
    if GAIA_CACHE[sid] is None:
        raise KeyError('no Gaia epochs')
    t, m, err = GAIA_CACHE[sid]
    if clip and len(m) > 10:
        med = np.median(m); mad = 1.4826 * np.median(np.abs(m - med))
        ok = np.abs(m - med) < clip * mad
        t, m, err = t[ok], m[ok], err[ok]
    return t, m, err


# ---- per-sector metrics
def _keys():
    return (['gaia_id', 'sector', 'camera', 'ccd', 'n', 'T', 'cadence_s', 'f_top', 'error']
            + [f'{p}{i}' for i in range(1, N_PW + 1) for p in ('f', 'a', 'snr')]
            + ['a_half', 'snr_half', 'a_2f', 'snr_2f', 'snr_ctrl', 'f_gaia', 'a_gaia', 'snr_gaia', 'f_p', 'snr_p',
               'dip_excess', 'stack'])


KEYS = _keys()


def sector_metrics(gid, sector, camera, ccd, t, flux, fl1, fl2, bkg, f_gaia):
    out = dict.fromkeys(KEYS, np.nan)
    out.update(gaia_id=gid, sector=sector, camera=camera, ccd=ccd, error=None, stack=None, f_gaia=f_gaia)
    try:
        t, y = clean_sector(t, flux, fl1, fl2, bkg)
        if len(t) < MIN_POINTS:
            out['error'] = 'too few points'; out['n'] = len(t); return out
        tc, T = t - t.mean(), t.max() - t.min()
        cad = np.median(np.diff(t))
        f_top = min(F_MAX, 0.98 * 0.5 / cad)
        fs, amps, r = prewhiten(tc, y, N_PW, F_MIN, f_top, T)
        med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med))
        out['dip_excess'] = np.mean(r < med - DIP_K * mad) - np.mean(r > med + DIP_K * mad)   # eclipses: > 0
        f0, a0 = amp_spectrum(tc, y, f_top, T)
        fr, ar = amp_spectrum(tc, r, f_top, T)
        nz = noise_curve(fr, ar)
        noise = lambda f: np.interp(f, fr, nz) if F_MIN <= f < f_top else np.nan
        def amp_at(f):                     # fixed-frequency sinusoid, fitted with the other prewhitened frequencies
            if not (F_MIN <= f < f_top):
                return np.nan, np.nan
            X = design(tc, [x for x in fs if abs(x - f) >= 0.5 / T] + [f])
            c = np.linalg.lstsq(X, y, rcond=None)[0]
            a = np.hypot(c[-3], c[-2])
            return a, a / noise(f)
        out.update(n=len(t), T=T, cadence_s=86400 * cad, f_top=f_top)
        for i, (f_, a_) in enumerate(zip(fs, amps), 1):
            out.update({f'f{i}': f_, f'a{i}': a_, f'snr{i}': a_ / noise(f_)})
        out['a_half'], out['snr_half'] = amp_at(fs[0] / 2)
        out['a_2f'], out['snr_2f'] = amp_at(2 * fs[0])
        ctrl = [amp_at(q * fs[0])[1] for q in (0.42, 0.58)]          # chance level near f1/2
        out['snr_ctrl'] = np.nanmedian(ctrl) if np.isfinite(ctrl).any() else np.nan
        if f_gaia is not None and np.isfinite(f_gaia):
            out['a_gaia'], out['snr_gaia'] = amp_at(f_gaia)
        mp = fr >= F_PMODE_MIN             # p modes
        cand_p = [(f_, a_ / noise(f_)) for f_, a_ in zip(fs, amps) if f_ >= F_PMODE_MIN]
        if mp.any():
            fpr = fr[mp][np.argmax(ar[mp])]
            cand_p.append((fpr, ar[mp].max() / noise(fpr)))
        if cand_p:
            out['f_p'], out['snr_p'] = max(cand_p, key=lambda x: x[1])
        idx = np.digitize(f0, STACK_GRID) - 1
        st = np.zeros(len(STACK_GRID) - 1)
        okb = (idx >= 0) & (idx < len(st))
        np.maximum.at(st, idx[okb], a0[okb])
        out['stack'] = (st / amps[0]).astype(np.float32).tolist()
    except Exception as e:
        out['error'] = repr(e)[:200]
    return out


def _worker(cfg, *args):
    # workers import the module afresh
    configure(**cfg)
    return sector_metrics(*args)


def run_sector_metrics(f_gaia_of, metrics_dir, n_jobs=-1, batch_rows=2000, verbose=True):
    """All sectors of f_gaia_of = {dr3_id: Gaia frequency}, in parts in metrics_dir; skips finished sectors."""
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    parts_ = sorted(metrics_dir.glob('*.parquet'))
    done = (pl.concat([pl.read_parquet(p_, columns=['gaia_id', 'sector']) for p_ in parts_]) if parts_
            else pl.DataFrame(schema={'gaia_id': pl.Int64, 'sector': pl.Int64}))
    todo = pl.Series(list(f_gaia_of)).implode()
    cols = ['gaia_id', 'sector', 'camera', 'ccd', 'time', TGLC_FLUX, 'TESS_flags', 'TGLC_flags', 'background']
    cfg, k = config(), len(parts_)
    for path in tglc_paths():
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=cols):
            b = (pl.DataFrame(pa.Table.from_batches([batch]))
                   .with_columns(pl.col('gaia_id').cast(pl.Int64), pl.col('sector').cast(pl.Int64))
                   .filter(pl.col('gaia_id').is_in(todo))
                   .join(done, on=['gaia_id', 'sector'], how='anti'))
            if not b.height:
                continue
            res = Parallel(n_jobs=n_jobs)(
                delayed(_worker)(cfg, r['gaia_id'], r['sector'], r['camera'], r['ccd'], r['time'], r[TGLC_FLUX],
                                 r['TESS_flags'], r['TGLC_flags'], r['background'], f_gaia_of.get(r['gaia_id']))
                for r in b.iter_rows(named=True))
            (pl.DataFrame(res, schema_overrides={'stack': pl.List(pl.Float32), 'error': pl.String}, infer_schema_length=None)
               .with_columns(pl.col('n').cast(pl.Float64))
               .write_parquet(metrics_dir / f'part_{k:05d}.parquet'))
            k += 1
            if verbose:
                print(f'{path}: part {k}, {b.height} sectors', end='\r')
    if verbose:
        print()


def read_metrics(metrics_dir):
    return pl.concat([pl.read_parquet(p_) for p_ in sorted(Path(metrics_dir).glob('*.parquet'))], how='vertical_relaxed')
