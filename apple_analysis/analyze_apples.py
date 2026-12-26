#!/usr/bin/env python3
"""
analyze_apples.py - analysis for the COINs Team 2 apple experiment
===================================================================

Question: does the signal of a HEALTHY apple change when a ROTTEN apple is
added next to it, compared with adding a healthy apple (control)?

Design (per run): three channels recorded in parallel, each in its own bag.
  dummy    two electrode pads stuck together, sham "addition"
  control  healthy apple alone, then a healthy neighbour is added
  test     healthy apple alone, then a rotten neighbour is added
Phase "before" = before the neighbour is added, "after" = after (about 48 h + 48 h).

What this script does (analysis plan v1, see the Methods section of the report)
  1. Reads the 5-minute WAV chunks written by the Biolingo server and cuts every
     channel into short windows on a common time grid (default 60 s).
  2. For each window computes band power (Welch PSD, log10) in many bands.
  3. Drops windows that are saturated or have gaps. A window that fails on ANY
     channel is dropped on ALL channels of that run, so the channels always cover
     the same time. Settling time, the hour either side of the neighbour, and
     logged events are left out on all channels too.
  4. PRIMARY measure, per run: difference-in-differences of the 10-90 % trimmed
     mean of log10 band power in the primary band:
         delta = (test after - test before) - (control after - control before)
     The dummy is NOT subtracted: in test minus control it cancels exactly,
     (T - D) - (C - D) = T - C, and for single-channel measures it only adds the
     dummy's own noise. The dummy's own before/after change is a quality check.
  5. Within one run: the same delta at many FAKE event times (every 30 min, placed
     inside the real before phase and inside the real after phase, >= 6 h from the
     ends of each, so no fake period contains the real event) gives a null
     distribution and an empirical p. The fake periods are shorter than the real
     ones and overlap heavily, so this is a rough guide, not a test.
  6. Across runs: one delta per run; mean with 95 % CI and an exact sign-flip
     permutation test (the run is the unit, not the window).
  7. Three pre-specified SECONDARY measures (trend change, pattern change, level
     in the secondary band), Holm-adjusted; exploratory jumpiness and a band sweep.
  8. Pre-specified robustness checks reported for every run.

The PRIMARY band and statistic are fixed below. Decide them BEFORE analysing the
confirmatory runs and do not change them after looking at data.

Input
  --data    folder with the server's files (<device>/<device>_<UTC>_<epoch>.wav)
  --design  CSV, one row per run x device (see design_example.csv)
  --events  optional CSV with a column "time" (UTC) and optionally "note": bag openings, touches.
            Windows within --exclude-events-min of an event are dropped on all channels. An optional "end"
            column (UTC) turns a row into a time window (e.g. lost electrode contact): every window from
            time to end, plus the same margin, is dropped on all channels.
  --climate optional CSV with columns time (UTC), sensor, temp_c, humidity. "sensor" is the logger id of a bag
            (column "logger" in the design file, default = the device name) or "room".
  --weights optional CSV (run, role, weight_start_g, weight_end_g): weight loss per apple goes into the report.
  The design file may also have a "site" column (e.g. switzerland / germany): results are then shown per site.

Output (in --out)
  report.txt, windows.csv, runs_summary.csv, null_run_<id>.csv, robustness.csv, sweep.csv, dropped.csv,
  jumps.csv, run_<id>.png, null_run_<id>.png, spectrogram_run_<id>.png, summary.png, sweep.png
"""
import argparse
import itertools
import re
import sys
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.ndimage import uniform_filter1d

# ----- PRIMARY measure: fix before analysing the confirmatory runs ---------
# The team must CONFIRM the primary band before locking. 2-5 Hz was chosen on Testrun 1 because it varies about
# half as much by chance as 5-20 Hz (spread at fake event times), and the August pilot also found 2-5 Hz best.
# 5-20 Hz (the earlier default) is kept as a secondary measure for continuity.
PRIMARY_BAND = (2.0, 5.0)        # Hz
SECONDARY_BAND = (5.0, 20.0)     # Hz, secondary level measure
PRIMARY_LOCKED_ON = "not locked yet"   # e.g. "2027-01-05, chosen from Testrun 1, before Run 2 was analysed"
TRIM = 0.10                      # trimmed mean: drop the lowest and highest 10 % of windows per phase
ALPHA = 0.05
# Pattern ("shape") measure: relative power across these bands, overall level removed (MFCC-like idea).
SHAPE_BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0)]
# Within-run null (fake event times) and pre-specified robustness settings
NULL_STEP_S = 1800               # a fake event every 30 minutes
NULL_EDGE_H = 6.0                # fake events at least this far from the start and end of the run
JUMP_PAD_H = 1.5                 # robustness: hours left out around single-channel jumps / before such a jump
LATE_AFTER_H = 6.0               # robustness: the after phase starts this many hours after the event
# Exploratory frequency sweep. Note: the DIY boards low-pass at about 21 Hz, so bands above 20 Hz carry little.
SLOW_MAX_HZ = 0.5
SLOW_BANDS = [(0.01, 0.03), (0.03, 0.1), (0.1, 0.5)]
FAST_BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 45.0), (55.0, 95.0)]
SWEEP_BANDS = SLOW_BANDS + FAST_BANDS
MAINS_EXCL_HZ = 1.5              # drop +/- this many Hz around 50, 100, 150 ... Hz
# ---------------------------------------------------------------------------

FILE_RE = re.compile(r"^(?P<device>.+)_(?P<stamp>\d{8}T\d{6}Z)_(?P<epoch>\d+)\.wav$")
RAIL_HI = 32767     # int16 clamp: 3300 mV x10 does not fit, so a railed-high reading is 32767
RAIL_LO = 16        # <= 1.6 mV x10: within 2 ADC counts of 0
CONDS = ("dummy", "control", "test")


def band_name(b):
    return f"{b[0]:g}-{b[1]:g}"


ALL_BANDS = list(dict.fromkeys([PRIMARY_BAND, SECONDARY_BAND] + SHAPE_BANDS + SWEEP_BANDS))
PRIM, SEC = band_name(PRIMARY_BAND), band_name(SECONDARY_BAND)


def is_slow(b):
    return b[1] <= SLOW_MAX_HZ


# ------------------------------------------------------------------ reading
def find_files(data_dir):
    """device -> sorted list of (start_epoch, path)."""
    out = {}
    for p in Path(data_dir).rglob("*.wav"):
        m = FILE_RE.match(p.name)
        if not m:
            continue
        out.setdefault(m["device"], []).append((float(m["epoch"]), p))
    return {d: sorted(v) for d, v in out.items()}


def read_wav(path):
    """Returns (sample_rate, int16 array). Units: mV x 10."""
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        ch = w.getnchannels()
        if w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16-bit WAV")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    if ch > 1:
        x = x[::ch]
    return fs, x


# ------------------------------------------------- match the box's own filter
# Testrun 1 boxes filtered on the box and stored 100 Hz. From Testrun 2 the boxes store the RAW 400 Hz reading.
# To make band powers mean the same thing in every run, raw files get the SAME chain in software, copied from the
# firmware (biolingo/firmware/biolingo_field_wifi/biolingo_field_wifi.ino, branch feature/heart-mode, 100 Hz build):
#   1. one-pole low-pass       y[n] = 0.25*x[n] + 0.75*y[n-1]           (LP_ALPHA = 0.25, "~21 Hz")
#   2. mains notch             moving average over 8 samples (one 50 Hz period at 400 Hz), nulls at 50, 100, 150 Hz
#   3. 4x decimation           mean of each block of 4 samples -> 100 Hz
# All three are causal, exactly as on the box (the box cannot look ahead). We copy the causal version on purpose:
# a zero-phase version would have a different (squared) gain and would no longer match Testrun 1. Phase does not
# matter for band power. Each file starts the low-pass at its first sample's value (steady state), so the start-up
# transient lasts only a few samples (the low-pass settles in ~4 samples = 10 ms; the notch fills in 8).
BOX_LP_ALPHA = 0.25
BOX_RAW_FS = 400
BOX_OUT_FS = 100


def box_filter_coeffs():
    """(b, a) of low-pass + 8-point moving average at 400 Hz, as one filter (for the frequency check)."""
    b_lp, a_lp = np.array([BOX_LP_ALPHA]), np.array([1.0, -(1.0 - BOX_LP_ALPHA)])
    b_ma = np.ones(BOX_RAW_FS // 50) / (BOX_RAW_FS // 50)
    return np.convolve(b_lp, b_ma), a_lp


def apply_box_filter(x, fs):
    """Raw int16 readings (mV x10) at 400 Hz -> (filtered float32 at 100 Hz, rail mask at 100 Hz).
    A 100 Hz output sample counts as railed if any of its 4 raw readings was railed, so the saturation check
    still sees rails after filtering."""
    if fs != BOX_RAW_FS:
        raise ValueError(f"box filter is defined for {BOX_RAW_FS} Hz input, got {fs} Hz")
    xf = x.astype(np.float64)
    rail = (x >= RAIL_HI) | (x <= RAIL_LO)
    b_lp, a_lp = np.array([BOX_LP_ALPHA]), np.array([1.0, -(1.0 - BOX_LP_ALPHA)])
    zi = signal.lfilter_zi(b_lp, a_lp) * xf[0]
    y, _ = signal.lfilter(b_lp, a_lp, xf, zi=zi)
    n_ma = BOX_RAW_FS // 50
    y = signal.lfilter(np.ones(n_ma) / n_ma, [1.0], np.concatenate([np.full(n_ma - 1, y[0]), y]))[n_ma - 1:]
    k = BOX_RAW_FS // BOX_OUT_FS
    n = (len(y) // k) * k
    out = y[:n].reshape(-1, k).mean(axis=1)
    rail_out = rail[:n].reshape(-1, k).any(axis=1)
    return out.astype(np.float32), rail_out


# ---------------------------------------------------------------- features
def bin_features(t0, arr, fs, a):
    """Band powers of one window. arr is float32 with NaN for missing samples."""
    obs = ~np.isnan(arr)
    cov = float(obs.mean())
    out = {"t_epoch": t0, "fs": fs, "coverage": cov, "sat_frac": np.nan,
           "std_mv": np.nan, "flag": "ok"}
    for b in ALL_BANDS:
        out["p_" + band_name(b)] = np.nan
    if cov < a.min_coverage or obs.sum() < min(10 * fs, 0.5 * len(arr)):
        out["flag"] = "coverage"
        return out
    v = arr[obs]
    sat = float(np.mean((v >= RAIL_HI) | (v <= RAIL_LO)))
    out["sat_frac"] = sat
    if sat > a.max_sat:
        out["flag"] = "saturated"
        return out
    idx = np.arange(len(arr))
    x = np.interp(idx, idx[obs], arr[obs]) / 10.0          # mV
    x = x - x.mean()
    x_slow = x.copy()                                       # slow path: no filtering at all (see below)
    if a.box_notch and fs >= 200 and round(fs) % 50 == 0:   # optional: moving average over one 50 Hz period
        x = uniform_filter1d(x, int(round(fs / 50)), mode="nearest")
    if a.highpass > 0:
        sos = signal.butter(4, a.highpass, "highpass", fs=fs, output="sos")
        x = signal.sosfiltfilt(sos, x)
    nper = min(int(round(a.segment_s * fs)), len(x))
    f, p = signal.welch(x, fs=fs, window="hann", nperseg=nper,
                        noverlap=nper // 2, detrend="constant")
    df = float(f[1] - f[0])
    near_mains = np.zeros(len(f), bool)                     # cut the mains line and harmonics out of every band
    for k in range(1, int(f[-1] // 50) + 1):
        near_mains |= np.abs(f - 50.0 * k) <= MAINS_EXCL_HZ
    for b in ALL_BANDS:
        lo, hi = b
        if is_slow(b):
            continue                                        # handled by the slow path below
        if hi <= fs / 2:
            m = (f >= lo) & (f <= hi) & ~near_mains
            if m.sum() >= 2:
                out["p_" + band_name(b)] = float(p[m].sum() * df)   # mV^2
    # slow bands: long Welch segments and a linear detrend instead of a high-pass (a 0.5 Hz high-pass would
    # delete them). Only bands the window length can resolve are computed (see a.slow_bands_used in main()).
    if a.slow_bands_used:
        nslow = int(round(a.slow_seg_eff * fs))
        if nslow <= len(x_slow):
            fs_, ps = signal.welch(x_slow, fs=fs, window="hann", nperseg=nslow,
                                   noverlap=nslow // 2, detrend="linear")
            dfs = float(fs_[1] - fs_[0])
            for b in a.slow_bands_used:
                m = (fs_ >= b[0]) & (fs_ <= b[1])
                if m.sum() >= 2:
                    out["p_" + band_name(b)] = float(ps[m].sum() * dfs)
    out["std_mv"] = float(x.std())
    out["_psd"] = p.astype(np.float32)      # kept for the spectrograms
    out["_f"] = f.astype(np.float32)
    return out


def load_device(files, a):
    """All windows of one device, aligned to a common epoch grid (window k covers k*bin ... (k+1)*bin)."""
    rows, buf, spectra, hold = [], {}, {}, {}
    raw_rates = {}                                       # original sample rate -> number of files
    L = lambda fs: int(round(a.bin_seconds * fs))

    def finalize(b):
        arr, fs = buf.pop(b)
        row = bin_features(b * a.bin_seconds, arr, fs, a)
        psd, fr = row.pop("_psd", None), row.pop("_f", None)
        if psd is not None:
            spectra[row["t_epoch"]] = psd
            hold.setdefault("f", fr)
        rows.append(row)

    for epoch, path in files:
        fs, x = read_wav(path)
        fs_raw = fs
        if a.match_box_filter and fs == BOX_RAW_FS:      # raw file: apply the box's own chain, now 100 Hz
            xf, rail = apply_box_filter(x, fs)
            xf[rail] = RAIL_HI                           # keep rails visible to the saturation check
            x, fs = xf, BOX_OUT_FS
        raw_rates.setdefault(fs_raw, 0)
        raw_rates[fs_raw] += 1
        n = len(x)
        b0 = int(np.floor(epoch / a.bin_seconds))
        for b in [k for k in buf if k < b0]:   # nothing later can reach these windows
            finalize(b)
        i = 0
        while i < n:
            t = epoch + i / fs
            b = int(np.floor(t / a.bin_seconds))
            j = min(n, int(np.ceil(((b + 1) * a.bin_seconds - epoch) * fs)))
            j = max(j, i + 1)
            off = int(round((t - b * a.bin_seconds) * fs))
            if b not in buf:
                buf[b] = [np.full(L(fs), np.nan, np.float32), fs]
            arr, fs_b = buf[b]
            if fs_b == fs:          # a window mixing two sample rates keeps only the first rate (shows as a gap)
                seg = x[i:j]
                end = min(len(arr), off + len(seg))
                if end > off:
                    arr[off:end] = seg[: end - off]
            i = j
    for b in sorted(buf):
        finalize(b)
    df = pd.DataFrame(rows)
    df.attrs["raw_rates"] = raw_rates
    return df, spectra, hold.get("f")


# ------------------------------------------------------------------- design
def to_epoch(s):
    ts = pd.to_datetime(s, utc=True)
    return (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def read_design(path):
    d = pd.read_csv(path)
    need = {"run", "device", "condition", "sensor_type", "start_utc", "neighbour_utc"}
    missing = need - set(d.columns)
    if missing:
        sys.exit(f"design file is missing columns: {sorted(missing)}")
    d["condition"] = d["condition"].str.strip().str.lower()
    bad = set(d["condition"]) - set(CONDS)
    if bad:
        sys.exit(f"condition must be dummy, control or test; got {sorted(bad)}")
    if "site" not in d.columns:
        d["site"] = "single"
    d["site"] = d["site"].fillna("single").astype(str).str.strip().str.lower()
    if "logger" not in d.columns:
        d["logger"] = d["device"]
    d["logger"] = d["logger"].fillna(d["device"])
    d["start"] = to_epoch(d["start_utc"])
    d["nb"] = to_epoch(d["neighbour_utc"])
    if "end_utc" in d.columns and d["end_utc"].notna().any():
        d["end"] = to_epoch(d["end_utc"])
    else:
        d["end"] = np.nan
    d["end"] = d["end"].fillna(d["nb"] + (d["nb"] - d["start"]))   # default: as long after as before
    return d


# ---------------------------------------------------------------- statistics
def run_level(vals):
    """Mean over runs with a t-based 95 % CI (the run is the unit)."""
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    n = len(v)
    r = {"n": n, "mean": np.nan, "sd": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
         "t": np.nan, "p": np.nan, "dz": np.nan}
    if n == 0:
        return r
    r["mean"] = float(v.mean())
    if n >= 2:
        sd = float(v.std(ddof=1))
        se = sd / np.sqrt(n)
        tc = stats.t.ppf(0.975, n - 1)
        r.update(sd=sd, ci_lo=r["mean"] - tc * se, ci_hi=r["mean"] + tc * se)
        if sd > 0:
            t, p = stats.ttest_1samp(v, 0.0)
            r.update(t=float(t), p=float(p), dz=r["mean"] / sd)
    return r


def sign_flip(vals, max_exact=16, n_mc=20000, seed=0):
    """Exact sign-flip permutation test across runs. Under 'no effect' each run's delta is equally likely to be
    positive or negative. Returns (p two-sided, smallest p this many runs can give)."""
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan
    obs = abs(v.mean())
    if n <= max_exact:
        signs = np.array(list(itertools.product((1, -1), repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice((1, -1), size=(n_mc, n))
    m = np.abs((signs * v).mean(axis=1))
    return float(np.mean(m >= obs - 1e-12)), 2.0 / 2 ** n if n <= max_exact else 1.0 / n_mc


def summarise(x, how):
    """One number for a phase: trimmed mean (default), mean or median of the finite values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    if how == "trimmed":
        return float(stats.trim_mean(x, TRIM))
    if how == "median":
        return float(np.median(x))
    return float(x.mean())


def detect_jumps(x, win=12, min_log=0.15, k=5.0, min_sep=12, burst_bins=36):
    """Sudden, lasting level shifts in a log10 band-power series on a regular grid (NaN = missing).
    step[i] = median of the next `win` windows minus median of the previous `win` windows (one hour each).
    A jump is a step larger than max(min_log, k * robust sigma of all steps); neighbours closer than
    `min_sep` windows keep only the biggest. A jump that is undone by an opposite jump of at least 70% of its size
    within `burst_bins` (3 hours) is a short burst, not a lasting change. Returns a list of (index, step, kind),
    kind = "jump" or "burst". Note: runs on every window that passed the quality checks, including windows left out
    on purpose (settling, events), so a logged disturbance can be labelled as such."""
    x = np.asarray(x, float)
    n = len(x)
    step = np.full(n, np.nan)
    for i in range(win, n - win + 1):
        a, b = x[i - win:i], x[i:i + win]
        if np.isfinite(a).sum() >= win // 2 and np.isfinite(b).sum() >= win // 2:
            step[i] = np.nanmedian(b) - np.nanmedian(a)
    fin = step[np.isfinite(step)]
    if len(fin) < 10:
        return []
    sigma = 1.4826 * np.median(np.abs(fin - np.median(fin)))
    thr = max(min_log, k * sigma)
    cand = [i for i in np.where(np.abs(np.nan_to_num(step)) > thr)[0]]
    cand.sort(key=lambda i: -abs(step[i]))
    keep = []
    for i in cand:
        if all(abs(i - j) >= min_sep for j in keep):
            keep.append(i)
    keep = sorted(keep)
    out = []
    for i in keep:
        undone = any(0 < j - i <= burst_bins or 0 < i - j <= burst_bins
                     for j in keep if np.sign(step[j]) == -np.sign(step[i]) and abs(step[j]) >= 0.7 * abs(step[i]))
        out.append((i, float(step[i]), "burst" if undone else "jump"))
    return out


def read_climate(path):
    c = pd.read_csv(path)
    c = c.rename(columns={"humidity": "rh_pct", "rh": "rh_pct", "temp": "temp_c", "temperature": "temp_c"})
    need = {"time", "sensor", "temp_c", "rh_pct"}
    if need - set(c.columns):
        sys.exit(f"climate file needs columns time, sensor, temp_c, humidity; missing {sorted(need - set(c.columns))}")
    c["t_epoch"] = to_epoch(c["time"])
    c["sensor"] = c["sensor"].astype(str).str.strip()
    return c.sort_values("t_epoch")


def climate_on_grid(clim, sensor, t_centers, col, max_gap_s=7200):
    """Linear interpolation of a logger series onto the window centres. NaN if the nearest reading is too far."""
    c = clim[clim.sensor == sensor].dropna(subset=[col])
    out = np.full(len(t_centers), np.nan)
    if len(c) < 2:
        return out
    t, v = c["t_epoch"].to_numpy(), c[col].to_numpy(float)
    out = np.interp(t_centers, t, v)
    pos = np.clip(np.searchsorted(t, t_centers), 1, len(t) - 1)   # nearest reading: check both neighbours
    nearest = np.minimum(np.abs(t_centers - t[pos]), np.abs(t_centers - t[pos - 1]))
    out[nearest > max_gap_s] = np.nan
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (keeps NaN as NaN)."""
    p = np.asarray(pvals, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * p[i])
        adj[i] = min(1.0, run_max)
    return adj


def ols(X, y, names):
    n, k = X.shape
    if n <= k:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = float(res @ res) / (n - k)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    return pd.DataFrame({"coef": beta, "se": se, "t": t, "p": p}, index=names).assign(df=n - k)


# --------------------------------------------------------- one run as arrays
class Run:
    """One run on a regular window grid: log10 band power per channel, and which windows may be used.
    `usable` already leaves out (on all channels): windows failing a quality check on ANY channel, settling time,
    logged events (+ margin) and the hour either side of the REAL neighbour time."""

    def __init__(self, W_run, rrow, a, events, event_ends):
        self.run, self.start, self.nb, self.end = rrow["run"], rrow["start"], rrow["nb"], rrow["end"]
        self.bin = a.bin_seconds
        i0 = int(np.ceil(self.start / self.bin))
        i1 = int(np.floor(self.end / self.bin)) - 1                # last window that ends by the end of the run
        self.t = np.arange(i0, i1 + 1) * float(self.bin)
        self.hours = (self.t - self.start) / 3600
        self.L, self.P, self.ok, self.present = {}, {}, {}, {}
        for cond in CONDS:
            g = W_run[W_run.condition == cond].drop_duplicates("t_epoch").set_index("t_epoch").reindex(self.t)
            self.present[cond] = len(W_run[W_run.condition == cond]) > 0
            self.ok[cond] = g["flag"].eq("ok").to_numpy()
            self.L[cond] = {b: np.log10(g["p_" + b].where(g["p_" + b] > 0).to_numpy(float))
                            for b in [band_name(x) for x in ALL_BANDS]}
            self.P[cond] = np.column_stack([g["p_" + band_name(b)].to_numpy(float) for b in SHAPE_BANDS])
            for col in ("temp_c", "rh_pct"):
                setattr(self, f"{col}_{cond}", g[col].to_numpy(float) if col in g else np.full(len(self.t), np.nan))
        chans = [c for c in CONDS if self.present[c]]
        self.qc_ok = np.all([self.ok[c] for c in chans], axis=0)
        t_end = self.t + self.bin
        self.ex = a.exclude_event_hours * 3600
        m_ev = np.zeros(len(self.t), bool)
        for e, e_end in zip(events, event_ends):
            m_ev |= (self.t < e_end + a.exclude_events_min * 60) & (t_end > e - a.exclude_events_min * 60)
        self.near_event = m_ev
        self.settle = self.t < self.start + a.skip_start_hours * 3600
        self.near_nb = (t_end > self.nb - self.ex) & (self.t < self.nb + self.ex)
        self.usable = self.qc_ok & ~m_ev & ~self.settle & ~self.near_nb
        self.min_n = max(int(3600 // self.bin), 3)                 # need at least one hour on each side

    def phases(self, e, before_end=None, after_delay_h=0.0, extra=None, half=None, lo=None, hi=None):
        """Masks of the before and after windows for an event at time e (real or fake).
        lo/hi limit both phases to a stretch of the run (used by the null so fake periods never contain the
        real event)."""
        t_end = self.t + self.bin
        base = self.usable & ~((t_end > e - self.ex) & (self.t < e + self.ex))
        if lo is not None:
            base = base & (self.t >= lo)
        if hi is not None:
            base = base & (t_end <= hi)
        if extra is not None:
            base = base & ~extra
        sb = base & (t_end <= (before_end if before_end is not None else e - self.ex))
        sa = base & (self.t >= e + self.ex + after_delay_h * 3600)
        if half in (1, 2):
            idx = np.where(sa)[0]
            keep = idx[: len(idx) // 2] if half == 1 else idx[len(idx) // 2:]
            sa = np.zeros(len(self.t), bool)
            sa[keep] = True
        return sb, sa


def channel_measures(R, cond, sb, sa, how):
    """Before/after changes for one channel. All on log10 band power, no dummy subtraction."""
    y = R.L[cond][PRIM]
    out = {"level": summarise(y[sa], how) - summarise(y[sb], how),
           "level_secondary": summarise(R.L[cond][SEC][sa], how) - summarise(R.L[cond][SEC][sb], how)}

    def slope(m):                         # trend: OLS slope of log power per hour
        v = m & np.isfinite(y)
        return np.polyfit(R.hours[v], y[v], 1)[0] if v.sum() >= 10 else np.nan
    out["trend"] = slope(sa) - slope(sb)

    def profile(m):                       # pattern: relative log power across SHAPE_BANDS, overall level removed
        P = R.P[cond][m]
        P = P[np.isfinite(P).all(1) & (P > 0).all(1)]
        if len(P) < 5:
            return np.full(len(SHAPE_BANDS), np.nan)
        rel = np.log10(P / P.sum(1, keepdims=True))
        return np.array([summarise(rel[:, j], how) for j in range(rel.shape[1])])
    out["pattern"] = float(np.linalg.norm(profile(sa) - profile(sb)))

    def jumpiness(m):                     # median size of the step from one window to the next, inside the phase
        both = m[1:] & m[:-1]
        d = np.abs(np.diff(y))[both]
        d = d[np.isfinite(d)]
        return float(np.median(d)) if len(d) > 5 else np.nan
    out["jumpiness"] = jumpiness(sa) - jumpiness(sb)
    return out


MEASURES = ["level", "trend", "pattern", "level_secondary", "jumpiness"]
SECONDARY = ["trend", "pattern", "level_secondary"]
LABEL = {"level": f"level {PRIM} Hz (PRIMARY)", "trend": "trend change (slope per hour)",
         "pattern": "pattern change (relative band powers 0.5-20 Hz)", "level_secondary": f"level {SEC} Hz",
         "jumpiness": "jumpiness (exploratory)"}


def run_measures(R, e, how="trimmed", **kw):
    """Test-minus-control difference-in-differences for every measure, plus the per-channel changes."""
    sb, sa = R.phases(e, **kw)
    nan = {m: np.nan for m in MEASURES}
    if sb.sum() < R.min_n or sa.sum() < R.min_n or not (R.present["test"] and R.present["control"]):
        return nan, {}, (int(sb.sum()), int(sa.sum()))
    ch = {c: channel_measures(R, c, sb, sa, how) for c in CONDS if R.present[c]}
    did = {m: ch["test"][m] - ch["control"][m] for m in MEASURES}
    return did, ch, (int(sb.sum()), int(sa.sum()))


def null_distribution(R, how="trimmed"):
    """The same measures at FAKE event times, every NULL_STEP_S. Fake periods never contain the real event: the
    before phase and the after phase are each split at fake times on their own (a fake 'before' and 'after' inside
    the real before phase, and the same inside the real after phase). Fake events are at least NULL_EDGE_H from
    the ends of their stretch. If the neighbour had a lasting effect, a fake period straddling the real event would
    contain it and the 'null' would not be a null."""
    rows = []
    for seg, (lo, hi) in (("before", (R.start, R.nb)), ("after", (R.nb, R.end))):
        evs = np.arange(lo + NULL_EDGE_H * 3600, hi - NULL_EDGE_H * 3600 + 1, NULL_STEP_S)
        for e in evs:
            did, ch, (nb_, na_) = run_measures(R, e, how, lo=lo, hi=hi)
            rec = {"stretch": seg, "fake_event_utc": pd.to_datetime(e, unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                   "hours": (e - R.start) / 3600, "n_before": nb_, "n_after": na_}
            rec.update(did)
            rec["dummy_level"] = ch.get("dummy", {}).get("level", np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)


def empirical_p(null, obs):
    """Two-sided rank p-value: where does the real value fall among the fake ones?

    The fake values need not be centred on 0 (an apple can drift on its own), so we do NOT compare distances
    from 0. Instead we count fake values at or below the real one and at or above it, take the smaller tail,
    double it (two-sided) and apply the usual +1 correction. p is capped at 1."""
    v = np.asarray(null, float)
    v = v[np.isfinite(v)]
    if len(v) == 0 or not np.isfinite(obs):
        return np.nan
    lo = np.sum(v <= obs + 1e-12) + 1
    hi = np.sum(v >= obs - 1e-12) + 1
    return float(min(1.0, 2 * min(lo, hi) / (len(v) + 1)))


def null_percentile(null, obs):
    """Share of fake values below the real one (0 % = lower than every fake value, 100 % = higher than all)."""
    v = np.asarray(null, float)
    v = v[np.isfinite(v)]
    if len(v) == 0 or not np.isfinite(obs):
        return np.nan
    return float(100 * np.mean(v < obs))


# ------------------------------------------------------------- spectrograms
def plot_spectrogram(run, drows, spectra, freqs, a, out, plt):
    """Every frequency over time, one panel per channel. White = dropped or missing."""
    order = {"dummy": 0, "control": 1, "test": 2}
    drows = sorted(drows, key=lambda r: order.get(r["condition"], 9))
    mats = []
    for r in drows:
        dev = r["device"]
        f, sp = freqs.get(dev), spectra.get(dev, {})
        if f is None or not sp:
            mats.append(None)
            continue
        idx0 = int(np.floor(r["start"] / a.bin_seconds))
        n = int(np.floor((r["end"] - 1) / a.bin_seconds)) - idx0 + 1
        keep = f >= 0.5
        fk = f[keep]
        M = np.full((len(fk), n), np.nan)
        for t0, psd in sp.items():
            j = int(round(t0 / a.bin_seconds)) - idx0
            if 0 <= j < n:
                M[:, j] = 10 * np.log10(np.maximum(psd[keep], 1e-12))
        near = np.zeros(len(fk), bool)                 # hide the mains lines
        for k in range(1, int(fk[-1] // 50) + 1):
            near |= np.abs(fk - 50.0 * k) <= MAINS_EXCL_HZ
        M[near, :] = np.nan
        mats.append((M, fk, idx0, n))
    good = [m[0][np.isfinite(m[0])] for m in mats if m is not None]
    vals = np.concatenate(good) if good else np.array([])
    if vals.size == 0:
        return
    vmin, vmax = np.percentile(vals, [2, 98])
    fig, axes = plt.subplots(len(drows), 1, figsize=(10, 2.7 * len(drows)), sharex=True, squeeze=False)
    im = None
    for ax, m, r in zip(axes[:, 0], mats, drows):
        ax.set_title(f"{r['condition']} ({r['device']})", fontsize=9, loc="left")
        if m is None:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        M, fk, idx0, n = m
        xe = ((np.arange(n + 1) + idx0) * a.bin_seconds - r["start"]) / 3600
        d = fk[1] - fk[0]
        ye = np.append(fk - d / 2, fk[-1] + d / 2)
        im = ax.pcolormesh(xe, ye, M, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_yscale("log")
        ax.set_ylim(0.5, min(fk[-1], 100))
        ax.set_ylabel("Hz")
        ax.axvline((r["nb"] - r["start"]) / 3600, color="white", ls="--", lw=1)
    axes[-1, 0].set_xlabel("hours since start (dashed line = neighbour added)")
    fig.suptitle(f"Run {run}: every frequency over time (white = dropped or missing)", fontsize=10)
    if im is not None:
        fig.colorbar(im, ax=axes[:, 0].tolist(), label="power (dB)", pad=0.01)
    fig.savefig(out / f"spectrogram_run_{run}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--events", default=None)
    ap.add_argument("--bin-seconds", type=int, default=60, help="window length in seconds (old default: 300)")
    ap.add_argument("--stat", choices=["trimmed", "mean", "median"], default="trimmed",
                    help="one number per phase: 10-90%% trimmed mean (default), mean (old default) or median")
    ap.add_argument("--dummy-qc", type=float, default=0.1,
                    help="warn if the dummy's own before/after change is larger than this (log10; 0.1 = about x1.26)")
    ap.add_argument("--no-null", action="store_true", help="skip the fake-event-time null (faster)")
    ap.add_argument("--segment-s", type=float, default=4.0, help="Welch segment length (s)")
    ap.add_argument("--highpass", type=float, default=0.5,
                    help="high-pass Hz for the bands from 0.5 Hz up, 0 = off (slow bands are never high-passed)")
    ap.add_argument("--slow-segment-s", type=float, default=150.0,
                    help="Welch segment length (s) for the slow bands below 0.5 Hz. It is shortened to half the window "
                         "if needed, and slow bands the window cannot resolve are skipped (lowest usable ~2 / segment).")
    ap.add_argument("--box-notch", dest="box_notch", action="store_true",
                    help="also smooth 400 Hz data with a moving average over one 50 Hz period (old behaviour).")
    ap.add_argument("--match-box-filter", dest="match_box_filter", action="store_true", default=True,
                    help="raw 400 Hz files get the box's own low-pass + 50 Hz notch + 4x decimation in software, so "
                         "they match runs filtered on the box (default on)")
    ap.add_argument("--no-match-box-filter", dest="match_box_filter", action="store_false",
                    help="analyse raw 400 Hz files as they are (band powers then differ from 100 Hz runs)")
    ap.add_argument("--blind", action="store_true",
                    help="data-quality outputs only: full results go to <out>/sealed/ and <out>/results_sealed.json "
                         "and are not printed. Use this for confirmatory runs before the plan is locked.")
    ap.add_argument("--climate", default=None, help="CSV: time, sensor, temp_c, humidity")
    ap.add_argument("--weights", default=None, help="CSV: run, role, weight_start_g, weight_end_g")
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--max-sat", type=float, default=0.01, help="drop windows with more saturated samples")
    ap.add_argument("--skip-start-hours", type=float, default=2.0, help="settling time after start")
    ap.add_argument("--exclude-event-hours", type=float, default=1.0, help="around the neighbour being added")
    ap.add_argument("--exclude-events-min", type=float, default=15.0, help="around logged touches")
    a = ap.parse_args()
    if a.blind:
        return blind_run(a)
    return analyse(a)


def blind_run(a):
    """--blind: run the full analysis into <out>/sealed/ with its console output captured (not shown), then
    print and write ONLY data-quality information. The outcome stays sealed until the plan is locked."""
    import contextlib
    import io
    import json
    real = Path(a.out)
    sealed = real / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    a.out = str(sealed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyse(a)
    (sealed / "console.txt").write_text(buf.getvalue(), encoding="utf-8")
    S = pd.read_csv(sealed / "runs_summary.csv")
    (real / "results_sealed.json").write_text(S.to_json(orient="records", indent=1), encoding="utf-8")
    D = pd.read_csv(sealed / "dropped.csv")
    W = pd.read_csv(sealed / "windows.csv")
    rates = pd.read_csv(sealed / "sample_rates.csv")
    lines = []
    P = lines.append
    P("BLIND DATA-QUALITY REPORT (outcome sealed in sealed/ and results_sealed.json; do not open before locking)")
    P("")
    P("Files per original sample rate (raw 400 Hz files get the box filter and become 100 Hz):")
    P(rates.to_string(index=False))
    P("")
    P("Windows per channel (shared exclusions: a window dropped on one channel is dropped on all):")
    P(D.to_string(index=False))
    P("")
    P("Window flags per channel (all recorded windows, before cutting to the run):")
    P(W.groupby(["run", "condition"])["flag"].value_counts().unstack(fill_value=0).to_string())
    P("")
    if "sat_frac" in W:
        P("Saturated share per channel (median / max over windows):")
        P(W.groupby(["run", "condition"])["sat_frac"].agg(["median", "max"]).round(4).to_string())
        P("")
    qc = S[["run", "dummy_level"]].copy()
    qc["warning"] = np.where(qc["dummy_level"].abs() > a.dummy_qc, f"> {a.dummy_qc:g}: check the setup", "ok")
    P(f"Dummy's own before/after change (primary band, log10; quality check, warning above {a.dummy_qc:g}):")
    P(qc.to_string(index=False))
    text = "\n".join(lines)
    (real / "qc_report.txt").write_text(text, encoding="utf-8")
    print(text)


def analyse(a):
    # slow bands: a window can only resolve slow rhythms if it holds at least 2 Welch segments of the slow length
    a.slow_seg_eff = min(a.slow_segment_s, a.bin_seconds / 2)
    if a.slow_seg_eff < a.slow_segment_s:
        print(f"NOTE: slow-band segment shortened to {a.slow_seg_eff:g}s (half the {a.bin_seconds}s window).",
              file=sys.stderr)
    a.slow_bands_used = [b for b in SLOW_BANDS if b[1] > 2.0 / a.slow_seg_eff]   # band must reach the resolvable range
    skipped_slow = [band_name(b) for b in SLOW_BANDS if b not in a.slow_bands_used]
    if skipped_slow:
        print(f"NOTE: slow bands {skipped_slow} Hz need longer windows than {a.bin_seconds}s and are skipped "
              "(use a longer --bin-seconds, e.g. 300, for them).", file=sys.stderr)
    per_h = max(int(round(3600 / a.bin_seconds)), 1)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    design = read_design(a.design)
    files = find_files(a.data)
    events, event_ends, event_notes = [], [], []
    if a.events:
        ev = pd.read_csv(a.events)
        events = list(to_epoch(ev["time"]))
        ends = list(to_epoch(ev["end"])) if "end" in ev.columns else [np.nan] * len(events)
        event_ends = [e if pd.isna(x) else x for e, x in zip(events, ends)]   # point events: end = time
        event_notes = list(ev["note"].fillna("")) if "note" in ev.columns else [""] * len(events)
    clim = read_climate(a.climate) if a.climate else None

    # 1. features per device
    cache, spectra, freqs = {}, {}, {}
    rate_rows = []
    for dev in sorted(design["device"].unique()):
        if dev not in files:
            print(f"WARNING: no files found for device '{dev}'", file=sys.stderr)
            continue
        print(f"reading {dev}: {len(files[dev])} files")
        cache[dev], spectra[dev], freqs[dev] = load_device(files[dev], a)
        for fs_raw, n_files in sorted(cache[dev].attrs.get("raw_rates", {}).items()):
            rate_rows.append({"device": dev, "original_hz": fs_raw, "files": n_files,
                              "analysed_at_hz": BOX_OUT_FS if (a.match_box_filter and fs_raw == BOX_RAW_FS) else fs_raw})

    # 2. windows table per run and device
    parts = []
    for _, r in design.iterrows():
        if r["device"] not in cache:
            continue
        f = cache[r["device"]]
        f = f[(f.t_epoch >= r["start"]) & (f.t_epoch + a.bin_seconds <= r["end"])].copy()
        f["run"], f["device"] = r["run"], r["device"]
        f["condition"], f["sensor_type"], f["site"] = r["condition"], r["sensor_type"], r["site"]
        if clim is not None:
            tc = f["t_epoch"].to_numpy() + a.bin_seconds / 2
            f["temp_c"] = climate_on_grid(clim, r["logger"], tc, "temp_c")
            f["rh_pct"] = climate_on_grid(clim, r["logger"], tc, "rh_pct")
            f["room_temp_c"] = climate_on_grid(clim, "room", tc, "temp_c")
        f["hours"] = (f.t_epoch - r["start"]) / 3600
        parts.append(f)
    pd.DataFrame(rate_rows).to_csv(out / "sample_rates.csv", index=False)
    if not parts:
        sys.exit("no data matched the design file")
    W = pd.concat(parts, ignore_index=True)
    names = [band_name(b) for b in ALL_BANDS]
    for n in names:
        W["log_" + n] = np.log10(W["p_" + n].where(W["p_" + n] > 0))
    W["log_main"] = W["log_" + PRIM]

    # 3. per run: arrays, phases, measures, null, jumps, robustness
    runs, phase_parts, drop_rows, jrows, nulls, robust_rows, S_rows = {}, [], [], [], {}, [], []
    for run in sorted(design["run"].unique()):
        drows = design[design.run == run]
        rrow = drows.iloc[0].copy()
        # channels may have their own start/end (e.g. one channel lost contact near the end). Exclusions are
        # shared, so the run only covers the time when ALL channels are recorded: latest start to earliest end.
        rrow["start"], rrow["end"] = drows["start"].max(), drows["end"].min()
        if drows["nb"].nunique() > 1:
            print(f"WARNING: run {run}: channels give different neighbour times; using the first row's.",
                  file=sys.stderr)
        if drows["start"].nunique() > 1 or drows["end"].nunique() > 1:
            print(f"NOTE: run {run}: channel start/end times differ; the run is cut to "
                  f"{pd.to_datetime(rrow['start'], unit='s', utc=True):%Y-%m-%d %H:%M}–"
                  f"{pd.to_datetime(rrow['end'], unit='s', utc=True):%Y-%m-%d %H:%M} UTC on all channels.")
        R = Run(W[W.run == run], rrow, a, events, event_ends)
        runs[run] = R
        sb, sa = R.phases(R.nb)
        phase = np.where(sb, "before", np.where(sa, "after", "excluded"))
        phase_parts.append(pd.DataFrame({"run": run, "t_epoch": R.t, "phase": phase}))
        # data used and dropped, per channel
        for _, r in drows.iterrows():
            c = r["condition"]
            g = W[(W.run == run) & (W.device == r["device"])].drop_duplicates("t_epoch").set_index("t_epoch").reindex(R.t)
            own_bad = g["flag"].isin(["coverage", "saturated"]).to_numpy()
            missing = g["flag"].isna().to_numpy()
            drop_rows.append({
                "run": run, "channel": c, "device": r["device"], "expected_windows": len(R.t),
                "never_recorded": int(missing.sum()),
                "dropped_gaps": int((g["flag"] == "coverage").sum()),
                "dropped_saturated": int((g["flag"] == "saturated").sum()),
                "dropped_other_channel": int((~own_bad & ~missing & ~R.qc_ok).sum()),
                "left_out_by_design": int((R.qc_ok & ~sb & ~sa).sum()),
                "used_before": int(sb.sum()), "used_after": int(sa.sum())})
        # sudden jumps per channel, primary band, one-hour steps
        for _, r in drows.iterrows():
            c = r["condition"]
            y = np.where(R.ok[c], R.L[c][PRIM], np.nan)
            if np.isfinite(y).sum() < 30:
                continue
            for i, st, kind in detect_jumps(y, win=per_h, min_sep=per_h, burst_bins=3 * per_h):
                jrows.append({"run": run, "channel": c, "device": r["device"], "kind": kind,
                              "t_epoch": R.t[i], "hours": R.hours[i], "step_log10": st, "ratio": 10 ** st,
                              "nb": R.nb})
    J = pd.DataFrame(jrows)
    if len(J):
        ex_s = a.exclude_event_hours * 3600

        def why(row):
            if abs(row.t_epoch - row.nb) <= ex_s + a.bin_seconds:
                return "at the neighbour being added"
            for e, e_end, nt in zip(events, event_ends, event_notes):
                if e - 30 * 60 - a.bin_seconds <= row.t_epoch <= e_end + 30 * 60 + a.bin_seconds:
                    return "near a logged event" + (f" ({nt})" if nt else "")
            return "UNEXPLAINED"
        J["explained_by"] = J.apply(why, axis=1)

        def shared(row):
            if row.channel == "dummy":
                return ""
            o = J[(J.run == row.run) & (J.channel != row.channel) & (abs(J.t_epoch - row.t_epoch) <= 30 * 60)
                  & (np.sign(J.step_log10) == np.sign(row.step_log10))]
            return "also on " + "/".join(sorted(o.channel)) if len(o) else "this channel only"
        J["seen_elsewhere"] = J.apply(shared, axis=1)
        J["time_utc"] = pd.to_datetime(J.t_epoch, unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    J_out = J[["run", "channel", "device", "kind", "time_utc", "hours", "step_log10", "ratio", "explained_by",
               "seen_elsewhere"]] if len(J) else J
    J_out.to_csv(out / "jumps.csv", index=False)

    for run, R in runs.items():
        did, ch, (nb_, na_) = run_measures(R, R.nb, a.stat)
        rec = {"run": run, "site": design[design.run == run]["site"].iloc[0], "n_before": nb_, "n_after": na_}
        for m in MEASURES:
            rec[m] = did[m]
            for c in CONDS:
                rec[f"{c}_{m}"] = ch.get(c, {}).get(m, np.nan)
        for c in ("control", "test"):
            rr = design[(design.run == run) & (design.condition == c)]
            rec[c + "_device"] = rr["device"].iloc[0] if len(rr) else ""
            rec[c + "_sensor"] = rr["sensor_type"].iloc[0] if len(rr) else ""
            sb, sa = R.phases(R.nb)
            for col, key in (("temp_c", "dtemp"), ("rh_pct", "drh")):
                v = getattr(R, f"{col}_{c}")
                rec[f"{c}_{key}"] = (np.nanmean(v[sa]) - np.nanmean(v[sb])) if np.isfinite(v).any() else np.nan
        # within-run null
        if not a.no_null:
            N = null_distribution(R, a.stat)
            N.to_csv(out / f"null_run_{run}.csv", index=False)
            nulls[run] = N
            for m in MEASURES:
                v = N[m].to_numpy(float) if len(N) else np.array([])
                rec[f"null_p_{m}"] = empirical_p(v, did[m])
                rec[f"null_sd_{m}"] = float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else np.nan
                rec[f"null_mean_{m}"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                rec[f"null_pct_{m}"] = null_percentile(v, did[m])
            rec["null_n"] = int(len(N))
            adj = holm([rec[f"null_p_{m}"] for m in SECONDARY])
            for m, p in zip(SECONDARY, adj):
                rec[f"null_p_holm_{m}"] = p
        # pre-specified robustness checks (primary measure)
        single = J[(J.run == run) & (J.kind == "jump") & (J.channel != "dummy") & (J.explained_by == "UNEXPLAINED")
                   & (J.seen_elsewhere == "this channel only")] if len(J) else pd.DataFrame()
        pad = JUMP_PAD_H * 3600
        before_jumps = single[(single.t_epoch < R.nb) & (single.t_epoch > R.start + a.skip_start_hours * 3600)] \
            if len(single) else single
        extra = np.zeros(len(R.t), bool)
        for tj in (single.t_epoch if len(single) else []):
            extra |= (R.t + R.bin > tj - pad) & (R.t < tj + pad)
        checks = [("main: trimmed mean (as above)", {}, a.stat),
                  ("plain mean (old default)", {}, "mean"),
                  ("median instead of trimmed mean", {}, "median"),
                  ("first half of the after phase", {"half": 1}, a.stat),
                  ("second half of the after phase", {"half": 2}, a.stat),
                  (f"after phase starts {LATE_AFTER_H:g} h after the event", {"after_delay_h": LATE_AFTER_H}, a.stat)]
        if len(before_jumps):
            tj = before_jumps.t_epoch.max()
            lab = pd.to_datetime(tj, unit="s", utc=True).strftime("%d %b %H:%M UTC")
            checks.append((f"before ends {JUMP_PAD_H:g} h before the last single-channel jump ({lab})",
                           {"before_end": tj - pad}, a.stat))
        else:
            checks.append(("before ends before the last single-channel jump: no such jump, same as main",
                           {}, a.stat))
        checks.append((f"+/-{JUMP_PAD_H:g} h around {len(single)} single-channel jump(s) left out",
                       {"extra": extra}, a.stat))
        for lab, kw, how in checks:
            d_, _, (nb2, na2) = run_measures(R, R.nb, how, **kw)
            robust_rows.append({"run": run, "check": lab, "delta": d_["level"], "ratio": 10 ** d_["level"],
                                "n_before": nb2, "n_after": na2})
        S_rows.append(rec)
    S = pd.DataFrame(S_rows)
    S.to_csv(out / "runs_summary.csv", index=False)
    RB = pd.DataFrame(robust_rows)
    RB.to_csv(out / "robustness.csv", index=False)
    D = pd.DataFrame(drop_rows)
    D["share_clean"] = ((D.expected_windows - D.never_recorded - D.dropped_gaps - D.dropped_saturated)
                        / D.expected_windows.replace(0, np.nan)).round(2)
    D["share_used"] = ((D.used_before + D.used_after) / D.expected_windows.replace(0, np.nan)).round(2)
    D.to_csv(out / "dropped.csv", index=False)
    PH = pd.concat(phase_parts, ignore_index=True)
    W = W.merge(PH, on=["run", "t_epoch"], how="left")
    W["phase"] = W["phase"].fillna("excluded")
    W.drop(columns=[c for c in W.columns if c.startswith("p_")]).to_csv(out / "windows.csv", index=False)

    # exploratory sweep: level change (same statistic, no dummy subtraction) in every band
    sweep_names = [band_name(b) for b in SWEEP_BANDS if not is_slow(b) or b in a.slow_bands_used]
    sw_rows = []
    for run, R in runs.items():
        sb, sa = R.phases(R.nb)
        for n in sweep_names:
            dc = summarise(R.L["control"][n][sa], a.stat) - summarise(R.L["control"][n][sb], a.stat)
            dt = summarise(R.L["test"][n][sa], a.stat) - summarise(R.L["test"][n][sb], a.stat)
            sw_rows.append({"run": run, "band_hz": n, "control": dc, "test": dt, "did": dt - dc})
    SWr = pd.DataFrame(sw_rows)
    sw = []
    for n in sweep_names:
        v = SWr[SWr.band_hz == n]["did"]
        s = run_level(v)
        sw.append({"band_hz": n, "runs": s["n"], "mean_diff": s["mean"],
                   "power_ratio": 10 ** s["mean"] if s["n"] else np.nan, "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                   "p_signflip": sign_flip(v)[0] if s["n"] >= 2 else np.nan, "runs_positive": int((v > 0).sum())})
    SW = pd.DataFrame(sw)
    SW["p_holm"] = holm(SW["p_signflip"])
    SW.to_csv(out / "sweep.csv", index=False)

    # 4. report
    lines = []
    P = lines.append
    P("COINs Team 2 apple experiment: analysis report (analysis plan v1)")
    P("=" * 72)
    P(f"Runs analysed: {len(S)}   window = {a.bin_seconds}s   statistic per phase = {a.stat}"
      f"{' (10-90 %)' if a.stat == 'trimmed' else ''}   Welch segment = {a.segment_s}s   high-pass = {a.highpass} Hz")
    if skipped_slow:
        P(f"Slow bands skipped at this window length: {', '.join(skipped_slow)} Hz (use a longer --bin-seconds, e.g. 300, for them).")
    P("")
    P(f"DATA USED AND DROPPED ({a.bin_seconds}-second windows, per run and channel; also in dropped.csv)")
    P("  never_recorded = no file covered the window; dropped_gaps = more than "
      f"{(1 - a.min_coverage) * 100:g}% of samples missing; dropped_saturated = more than "
      f"{a.max_sat * 100:g}% of readings at the rails;")
    P("  dropped_other_channel = fine on this channel but another channel failed a check, so it is dropped on all")
    P("  channels; left_out_by_design = settling time, the hour either side of the neighbour, logged events.")
    P(D.to_string(index=False))
    P("  share_clean = recorded and passed the quality checks; share_used = actually used in the statistics.")
    P("")
    P("How to read the numbers: all measures are on log10 band power and compare test with control:")
    P("  delta = (test after - test before) - (control after - control before).")
    P("  0.30 means the test apple's power grew about 2x more than the control's; -0.30 about half.")
    P("  The dummy is NOT subtracted: in test minus control it cancels exactly, (T - D) - (C - D) = T - C.")
    P("  Its own change is shown as a quality check instead.")
    P("")
    P(f"PRIMARY: level change in {PRIM} Hz, {a.stat} per phase   [locked: {PRIMARY_LOCKED_ON}]")
    if PRIMARY_LOCKED_ON == "not locked yet":
        P("  WARNING: the primary measure is not locked. Lock it before analysing the confirmatory runs.")
    for _, r in S.iterrows():
        line = (f"  run {r['run']}:  control {r['control_level']:+.3f}   test {r['test_level']:+.3f}   "
                f"delta {r['level']:+.3f} (x{10 ** r['level']:.2f})   dummy {r['dummy_level']:+.3f}")
        if not a.no_null:
            line += (f"   fake-time p = {r['null_p_level']:.3f} (null mean {r['null_mean_level']:+.3f},"
                     f" SD {r['null_sd_level']:.3f}, real value above {r['null_pct_level']:.0f} % of {int(r['null_n'])} fake times)")
        P(line)
    if not a.no_null:
        P("  fake-time p = two-sided rank p: where the real delta falls among the fake ones (smaller tail x 2, +1")
        P("  correction). The fake values need not be centred on 0, so read it with the null mean. Fake events are placed every")
        P("  30 min inside the real before phase and inside the real after phase (each split on its own, >= 6 h from")
        P("  its ends), so no fake period contains the real event. Fake periods are shorter than the real ones and")
        P("  overlap heavily, so this is a rough guide, not a test. A single run is never confirmatory.")
    prim = run_level(S["level"])
    p_sf, p_min = sign_flip(S["level"])
    P(f"  ACROSS RUNS: n = {prim['n']}   mean delta = {prim['mean']:+.3f} (x{10 ** prim['mean']:.2f} in power)")
    if prim["n"] >= 2:
        P(f"  95% CI [{prim['ci_lo']:+.3f}, {prim['ci_hi']:+.3f}]   sign-flip permutation p = {p_sf:.3f} "
          f"(smallest possible with {prim['n']} runs: {p_min:.3f})   t-test p = {prim['p']:.3f}   d = {prim['dz']:.2f}")
        if p_min > ALPHA:
            P(f"  With {prim['n']} runs the sign-flip test cannot reach p < {ALPHA}: at least 6 runs are needed.")
        else:
            P(f"  Result: {'significant' if p_sf < ALPHA else 'not significant'} at alpha {ALPHA} (sign-flip test).")
    else:
        P("  Not enough runs for a test across runs (need at least 2; the sign-flip test needs 6 to reach p < 0.05).")
    warn = []
    if len(J):
        bad = J[(J.kind == "jump") & (J.explained_by == "UNEXPLAINED") & (J.channel != "dummy")
                & (J.seen_elsewhere == "this channel only")]
        if len(bad):
            warn.append(f"{len(bad)} sudden jump(s) on a single apple channel with no matching event (runs "
                        f"{sorted(set(bad.run))}). A jump like this can fake or hide an effect: see the robustness "
                        "checks and SUDDEN LEVEL JUMPS below.")
    qc_bad = S[S["dummy_level"].abs() > a.dummy_qc]
    if len(qc_bad):
        warn.append(f"the dummy itself changed by more than {a.dummy_qc:g} log10 in run(s) {list(qc_bad.run)}: "
                    "something affected the whole setup or room. Report these runs with this warning.")
    if clim is not None:
        dT = (S["test_dtemp"] - S["control_dtemp"]).abs()
        dH = (S["test_drh"] - S["control_drh"]).abs()
        if (dT > 1.0).any() or (dH > 10.0).any():
            warn.append("temperature or humidity changed very differently in the test and control bags "
                        f"(largest gap {np.nanmax(dT):.1f} C, {np.nanmax(dH):.0f}% humidity).")
    if S["site"].nunique() > 1 and S.groupby("site").size().min() < 2:
        warn.append("one site has only one run: site and run cannot be separated.")
    for w_ in warn:
        P("  WARNING: " + w_)
    P("")
    P("SECONDARY MEASURES (pre-specified; test minus control, after vs before; Holm-adjusted over these three)")
    for m in SECONDARY:
        P(f"  {LABEL[m]}:")
        for _, r in S.iterrows():
            line = f"    run {r['run']}: control {r['control_' + m]:+.4f}   test {r['test_' + m]:+.4f}   delta {r[m]:+.4f}"
            if not a.no_null:
                line += (f"   fake-time p = {r['null_p_' + m]:.3f}, Holm {r['null_p_holm_' + m]:.3f}"
                         f" (null SD {r['null_sd_' + m]:.4f})")
            P(line)
    if len(S) >= 2:
        ps = [sign_flip(S[m])[0] for m in SECONDARY]
        for m, p, ph in zip(SECONDARY, ps, holm(ps)):
            s = run_level(S[m])
            P(f"  across runs, {m}: mean {s['mean']:+.4f}   sign-flip p {p:.3f}   Holm {ph:.3f}")
    P("  trend = slope of log10 power per hour (after minus before); pattern = distance between the before and after")
    P("  profiles of relative band power across 0.5-20 Hz (overall level removed; always >= 0 per apple, so the")
    P("  delta says whether the test apple's pattern moved more than the control's).")
    P("")
    P("EXPLORATORY: jumpiness (median size of the step between neighbouring windows, each apple on its own signal)")
    for _, r in S.iterrows():
        P(f"    run {r['run']}: control {r['control_jumpiness']:+.4f}   test {r['test_jumpiness']:+.4f}   "
          f"delta {r['jumpiness']:+.4f}" + ("" if a.no_null else f"   fake-time p = {r['null_p_jumpiness']:.3f}"))
    P("  Jumpiness depends strongly on the window length, so it is exploratory only.")
    P("")
    P(f"ROBUSTNESS CHECKS (pre-specified, primary measure; also in robustness.csv)")
    for run in RB.run.unique():
        P(f"  run {run}:")
        for _, r in RB[RB.run == run].iterrows():
            P(f"    {r['check']:<80s} {r['delta']:+.3f} (x{r['ratio']:.2f})   windows {r['n_before']}/{r['n_after']}")
    P("  If these disagree in sign or size with the main line, the result depends on a choice and is not robust.")
    P("")
    P("EXPLORATORY FREQUENCY SWEEP (level change per band, same statistic; also in sweep.csv)")
    if len(S) >= 2:
        P(f"  p = sign-flip test across runs; p_holm corrects for looking at {len(SW)} bands at once.")
    else:
        P("  Per-run values only: a p-value across runs needs at least 2 runs.")
    piv = SWr.pivot(index="band_hz", columns="run", values="did").reindex(sweep_names).dropna(how="all")
    if len(S) >= 2:
        piv = piv.join(SW.set_index("band_hz")[["mean_diff", "p_signflip", "p_holm"]])
    P(piv.round(3).rename(columns=lambda c: f"run {c}" if not isinstance(c, str) else c).to_string())
    P("  Bands above about 20 Hz carry little signal on the DIY boards (on-board low-pass ~21 Hz).")
    P("")
    P(f"SUDDEN LEVEL JUMPS ({PRIM} Hz; a change of at least 0.15 in log10, about 1.4x, within one hour;"
      " a burst is undone within 3 hours)")
    P("  The detector runs on every window that passed the quality checks, including windows left out on purpose.")
    if len(J):
        P(J_out.assign(hours=J_out.hours.round(1), step_log10=J_out.step_log10.round(2),
                       ratio=J_out.ratio.round(2)).to_string(index=False))
        P("  A jump on ONE channel with nothing in the event log can fake or hide an effect: see the robustness checks.")
    else:
        P("  none found")
    P("")
    if S["site"].nunique() > 1:
        P("RESULTS PER SITE (primary measure; all runs are pooled above whatever the sites show, rule fixed in advance)")
        for site, gs in S.groupby("site"):
            rs = run_level(gs["level"])
            P(f"  {site}: runs {rs['n']}   mean delta {rs['mean']:+.3f}   per run: "
              + ", ".join(f"{v:+.3f}" for v in gs["level"].dropna()))
        P("")
    if clim is not None:
        P("TEMPERATURE AND HUMIDITY")
        for _, r in S.iterrows():
            dt = r["test_dtemp"] - r["control_dtemp"]
            dh = r["test_drh"] - r["control_drh"]
            fmt = lambda v, u, d: f"{v:+.{d}f}{u}" if np.isfinite(v) else "no logger"
            P(f"  run {r['run']}:  temperature control {fmt(r['control_dtemp'], ' C', 2)}, test {fmt(r['test_dtemp'], ' C', 2)} "
              f"(diff {fmt(dt, ' C', 2)});   humidity control {fmt(r['control_drh'], '%', 1)}, "
              f"test {fmt(r['test_drh'], '%', 1)} (diff {fmt(dh, '%', 1)})")
        P("  Rank correlation between each apple's signal (primary band) and its bag climate, over the windows used:")
        for (run, cond), gg in W[(W.condition != "dummy") & W.phase.isin(["before", "after"])].groupby(["run", "condition"]):
            parts_ = []
            for col, lab in (("temp_c", "temperature"), ("rh_pct", "humidity")):
                if col not in gg:
                    continue
                d_ = gg[["log_main", col]].dropna()
                if len(d_) >= 30 and d_[col].nunique() > 3:
                    rho, _ = stats.spearmanr(d_["log_main"], d_[col])
                    parts_.append(f"{lab} rho {rho:+.2f}")
            P(f"    run {run} {cond}: " + (", ".join(parts_) if parts_ else "no climate logger for this bag"))
        P("  Strong correlations (more than about 0.5) mean the signal moves with the climate: treat the result with care.")
        P("")
    if a.weights:
        wt = pd.read_csv(a.weights)
        wt["loss_pct"] = ((wt["weight_start_g"] - wt["weight_end_g"]) / wt["weight_start_g"] * 100).round(1)
        P("APPLE WEIGHT LOSS (start to end)")
        P(wt.to_string(index=False))
        P("")
    recs = []
    for _, r in S.iterrows():
        for cond in ("control", "test"):
            recs.append({"run": r["run"], "is_test": int(cond == "test"), "sensor": r[cond + "_sensor"],
                         "delta": r[cond + "_level"]})
    R_ = pd.DataFrame(recs).dropna(subset=["delta", "sensor"])
    P("SENSOR TYPE AS A CONTROL VARIABLE (apple channels, level change in the primary band)")
    if len(R_):
        types = sorted(R_["sensor"].unique())
        X = np.column_stack([np.ones(len(R_)), R_["is_test"].to_numpy()] +
                            [(R_["sensor"] == t).astype(float).to_numpy() for t in types[1:]])
        fit = ols(X, R_["delta"].to_numpy(), ["intercept", "test vs control"] +
                  [f"sensor {t} vs {types[0]}" for t in types[1:]])
        P(fit.round(3).to_string() if fit is not None else f"  Too few data points ({len(R_)}): needs more runs.")
    else:
        P("  not available")
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 5. figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures")
        return
    colours = {"dummy": "#8a8a8a", "control": "#2E75B6", "test": "#ED7D31"}
    for run, R in runs.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        for c in CONDS:
            if not R.present[c]:
                continue
            y = pd.Series(np.where(R.ok[c], R.L[c][PRIM], np.nan), index=R.hours)
            ax.plot(R.hours, y, ".", ms=1.5, color=colours[c], alpha=0.25)
            ax.plot(R.hours, y.rolling(per_h, min_periods=per_h // 2, center=True).median(), "-",
                    color=colours[c], lw=1.8, label=f"{c} (1 h median)")
        ax.axvline((R.nb - R.start) / 3600, color="k", ls="--", lw=1, label="neighbour added")
        ax.set_xlabel("hours since start")
        ax.set_ylabel(f"log10 band power {PRIM} Hz")
        ax.set_title(f"Run {run}: each channel on its own signal (no dummy subtraction)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"run_{run}.png", dpi=130)
        plt.close(fig)
        if run in nulls and len(nulls[run]):
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.hist(nulls[run]["level"].dropna(), bins=30, color="#bbbbbb")
            obs = S[S.run == run]["level"].iloc[0]
            ax.axvline(obs, color="#ED7D31", lw=2, label=f"real event: {obs:+.3f}")
            ax.set_xlabel(f"delta at fake event times (level {PRIM} Hz, log10)")
            ax.set_ylabel("fake event times")
            ax.set_title(f"Run {run}: how big the primary delta gets by chance")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(out / f"null_run_{run}.png", dpi=130)
            plt.close(fig)
    for run in sorted(design["run"].unique()):
        plot_spectrogram(run, [r for _, r in design[design.run == run].iterrows()], spectra, freqs, a, out, plt)
    fig, ax = plt.subplots(figsize=(9, 4))
    xpos = np.arange(len(SW))
    ax.bar(xpos, SW["mean_diff"], color="#9DC3E6")
    for i, n in enumerate(SW["band_hz"]):
        vals = SWr[SWr.band_hz == n]["did"].dropna()
        ax.plot([i] * len(vals), vals, "o", color="#1F3864", ms=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(list(SW["band_hz"]), fontsize=8)
    ax.set_xlabel("frequency band (Hz)")
    ax.set_ylabel("test - control change (log10)")
    ax.set_title("Exploratory sweep: bars = mean over runs, dots = single runs")
    fig.tight_layout()
    fig.savefig(out / "sweep.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in S.iterrows():
        ax.plot([0, 1, 2, 3], [r["dummy_level"], r["control_level"], r["test_level"], r["level"]],
                "o-", alpha=0.7, label=f"run {r['run']}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["dummy (QC)", "control", "test", "test - control"])
    ax.set_ylabel(f"change in log10 power {PRIM} Hz")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
