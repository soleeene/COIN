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

What this script does (exploratory analysis; every measure is reported side by side, none is "locked")
  1. Reads the 5-minute WAV chunks written by the Biolingo server and cuts every
     channel into short windows on a common time grid (default 60 s). Raw 400 Hz files get the box's own
     filter in software first (half power at about 14 Hz, about -6 dB at 20 Hz, 50 Hz notch, 4x decimation).
  2. For each window computes band power (Welch PSD, log10) in many bands, a noise index (raw 400 Hz: mean PSD
     105-195 Hz without +/-2 Hz at 100 and 150 Hz, before the filter; 100 Hz runs: 35-45 Hz), the DC level and
     the 50 Hz pickup.
  3. Drops windows that are saturated or have gaps. A window that fails on ANY
     channel is dropped on ALL channels of that run, so the channels always cover
     the same time. Settling time, the hour either side of the neighbour, and
     logged events are left out on all channels too. Segment rule (default; --full-run turns it off): the after
     phase ends at the first logged restart or contact event (events "kind" column); runs with under 12 h after
     the neighbour are flagged.
  4. Measures, per run, all as difference-in-differences of log10 values (10-90 % trimmed mean per phase):
         delta = (test after - test before) - (control after - control before)
     level 0.5-2 Hz, level 2-5 Hz, level 5-20 Hz (noise check: at the boxes' noise floor), trend, tilt
     (log 2-5 minus log 10-20 Hz), pattern, jumpiness (exploratory) and the noise index itself.
     The dummy is NOT subtracted: in test minus control it cancels exactly,
     (T - D) - (C - D) = T - C. The dummy's own before/after change is a quality check.
  5. Within one run: the same delta at many FAKE event times (every 30 min, placed
     inside the real before phase and inside the real after phase, >= 6 h from the
     ends of each, so no fake period contains the real event) gives a null
     distribution: rank p, z, and a null-based 95 % interval (effects.csv). The fake periods are shorter than
     the real ones and overlap heavily, so this is a rough guide, not a test. Holm over the family
     0.5-2, 2-5, trend, tilt, pattern; everything else is descriptive (robustness and sweep rows: BH-adjusted).
  6. Across runs: equal weight per run; t-interval only from 3 runs; exact sign-flip test (with 2 runs its
     p cannot go below 0.5).
  7. Robustness rows, each with its own fake-event null: statistic, halves of the after phase, later start,
     jumps left out, equal 12 h windows, night only, band / noise, interference lines removed, time-of-day
     matched fakes, unexplained contact events left out.
  8. Contact events found in the signal (DC, noise index, 50 Hz, SD), event-size table, change points
     (ruptures) and time to divergence.

Input
  --data    folder with the server's files (<device>/<device>_<UTC>_<epoch>.wav)
  --design  CSV, one row per run x device (see design_example.csv)
  --events  optional CSV(s) with a column "time" (UTC), optionally "note" and "kind" (handling / restart /
            contact / touch / note): bag openings, touches, restarts.
            Windows within --exclude-events-min of an event are dropped on all channels. An optional "end"
            column (UTC) turns a row into a time window (e.g. lost electrode contact): every window from
            time to end, plus the same margin, is dropped on all channels.
  --climate optional CSV with columns time (UTC), sensor, temp_c, humidity. "sensor" is the logger id of a bag
            (column "logger" in the design file, default = the device name) or "room".
  --weights optional CSV (run, role, weight_start_g, weight_end_g): weight loss per apple goes into the report.
  The design file may also have a "site" column (e.g. switzerland / germany): results are then shown per site.

Output (in --out)
  report.txt, windows.csv, runs_summary.csv, effects.csv, null_run_<id>.csv, robustness.csv, sweep.csv,
  sweep_per_run.csv, contact_events.csv, event_shifts.csv, changepoints.csv, divergence.csv, dropped.csv,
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
from scipy.ndimage import median_filter, uniform_filter1d

# ----- bands and measures ---------------------------------------------------
# EXPLORATORY FRAMING (team decision, Dec 2026): every measure is reported side by side; none is singled out.
# Bands are listed in this order:
#   0.5-2 Hz  the only band clearly above the boxes' noise floor (verified on Testrun 2 raw data, Dec 2026)
#   2-5 Hz    the band Peter's August pilot found most discriminating; kept for continuity
#   5-20 Hz   NOISE CHECK: at the boxes' own noise floor (0.97-1.06x floor), so it tracks electronics, not fruit
LEVEL_BANDS = [(0.5, 2.0), (2.0, 5.0), (5.0, 20.0)]
PRIMARY_BAND = (2.0, 5.0)        # Hz: the band used for jump detection, run plots and the old "level" column
SECONDARY_BAND = (5.0, 20.0)     # Hz (kept for older scripts; now the noise-check band)
TILT_BANDS = ((2.0, 5.0), (10.0, 20.0))   # tilt = log(2-5) - log(10-20): a pure gain change cancels out
NOISE_RAW_HZ = (105.0, 195.0)    # noise index from raw 400 Hz data (flat floor, no biology possible)
NOISE_RAW_EXCL = (100.0, 150.0)  # +/- 2 Hz left out around these (mains harmonics)
NOISE_100_HZ = (35.0, 45.0)      # noise index for runs stored at 100 Hz (attenuated by the box filter; changes
                                 # within a channel are still valid)
LINE_SPIKE = 1.6                 # interference-line removal: PSD bins > 1.6x their 9-bin running median
CLIMATE_GLITCH_C = 5.0          # a temperature reading this far from both neighbours is dropped as a glitch
SEGMENT_KINDS = ("restart", "contact")   # segment rule: the after phase ends at the first such logged event
SEGMENT_MIN_AFTER_H = 12.0       # flag a run if less than this is left after the neighbour
TRIM = 0.10                      # trimmed mean: drop the lowest and highest 10 % of windows per phase
ALPHA = 0.05
# Pattern ("shape") measure: relative power across these bands, overall level removed (MFCC-like idea).
SHAPE_BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0)]
# Within-run null (fake event times) and pre-specified robustness settings
NULL_STEP_S = 1800               # a fake event every 30 minutes
NULL_EDGE_H = 6.0                # fake events at least this far from the start and end of the run
JUMP_PAD_H = 1.5                 # robustness: hours left out around single-channel jumps / before such a jump
LATE_AFTER_H = 6.0               # robustness: the after phase starts this many hours after the event
# Exploratory frequency sweep. Note: the DIY boards' low-pass has half power at about 14 Hz and is about -6 dB at
# 20 Hz (see box_filter_gain_db), so bands above 20 Hz carry little.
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


ALL_BANDS = list(dict.fromkeys(LEVEL_BANDS + [PRIMARY_BAND, SECONDARY_BAND] + SHAPE_BANDS + SWEEP_BANDS))
PRIM, SEC = band_name(PRIMARY_BAND), band_name(SECONDARY_BAND)
LEVEL_NAMES = [band_name(b) for b in LEVEL_BANDS]


def is_slow(b):
    return b[1] <= SLOW_MAX_HZ


# ------------------------------------------------------------------ reading
def find_files(data_dirs):
    """device -> sorted list of (start_epoch, path). Several folders may be given (e.g. two runs analysed
    together); a device's files from all of them are merged (runs never overlap in time)."""
    out = {}
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    paths = [p for d in data_dirs for p in Path(d).rglob("*.wav")]
    for p in paths:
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
#   1. one-pole low-pass       y[n] = 0.25*x[n] + 0.75*y[n-1]           (LP_ALPHA = 0.25; the firmware calls it
#                              "~21 Hz", but together with the notch the whole chain halves power at about 14 Hz
#                              and is about -6 dB at 20 Hz, computed from these constants with box_filter_gain_db)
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


def box_filter_gain_db(freqs_hz):
    """Gain of the whole box chain (low-pass + 50 Hz moving average) in dB at the given frequencies."""
    b, a_ = box_filter_coeffs()
    _, h = signal.freqz(b, a_, worN=np.asarray(freqs_hz, float), fs=BOX_RAW_FS)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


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
           "std_mv": np.nan, "dc_mv": np.nan, "p_noise": np.nan, "p_line50": np.nan, "flag": "ok"}
    for b in ALL_BANDS:
        out["p_" + band_name(b)] = np.nan
    for n in LEVEL_NAMES:
        out["pc_" + n] = np.nan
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
    x = np.interp(idx, idx[obs], arr[obs]) / 10.0          # mV (gaps up to 5 % filled by linear interpolation)
    out["dc_mv"] = float(x.mean())                         # DC level: electrode/contact steps show up here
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
    # noise index for 100 Hz runs (raw runs overwrite it with the raw 105-195 Hz floor in load_device)
    m_noise = (f >= NOISE_100_HZ[0]) & (f <= NOISE_100_HZ[1]) & ~near_mains
    if m_noise.sum() >= 2:
        out["p_noise"] = float(np.mean(p[m_noise]))
    # interference-line removal (robustness): bins sticking out more than LINE_SPIKE x their 9-bin running median
    # are replaced by that median before summing the band
    med = median_filter(p, size=9, mode="nearest")
    pc = np.where(p > LINE_SPIKE * med, med, p)
    for b in LEVEL_BANDS:
        m = (f >= b[0]) & (f <= b[1]) & ~near_mains
        if m.sum() >= 2:
            out["pc_" + band_name(b)] = float(pc[m].sum() * df)
    out["std_mv"] = float(x.std())
    out["_psd"] = p.astype(np.float32)      # kept for the spectrograms
    out["_f"] = f.astype(np.float32)
    return out


def raw_features(arr, fs):
    """Noise index and 50 Hz mains pickup from the RAW (unfiltered) window, before the box filter.
    noise = mean power density 105-195 Hz (no biology possible there; flat floor), leaving out +/-2 Hz around
    100 and 150 Hz. line50 = power 49-51 Hz."""
    obs = ~np.isnan(arr)
    if obs.mean() < 0.5:
        return np.nan, np.nan
    idx = np.arange(len(arr))
    x = np.interp(idx, idx[obs], arr[obs]) / 10.0
    x = x - x.mean()
    nper = min(int(round(4 * fs)), len(x))
    f, p = signal.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
    m = (f >= NOISE_RAW_HZ[0]) & (f <= NOISE_RAW_HZ[1])
    for c in NOISE_RAW_EXCL:
        m &= np.abs(f - c) > 2.0
    ml = (f >= 49.0) & (f <= 51.0)
    df = float(f[1] - f[0])
    return (float(np.mean(p[m])) if m.sum() >= 2 else np.nan,
            float(p[ml].sum() * df) if ml.sum() >= 1 else np.nan)


def load_device(files, a):
    """All windows of one device, aligned to a common epoch grid (window k covers k*bin ... (k+1)*bin)."""
    rows, buf, spectra, hold = [], {}, {}, {}
    rbuf = {}                                            # raw 400 Hz windows (noise index, 50 Hz line)
    raw_rates = {}                                       # original sample rate -> number of files
    L = lambda fs: int(round(a.bin_seconds * fs))

    def finalize(b):
        arr, fs = buf.pop(b)
        row = bin_features(b * a.bin_seconds, arr, fs, a)
        if b in rbuf:
            rarr, rfs = rbuf.pop(b)
            pn, pl = raw_features(rarr, rfs)
            row["p_noise"], row["p_line50"] = pn, pl
        psd, fr = row.pop("_psd", None), row.pop("_f", None)
        if psd is not None:
            spectra[row["t_epoch"]] = psd
            hold.setdefault("f", fr)
        rows.append(row)

    for epoch, path in files:
        fs, x = read_wav(path)
        fs_raw = fs
        if a.match_box_filter and fs == BOX_RAW_FS:      # raw file: apply the box's own chain, now 100 Hz
            # keep the raw readings for the noise index and mains pickup (computed before the filter)
            Lr = int(round(a.bin_seconds * fs))
            i = 0
            while i < len(x):
                t = epoch + i / fs
                b = int(np.floor(t / a.bin_seconds))
                j = min(len(x), int(np.ceil(((b + 1) * a.bin_seconds - epoch) * fs)))
                j = max(j, i + 1)
                off = int(round((t - b * a.bin_seconds) * fs))
                if b not in rbuf:
                    rbuf[b] = [np.full(Lr, np.nan, np.float32), fs]
                end = min(Lr, off + (j - i))
                if end > off:
                    rbuf[b][0][off:end] = x[i:i + (end - off)]
                i = j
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
    rbuf.clear()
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
    c = c.sort_values(["sensor", "t_epoch"]).reset_index(drop=True)
    # plausibility check: a single reading more than 5 C away from BOTH neighbours (same sensor) is a logger glitch
    g = c.groupby("sensor")["temp_c"]
    dp, dn = c["temp_c"] - g.shift(1), c["temp_c"] - g.shift(-1)
    bad = (dp.abs() > CLIMATE_GLITCH_C) & (dn.abs() > CLIMATE_GLITCH_C) & (np.sign(dp) == np.sign(dn))
    glitches = c[bad][["time", "sensor", "temp_c", "rh_pct"]].copy()
    c = c[~bad].sort_values("t_epoch")
    c.attrs["glitches"] = glitches
    return c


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
        self.Lc, self.noise, self.dc, self.line50, self.sd = {}, {}, {}, {}, {}
        for cond in CONDS:
            g = W_run[W_run.condition == cond].drop_duplicates("t_epoch").set_index("t_epoch").reindex(self.t)
            self.present[cond] = len(W_run[W_run.condition == cond]) > 0
            self.ok[cond] = g["flag"].eq("ok").to_numpy()
            self.L[cond] = {b: np.log10(g["p_" + b].where(g["p_" + b] > 0).to_numpy(float))
                            for b in [band_name(x) for x in ALL_BANDS]}
            self.P[cond] = np.column_stack([g["p_" + band_name(b)].to_numpy(float) for b in SHAPE_BANDS])
            lg = lambda col: np.log10(g[col].where(g[col] > 0).to_numpy(float)) if col in g else np.full(len(self.t), np.nan)
            self.Lc[cond] = {n: lg("pc_" + n) for n in LEVEL_NAMES}        # interference lines removed
            self.noise[cond] = lg("p_noise")                               # log10 noise index
            self.line50[cond] = lg("p_line50")                             # log10 50 Hz pickup (raw runs only)
            self.dc[cond] = g["dc_mv"].to_numpy(float) if "dc_mv" in g else np.full(len(self.t), np.nan)
            self.sd[cond] = g["std_mv"].to_numpy(float) if "std_mv" in g else np.full(len(self.t), np.nan)
            self.L[cond]["tilt"] = self.L[cond][band_name(TILT_BANDS[0])] - self.L[cond][band_name(TILT_BANDS[1])]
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

    def phases(self, e, before_end=None, after_delay_h=0.0, extra=None, half=None, lo=None, hi=None, W=None):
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
        if W is not None:                     # equal windows of W hours each side (outside the +/- cut)
            sb = sb & (self.t >= e - self.ex - W * 3600)
            sa = sa & (t_end <= e + self.ex + W * 3600)
        if half in (1, 2):
            idx = np.where(sa)[0]
            keep = idx[: len(idx) // 2] if half == 1 else idx[len(idx) // 2:]
            sa = np.zeros(len(self.t), bool)
            sa[keep] = True
        return sb, sa


def channel_measures(R, cond, sb, sa, how):
    """Before/after changes for one channel. All on log10 band power, no dummy subtraction."""
    y = R.L[cond][PRIM]
    chg = lambda v: summarise(v[sa], how) - summarise(v[sb], how)
    out = {f"level_{n}": chg(R.L[cond][n]) for n in LEVEL_NAMES}
    out["level"] = out[f"level_{PRIM}"]                 # alias kept for older scripts (2-5 Hz)
    out["level_secondary"] = out[f"level_{SEC}"]        # alias (5-20 Hz)
    out["tilt"] = chg(R.L[cond]["tilt"])
    out["noise"] = chg(R.noise[cond])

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


# Every measure is reported side by side (exploratory). The Holm family is the five measures that could show an
# apple effect; the 5-20 Hz level (noise check), the noise index itself and jumpiness are descriptive.
MEASURES = [f"level_{n}" for n in LEVEL_NAMES] + ["trend", "tilt", "pattern", "jumpiness", "noise",
                                                  "level", "level_secondary"]
FAMILY = [f"level_{LEVEL_NAMES[0]}", f"level_{LEVEL_NAMES[1]}", "trend", "tilt", "pattern"]
SECONDARY = FAMILY                                       # kept name for older code
REPORTED = [f"level_{n}" for n in LEVEL_NAMES] + ["trend", "tilt", "pattern", "jumpiness", "noise"]
LABEL = {f"level_{LEVEL_NAMES[0]}": f"level {LEVEL_NAMES[0]} Hz (above the noise floor)",
         f"level_{LEVEL_NAMES[1]}": f"level {LEVEL_NAMES[1]} Hz (pilot band, barely above the floor)",
         f"level_{LEVEL_NAMES[2]}": f"level {LEVEL_NAMES[2]} Hz (noise check: at the boxes' noise floor)",
         "trend": f"trend change ({PRIM} Hz slope per hour)",
         "tilt": f"tilt change (log {band_name(TILT_BANDS[0])} minus log {band_name(TILT_BANDS[1])} Hz)",
         "pattern": "pattern change (relative band powers 0.5-20 Hz, distance)",
         "jumpiness": f"jumpiness ({PRIM} Hz, exploratory)",
         "noise": "noise index (electronics/electrode floor; quality check)",
         "level": f"level {PRIM} Hz", "level_secondary": f"level {SEC} Hz"}
RATIO_MEASURES = {f"level_{n}" for n in LEVEL_NAMES} | {"tilt", "noise", "level", "level_secondary"}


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


def bh(pvals):
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN). Used for the descriptive rows (robustness, sweep)."""
    p = np.asarray(pvals, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    m = len(ok)
    if m == 0:
        return adj
    order = ok[np.argsort(p[ok])][::-1]                 # largest first
    prev = 1.0
    for k, i in enumerate(order):
        prev = min(prev, p[i] * m / (m - k))
        adj[i] = prev
    return adj


def null_effect(null, obs):
    """Effect size of a real delta against its fake-event null.
    interval = obs - [97.5 %, 2.5 %] quantiles of (null - null mean): the spread seen by chance, put around the real
    value (a 'null-based 95 % interval'). z = (obs - null mean) / null SD. p = two-sided rank p (see empirical_p);
    at_min = p is the smallest this many fake times can give, 2 / (n + 1)."""
    v = np.asarray(null, float)
    v = v[np.isfinite(v)]
    nan = {"null_mean": np.nan, "null_sd": np.nan, "lo": np.nan, "hi": np.nan, "z": np.nan, "p": np.nan,
           "pct": np.nan, "n_fake": int(len(v)), "p_at_min": False}
    if len(v) < 2 or not np.isfinite(obs):
        return nan
    mu, sd = float(v.mean()), float(v.std(ddof=1))
    c = v - mu
    p = empirical_p(v, obs)
    return {"null_mean": mu, "null_sd": sd, "lo": float(obs - np.quantile(c, 0.975)),
            "hi": float(obs - np.quantile(c, 0.025)), "z": (obs - mu) / sd if sd > 0 else np.nan, "p": p,
            "pct": null_percentile(v, obs), "n_fake": int(len(v)), "p_at_min": bool(p <= 2.0 / (len(v) + 1) + 1e-12)}


def fake_times(R, edge_h=NULL_EDGE_H, tod_of=None):
    """Fake event times as in null_distribution: every NULL_STEP_S inside the real before phase and inside the
    real after phase, at least edge_h from the ends of each. tod_of: keep only fakes within +/- 1 h of this time's
    clock time (time-of-day matched null)."""
    out = []
    for lo, hi in ((R.start, R.nb), (R.nb, R.end)):
        evs = np.arange(lo + edge_h * 3600, hi - edge_h * 3600 + 1, NULL_STEP_S)
        if tod_of is not None:
            d = (evs - tod_of) % 86400
            evs = evs[np.minimum(d, 86400 - d) <= 3600]
        out += [(e, lo, hi) for e in evs]
    return out


def did_simple(R, arrays, sb, sa, how):
    """Test-minus-control before/after change of one per-window series (arrays: cond -> values)."""
    if sb.sum() < R.min_n or sa.sum() < R.min_n:
        return np.nan
    ch = {c: summarise(arrays[c][sa], how) - summarise(arrays[c][sb], how) for c in ("test", "control")}
    return ch["test"] - ch["control"]


def check_with_null(R, arrays, how, kw=None, null_kw=None, edge_h=NULL_EDGE_H, tod=False, with_null=True):
    """One robustness row: the real delta with these settings, and a fake-event null built the same way."""
    kw = kw or {}
    sb, sa = R.phases(R.nb, **kw)
    obs = did_simple(R, arrays, sb, sa, how)
    rec = {"delta": obs, "n_before": int(sb.sum()), "n_after": int(sa.sum())}
    if with_null:
        nk = kw if null_kw is None else null_kw
        vals = [did_simple(R, arrays, *R.phases(e, lo=lo, hi=hi, **nk), how)
                for e, lo, hi in fake_times(R, edge_h, R.nb if tod else None)]
        rec.update(null_effect(vals, obs))
    return rec


def night_mask(t_epoch, bin_s, tz="Europe/Zurich", start_h=22, end_h=6):
    """True for windows whose centre falls between 22:00 and 06:00 local time (fewer people, less handling)."""
    h = pd.to_datetime(np.asarray(t_epoch) + bin_s / 2, unit="s", utc=True).tz_convert(tz).hour
    return np.asarray((h >= start_h) | (h < end_h))


def rolling_step(x, k):
    """step[i] = median of x[i:i+k] minus median of x[i-k:i] (NaN where either side has under half its windows)."""
    s = pd.Series(np.asarray(x, float))
    mp = max(k // 2, 2)
    prev = s.rolling(k, min_periods=mp).median().shift(1)
    nxt = s[::-1].rolling(k, min_periods=mp).median()[::-1]
    return (nxt - prev).to_numpy()


def peaks_over(step, thr, min_sep):
    """Indices where |step| > thr, keeping only the biggest within min_sep windows."""
    cand = sorted(np.where(np.abs(np.nan_to_num(step)) > thr)[0], key=lambda i: -abs(step[i]))
    keep = []
    for i in cand:
        if all(abs(i - j) >= min_sep for j in keep):
            keep.append(i)
    return sorted(keep)


CONTACT_DC_MV = 3.0                 # DC step (60-s means, 30-min medians either side)
CONTACT_NOISE = np.log10(1.5)       # noise-index step (log10)
CONTACT_LINE50 = np.log10(3.0)      # 50 Hz pickup step (log10; raw 400 Hz runs only)
CONTACT_SD_X = 10.0                 # a window's SD above 10x the channel's median SD
CONTACT_HALF_MIN = 30               # half-width (min) of the medians, of 'explained', and of the robustness cut


def detect_contact_events(R, run, events, event_ends, event_notes, event_kinds):
    """Signs of electrode/contact trouble on each channel, found without the event log: a step in the DC level,
    in the noise index or in the 50 Hz pickup, or a window far noisier than usual. Each is then matched against
    the event log (+/- 30 min) and the neighbour time."""
    k = max(int(round(CONTACT_HALF_MIN * 60 / R.bin)), 2)
    rows = []
    for c in CONDS:
        if not R.present[c]:
            continue
        ok = R.ok[c]
        crit = {"dc_mv": (np.where(ok, R.dc[c], np.nan), CONTACT_DC_MV),
                "noise_log10": (np.where(ok, R.noise[c], np.nan), CONTACT_NOISE),
                "line50_log10": (np.where(ok, R.line50[c], np.nan), CONTACT_LINE50)}
        hits = []
        for name, (x, thr) in crit.items():
            if np.isfinite(x).sum() < 4 * k:
                continue
            st = rolling_step(x, k)
            for i in peaks_over(st, thr, 2 * k):
                hits.append((i, name, float(st[i])))
        sd = np.where(ok, R.sd[c], np.nan)
        if np.isfinite(sd).any():
            med = np.nanmedian(sd)
            big = np.where(np.nan_to_num(sd) > CONTACT_SD_X * med)[0]
            grp = []
            for i in big:
                if grp and i - grp[-1][-1] <= k:
                    grp[-1].append(i)
                else:
                    grp.append([i])
            for g in grp:
                hits.append((g[0], "sd_x_median", float(np.nanmax(sd[g]) / med)))
        hits.sort()
        merged = []                                  # one event per channel when criteria fire within 30 min
        for i, name, val in hits:
            if merged and i - merged[-1]["i_last"] <= k:
                merged[-1]["i_last"] = i
                merged[-1][name] = val if name not in merged[-1] or abs(val) > abs(merged[-1][name]) else merged[-1][name]
            else:
                merged.append({"i": i, "i_last": i, name: val})
        for ev in merged:
            t = R.t[ev["i"]]
            why = ""
            if abs(t - R.nb) <= R.ex + CONTACT_HALF_MIN * 60:
                why = "neighbour added"
            for e, e_end, nt, kd in zip(events, event_ends, event_notes, event_kinds):
                if e - CONTACT_HALF_MIN * 60 - R.bin <= t <= e_end + CONTACT_HALF_MIN * 60 + R.bin:
                    why = f"logged {kd or 'event'}: {nt}"[:90]
                    break
            if not why and t < R.start + 2 * 3600:
                why = "settling time at the start"
            rows.append({"run": run, "channel": c, "t_epoch": t,
                         "time_utc": pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                         "hours": (t - R.start) / 3600,
                         "criteria": "+".join(n for n in ("dc_mv", "noise_log10", "line50_log10", "sd_x_median") if n in ev),
                         "dc_step_mv": ev.get("dc_mv", np.nan), "noise_step_log10": ev.get("noise_log10", np.nan),
                         "line50_step_log10": ev.get("line50_log10", np.nan), "sd_x_median": ev.get("sd_x_median", np.nan),
                         "explained_by": why or "UNEXPLAINED"})
    return rows


SHIFT_GAP_S, SHIFT_SPAN_S, SHIFT_CLEAR_S = 20 * 60, 3 * 3600, 4 * 3600


def shift_at(R, y, valid, e, e_end):
    """Median of the 3 h after minus the 3 h before an event (skipping 20 min either side)."""
    t_end = R.t + R.bin
    b = valid & (t_end <= e - SHIFT_GAP_S) & (R.t >= e - SHIFT_GAP_S - SHIFT_SPAN_S)
    a_ = valid & (R.t >= e_end + SHIFT_GAP_S) & (t_end <= e_end + SHIFT_GAP_S + SHIFT_SPAN_S)
    need = SHIFT_SPAN_S / R.bin / 3
    if b.sum() < need or a_.sum() < need:
        return np.nan
    return float(np.nanmedian(y[a_]) - np.nanmedian(y[b]))


def event_shift_rows(R, run, events, event_ends, event_notes, event_kinds):
    """How much each logged event (and the neighbour time) moved test minus control, compared with the same
    statistic at ordinary times at least 4 h from any event."""
    valid = R.qc_ok & ~R.settle
    for e, ee in zip(events, event_ends):          # logged stretches (e.g. lost contact) never count as before/after
        if ee > e + R.bin:
            valid &= ~((R.t + R.bin > e) & (R.t < ee))
    evs = [(R.nb, R.nb, "neighbour added (the real event)", "neighbour")]
    evs += [(e, ee, nt, kd) for e, ee, nt, kd in zip(events, event_ends, event_notes, event_kinds)
            if R.start <= e <= R.end and abs(e - R.nb) > 30 * 60]
    all_ev = [(e, ee) for e, ee, _, _ in evs]
    ords = [t for t in np.arange(R.start + 2 * 3600 + SHIFT_GAP_S + SHIFT_SPAN_S,
                                 R.end - SHIFT_GAP_S - SHIFT_SPAN_S + 1, NULL_STEP_S)
            if all(t < e - SHIFT_CLEAR_S or t > ee + SHIFT_CLEAR_S for e, ee in all_ev)]
    series = {f"{n} Hz": {c: R.L[c][n] for c in CONDS if R.present[c]} for n in LEVEL_NAMES[:2]}
    series["noise index"] = {c: R.noise[c] for c in CONDS if R.present[c]}
    rows = []
    for lab, arr in series.items():
        if not (R.present["test"] and R.present["control"]):
            continue
        y = arr["test"] - arr["control"]
        ordv = np.array([shift_at(R, y, valid, t, t) for t in ords])
        ordv = ordv[np.isfinite(ordv)]
        for e, ee, nt, kd in evs:
            s = shift_at(R, y, valid, e, ee)
            rec = {"run": run, "series": lab,
                   "event_utc": pd.to_datetime(e, unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                   "kind": kd, "note": nt[:80], "shift_test_minus_control": s, "ratio": 10 ** s if np.isfinite(s) else np.nan}
            for c in CONDS:
                rec[f"shift_{c}"] = shift_at(R, arr[c], valid, e, ee) if c in arr else np.nan
            ef = null_effect(ordv, s)
            rec.update({"ordinary_mean": ef["null_mean"], "ordinary_sd": ef["null_sd"], "z": ef["z"],
                        "p_vs_ordinary": ef["p"], "n_ordinary": ef["n_fake"]})
            rows.append(rec)
    return rows


def tc_series(R, band, valid):
    return np.where(valid, R.L["test"][band] - R.L["control"][band], np.nan)


def changepoint_rows(R, run, events, event_notes, band=None):
    """Change points in 30-min medians of test minus control (2-5 Hz), found without being told the event time.
    PELT with the reviewers' penalty 2 log(n) sigma^2 x 4 (sigma = robust SD of 30-min differences / sqrt 2), and
    binary segmentation with the 4 biggest breaks."""
    try:
        import ruptures as rpt
    except ImportError:
        return [{"run": run, "method": "ruptures not installed"}]
    band = band or PRIM
    valid = R.qc_ok & ~R.near_event & ~R.settle
    y = tc_series(R, band, valid)
    s = pd.Series(y, index=R.t).groupby((R.t // 1800) * 1800).median().dropna()
    if len(s) < 24:
        return []
    v = s.to_numpy().reshape(-1, 1)
    sig = np.median(np.abs(np.diff(s.to_numpy()))) / 0.6745 / np.sqrt(2)
    found = {"PELT": rpt.Pelt(model="l2", min_size=6).fit(v).predict(pen=2 * np.log(len(s)) * sig ** 2 * 4)[:-1],
             "BinSeg top 4": rpt.Binseg(model="l2", min_size=6).fit(v).predict(n_bkps=4)[:-1]}
    marks = [(R.nb, "neighbour added")] + list(zip(events, event_notes))
    rows = []
    for meth, bk in found.items():
        edges = [0] + list(bk) + [len(s)]
        for j, b in enumerate(bk):
            t = s.index[b]
            near = min(marks, key=lambda m: abs(m[0] - t))
            rows.append({"run": run, "band_hz": band, "method": meth,
                         "time_utc": pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                         "hours": (t - R.start) / 3600,
                         "step_log10": float(np.median(v[b:edges[j + 2]]) - np.median(v[edges[j]:b])),
                         "nearest_logged": near[1][:70],
                         "hours_from_nearest": (t - near[0]) / 3600})
    return rows


def divergence_rows(R, run, band):
    """Hourly test minus control after the neighbour, its cumulative shift from the before level, and whether
    the 3-h rolling value leaves the range the before phase showed (2.5-97.5 %)."""
    valid = R.qc_ok & ~R.near_event & ~R.settle
    y = tc_series(R, band, valid)
    h = pd.Series(y, index=R.t).groupby((R.t // 3600) * 3600).median()
    h = h.reindex(np.arange(h.index.min(), h.index.max() + 1, 3600.0))
    hrs = (h.index.to_numpy() - R.nb) / 3600
    bef = (hrs <= -2) & (h.index.to_numpy() >= R.start + 2 * 3600)      # hours ending >= 1 h before the event
    aft = hrs >= 1                                                         # hours starting >= 1 h after it
    # 3-h trailing mean, computed separately inside each phase so no value mixes before and after
    roll = h.where(bef).rolling(3, min_periods=2).mean().where(bef).combine_first(
        h.where(aft).rolling(3, min_periods=2).mean())
    if np.isfinite(roll[bef]).sum() < 6:
        return [], np.nan
    lo, hi = np.nanpercentile(roll[bef], [2.5, 97.5])
    base = float(np.nanmedian(h[bef]))
    out_ = (roll < lo) | (roll > hi)
    rows, cum, t_div = [], 0.0, np.nan
    idx = np.where(aft)[0]
    for k_, i in enumerate(idx):
        if np.isfinite(h.iloc[i]):
            cum += float(h.iloc[i] - base)
        if np.isnan(t_div) and all(i + d < len(h) and bool(out_.iloc[i + d]) and np.isfinite(roll.iloc[i + d])
                                   for d in range(3)):
            t_div = hrs[i]
        rows.append({"run": run, "band_hz": band, "hours_since_neighbour": hrs[i],
                     "time_utc": pd.to_datetime(h.index[i], unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                     "tc_hourly": h.iloc[i], "tc_rolling_3h": roll.iloc[i], "before_lo": lo, "before_hi": hi,
                     "outside_before_range": bool(out_.iloc[i]) and np.isfinite(roll.iloc[i]),
                     "cum_shift_log10_hours": cum})
    return rows, t_div


def across_runs_text(vals, label):
    """Equal weight per run; t-interval only from 3 runs; exact sign-flip test with its floor."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return f"  {label}: no runs"
    s = run_level(v)
    txt = f"  {label}: n = {n}   mean {s['mean']:+.3f}   per run " + ", ".join(f"{x:+.3f}" for x in v)
    if n >= 3:
        txt += f"   95% t-CI [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]"
    if n >= 2:
        p, pmin = sign_flip(v)
        txt += f"   sign-flip p {p:.2f} (smallest possible {pmin:.2f})"
        txt += "   runs agree in sign" if (np.all(v > 0) or np.all(v < 0)) else "   runs DISAGREE in sign"
        txt += f", spread {v.max() - v.min():.3f}"
    return txt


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
    ap.add_argument("--data", required=True, nargs="+", help="one or more data folders (several = runs together)")
    ap.add_argument("--design", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--events", default=None, nargs="+",
                    help="one or more event CSVs: time, optional end, note, kind (handling/restart/contact/touch/note)")
    ap.add_argument("--version-label", default="", help="written into effects.csv etc. (e.g. run1_full)")
    ap.add_argument("--full-run", dest="segment_rule", action="store_false", default=True,
                    help="do NOT apply the segment rule (by default the after phase ends at the first logged "
                         "restart or contact event)")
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
                         "and are not printed. Use this before the team has agreed what to look at.")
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
    print and write ONLY data-quality information. The outcome stays sealed until the team opens it."""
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
    P("BLIND DATA-QUALITY REPORT (outcome sealed in sealed/ and results_sealed.json; open only when the team agrees)")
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
    events, event_ends, event_notes, event_kinds = [], [], [], []
    if a.events:
        ev = pd.concat([pd.read_csv(f) for f in a.events], ignore_index=True)
        ev["t_"] = to_epoch(ev["time"])
        ev = ev.sort_values("t_").reset_index(drop=True)
        events = list(ev["t_"])
        ends = list(to_epoch(ev["end"])) if "end" in ev.columns else [np.nan] * len(events)
        event_ends = [e if pd.isna(x) else x for e, x in zip(events, ends)]   # point events: end = time
        event_notes = list(ev["note"].fillna("")) if "note" in ev.columns else [""] * len(events)
        event_kinds = (list(ev["kind"].fillna("").astype(str).str.strip().str.lower()) if "kind" in ev.columns
                       else [""] * len(events))
        if a.segment_rule and "kind" not in ev.columns:
            print("NOTE: the events file has no 'kind' column, so the segment rule cannot find restarts or "
                  "contact problems; the full run is used.", file=sys.stderr)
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
    W["log_tilt"] = W["log_" + band_name(TILT_BANDS[0])] - W["log_" + band_name(TILT_BANDS[1])]
    W["log_noise"] = np.log10(W["p_noise"].where(W["p_noise"] > 0))      # noise index (see NOISE_* above)
    W["log_line50"] = np.log10(W["p_line50"].where(W["p_line50"] > 0))
    for n in LEVEL_NAMES:
        W["log_clean_" + n] = np.log10(W["pc_" + n].where(W["pc_" + n] > 0))

    # 3. per run: arrays, phases, measures, null, jumps, robustness
    runs, phase_parts, drop_rows, jrows, nulls, robust_rows, S_rows = {}, [], [], [], {}, [], []
    eff_rows, contact_rows, shift_rows, cp_rows, div_rows = [], [], [], [], []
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
        seg_note = "full run"
        if a.segment_rule:
            stops = [e for e, kd in zip(events, event_kinds)
                     if kd in SEGMENT_KINDS and rrow["nb"] + a.exclude_event_hours * 3600 < e < rrow["end"]]
            if stops:
                rrow["end"] = float(np.floor(min(stops) / a.bin_seconds) * a.bin_seconds)
                seg_note = ("segment rule: after phase ends at the first logged restart/contact event, "
                            f"{pd.to_datetime(min(stops), unit='s', utc=True):%d %b %H:%M} UTC")
            else:
                seg_note = "segment rule: no logged restart/contact event between the neighbour and the run's end"
        after_h = (rrow["end"] - rrow["nb"]) / 3600 - a.exclude_event_hours
        seg_flag = after_h < SEGMENT_MIN_AFTER_H
        R = Run(W[W.run == run], rrow, a, events, event_ends)
        R.seg_note, R.seg_flag, R.after_h = seg_note, seg_flag, after_h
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
        rec["segment"] = R.seg_note
        rec["after_hours"] = round(R.after_h, 1)
        rec["short_after_flag"] = bool(R.seg_flag)
        # effect sizes for every measure, side by side
        for m in REPORTED:
            ef = null_effect(nulls[run][m] if run in nulls and len(nulls[run]) else [], did[m]) \
                if not a.no_null else null_effect([], did[m])
            eff_rows.append({"run": run, "version": a.version_label, "measure": m, "label": LABEL[m],
                             "role": ("family" if m in FAMILY else "noise check" if m in (f"level_{LEVEL_NAMES[2]}", "noise")
                                      else "exploratory"),
                             "delta": did[m], "ratio": 10 ** did[m] if m in RATIO_MEASURES and np.isfinite(did[m]) else np.nan,
                             "lo": ef["lo"], "hi": ef["hi"], "z": ef["z"], "p": ef["p"],
                             "p_holm": rec.get(f"null_p_holm_{m}", np.nan) if m in FAMILY else np.nan,
                             "null_mean": ef["null_mean"], "null_sd": ef["null_sd"], "n_fake": ef["n_fake"],
                             "percentile": ef["pct"], "p_at_min": ef["p_at_min"],
                             "control_change": ch.get("control", {}).get(m, np.nan),
                             "test_change": ch.get("test", {}).get(m, np.nan),
                             "dummy_change": ch.get("dummy", {}).get(m, np.nan)})
        # contact/electrode events found in the signal itself (no event log needed)
        crow = detect_contact_events(R, run, events, event_ends, event_notes, event_kinds)
        contact_rows += crow
        unexpl = [c_["t_epoch"] for c_ in crow if c_["explained_by"] == "UNEXPLAINED" and c_["channel"] != "dummy"]
        cmask = np.zeros(len(R.t), bool)
        for tc_ in unexpl:
            cmask |= (R.t + R.bin > tc_ - CONTACT_HALF_MIN * 60) & (R.t < tc_ + CONTACT_HALF_MIN * 60)
        shift_rows += event_shift_rows(R, run, events, event_ends, event_notes, event_kinds)
        cp_rows += changepoint_rows(R, run, events, event_notes)
        for n in LEVEL_NAMES[:2]:
            dr, tdiv = divergence_rows(R, run, n)
            div_rows += dr
            rec[f"divergence_h_{n}"] = tdiv
        # robustness checks, each with its own fake-event null built the same way
        single = J[(J.run == run) & (J.kind == "jump") & (J.channel != "dummy") & (J.explained_by == "UNEXPLAINED")
                   & (J.seen_elsewhere == "this channel only")] if len(J) else pd.DataFrame()
        pad = JUMP_PAD_H * 3600
        before_jumps = single[(single.t_epoch < R.nb) & (single.t_epoch > R.start + a.skip_start_hours * 3600)] \
            if len(single) else single
        extra = np.zeros(len(R.t), bool)
        for tj in (single.t_epoch if len(single) else []):
            extra |= (R.t + R.bin > tj - pad) & (R.t < tj + pad)
        night = night_mask(R.t, R.bin)
        ex_h = a.exclude_event_hours
        for n in LEVEL_NAMES[:2]:
            lev = {c: R.L[c][n] for c in ("test", "control")}
            checks = [("main: trimmed mean (as above)", lev, {}, a.stat, {}, ""),
                      ("plain mean (old default)", lev, {}, "mean", {}, ""),
                      ("median instead of trimmed mean", lev, {}, "median", {}, ""),
                      ("first half of the after phase", lev, {"half": 1}, a.stat, {}, ""),
                      ("second half of the after phase", lev, {"half": 2}, a.stat, {}, ""),
                      (f"after phase starts {LATE_AFTER_H:g} h after the event", lev,
                       {"after_delay_h": LATE_AFTER_H}, a.stat, {}, "")]
            if len(before_jumps):
                tj = before_jumps.t_epoch.max()
                lab = pd.to_datetime(tj, unit="s", utc=True).strftime("%d %b %H:%M UTC")
                checks.append((f"before ends {JUMP_PAD_H:g} h before the last single-channel jump ({lab})", lev,
                               {"before_end": tj - pad}, a.stat, {"null_kw": {}},
                               "null as main (a fixed cut time cannot move with the fake events)"))
            checks += [(f"+/-{JUMP_PAD_H:g} h around {len(single)} single-channel jump(s) left out", lev,
                        {"extra": extra}, a.stat, {}, ""),
                       ("equal 12 h windows either side", lev, {"W": 12}, a.stat, {"edge_h": 12 + ex_h}, ""),
                       ("night only (22-06 Europe/Zurich)", lev, {"extra": ~night}, a.stat, {}, ""),
                       ("band divided by the noise index", {c: R.L[c][n] - R.noise[c] for c in ("test", "control")},
                        {}, a.stat, {}, ""),
                       ("interference lines removed", {c: R.Lc[c][n] for c in ("test", "control")}, {}, a.stat, {}, ""),
                       ("fake events at the same clock time (+/- 1 h)", lev, {}, a.stat, {"tod": True}, ""),
                       (f"+/-{CONTACT_HALF_MIN} min around {len(unexpl)} unexplained contact event(s) left out", lev,
                        {"extra": cmask}, a.stat, {}, "")]
            for lab, arr, kw, how, nkw, note in checks:
                r_ = check_with_null(R, arr, how, kw, with_null=not a.no_null, **nkw)
                if lab.startswith("equal 12 h") and r_.get("n_fake", 99) < 60:
                    note = f"only {r_.get('n_fake')} fake times fit (fewer than 60): a rough guide"
                if lab.startswith("fake events at the same clock time"):
                    note = f"{r_.get('n_fake')} fake times"
                robust_rows.append({"run": run, "version": a.version_label, "band_hz": n, "check": lab,
                                    "delta": r_["delta"], "ratio": 10 ** r_["delta"],
                                    "n_before": r_["n_before"], "n_after": r_["n_after"],
                                    **{k_: r_.get(k_, np.nan) for k_ in ("lo", "hi", "z", "p", "null_mean", "null_sd",
                                                                          "n_fake")},
                                    "note": note})
        S_rows.append(rec)
    S = pd.DataFrame(S_rows)
    S.to_csv(out / "runs_summary.csv", index=False)
    RB = pd.DataFrame(robust_rows)
    if len(RB):
        RB["p_bh"] = np.nan
        for _, gi in RB.groupby(["run", "band_hz"]).groups.items():
            RB.loc[gi, "p_bh"] = bh(RB.loc[gi, "p"])
    RB.to_csv(out / "robustness.csv", index=False)
    EF = pd.DataFrame(eff_rows)
    EF.to_csv(out / "effects.csv", index=False)
    CE = pd.DataFrame(contact_rows)
    if len(CE):
        CE = CE.drop(columns="t_epoch")
    CE.to_csv(out / "contact_events.csv", index=False)
    ES = pd.DataFrame(shift_rows)
    ES.to_csv(out / "event_shifts.csv", index=False)
    CP = pd.DataFrame(cp_rows)
    CP.to_csv(out / "changepoints.csv", index=False)
    DV = pd.DataFrame(div_rows)
    DV.to_csv(out / "divergence.csv", index=False)
    glitches = clim.attrs.get("glitches", pd.DataFrame()) if clim is not None else pd.DataFrame()
    D = pd.DataFrame(drop_rows)
    D["share_clean"] = ((D.expected_windows - D.never_recorded - D.dropped_gaps - D.dropped_saturated)
                        / D.expected_windows.replace(0, np.nan)).round(2)
    D["share_used"] = ((D.used_before + D.used_after) / D.expected_windows.replace(0, np.nan)).round(2)
    D.to_csv(out / "dropped.csv", index=False)
    PH = pd.concat(phase_parts, ignore_index=True)
    W = W.merge(PH, on=["run", "t_epoch"], how="left")
    W["phase"] = W["phase"].fillna("excluded")
    W.drop(columns=[c for c in W.columns if c.startswith(("p_", "pc_"))]).to_csv(out / "windows.csv", index=False)

    # exploratory sweep: level change (same statistic, no dummy subtraction) in every band
    sweep_names = [band_name(b) for b in SWEEP_BANDS if not is_slow(b) or b in a.slow_bands_used]
    sw_rows = []
    for run, R in runs.items():
        sb, sa = R.phases(R.nb)
        for n in sweep_names:
            dc = summarise(R.L["control"][n][sa], a.stat) - summarise(R.L["control"][n][sb], a.stat)
            dt = summarise(R.L["test"][n][sa], a.stat) - summarise(R.L["test"][n][sb], a.stat)
            rr_ = {"run": run, "band_hz": n, "control": dc, "test": dt, "did": dt - dc}
            if not a.no_null:
                ck = check_with_null(R, {c: R.L[c][n] for c in ("test", "control")}, a.stat)
                rr_.update({"p_fake": ck["p"], "null_mean": ck["null_mean"], "lo": ck["lo"], "hi": ck["hi"],
                            "z": ck["z"]})
            sw_rows.append(rr_)
    SWr = pd.DataFrame(sw_rows)
    if "p_fake" in SWr:
        SWr["p_bh"] = np.nan
        for _, gi in SWr.groupby("run").groups.items():
            SWr.loc[gi, "p_bh"] = bh(SWr.loc[gi, "p_fake"])
    SWr.assign(version=a.version_label).to_csv(out / "sweep_per_run.csv", index=False)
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
    P("COINs Team 2 apple experiment: exploratory analysis report" + (f" [{a.version_label}]" if a.version_label else ""))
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
    P("ALL MEASURES SIDE BY SIDE (exploratory: no single measure is 'the' outcome; also in effects.csv)")
    P("  Bands in order: 0.5-2 Hz (clearly above the boxes' noise floor), 2-5 Hz (pilot band, close to the floor),")
    P("  5-20 Hz (noise check: at the boxes' noise floor, so it follows the electronics, not the fruit).")
    P("  interval = the real delta +/- the spread seen at fake event times (null-based 95 %); z = (delta - null mean)")
    P("  / null SD; p = two-sided rank p among the fake times; Holm over the family (0.5-2, 2-5, trend, tilt, pattern).")
    for _, r in S.iterrows():
        P(f"  run {r['run']}  ({r['segment']}; after phase {r['after_hours']:.1f} h"
          + (f"; WARNING: under {SEGMENT_MIN_AFTER_H:g} h left after the neighbour" if r['short_after_flag'] else "") + ")")
        for _, e_ in EF[EF.run == r["run"]].iterrows():
            ratio = f" (x{e_['ratio']:.2f})" if np.isfinite(e_["ratio"]) else ""
            line = (f"    {e_['label']:<62s} test {e_['test_change']:+.3f}  control {e_['control_change']:+.3f}  "
                    f"dummy {e_['dummy_change']:+.3f}  delta {e_['delta']:+.3f}{ratio}")
            if not a.no_null and np.isfinite(e_["p"]):
                line += (f"  interval [{e_['lo']:+.3f}, {e_['hi']:+.3f}]  z {e_['z']:+.1f}  p {e_['p']:.3f}"
                         + (" (smallest possible)" if e_["p_at_min"] else "")
                         + (f"  Holm {e_['p_holm']:.3f}" if np.isfinite(e_["p_holm"]) else "")
                         + f"  null mean {e_['null_mean']:+.3f}, above {e_['percentile']:.0f} % of {int(e_['n_fake'])}")
            P(line)
    if not a.no_null:
        P("  Fake events are placed every 30 min inside the real before phase and inside the real after phase (each")
        P("  split on its own, >= 6 h from its ends), so no fake period contains the real event. Fake periods are")
        P("  shorter than the real ones and overlap heavily: p is a rough guide, and the smallest p possible is")
        P("  2 / (fake times + 1). The fake values need not be centred on 0, so read p with the null mean.")
        P("  A single run is never confirmatory.")
    P("  trend = slope of log10 power per hour (after minus before); pattern = distance between the before and after")
    P("  profiles of relative band power across 0.5-20 Hz (always >= 0 per apple); tilt = log 2-5 Hz minus log")
    P("  10-20 Hz (a pure change in gain or contact cancels out); jumpiness = median step between neighbouring windows")
    P("  (depends on the window length: exploratory); noise = the boxes' own noise floor (quality check: if it moves")
    P("  as much as the bands, the change is in the electrodes or electronics, not the apple).")
    P("")
    P("ACROSS RUNS (equal weight per run; the run is the unit)")
    for m in REPORTED:
        P(across_runs_text(S[m], LABEL[m]))
    if len(S) == 2:
        P("  With 2 runs the exact sign-flip test cannot give p below 0.5, whatever the data: these lines describe,")
        P("  they do not test. At least 6 runs are needed for p < 0.05 (realistically 8-12, given the run-to-run spread).")
    elif len(S) < 2:
        P("  One run: no test across runs is possible.")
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
        warn.append(f"the dummy itself changed by more than {a.dummy_qc:g} log10 ({PRIM} Hz) in run(s) "
                    f"{list(qc_bad.run)}: something affected the whole setup or room.")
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
    P("ROBUSTNESS CHECKS (level 0.5-2 and 2-5 Hz; each with its own fake-event null built the same way;")
    P("  descriptive, p adjusted with Benjamini-Hochberg per run and band; also in robustness.csv)")
    for (run, band), gg in RB.groupby(["run", "band_hz"], sort=False):
        P(f"  run {run}, {band} Hz:")
        for _, r in gg.iterrows():
            line = f"    {r['check']:<66s} {r['delta']:+.3f} (x{r['ratio']:.2f})   windows {r['n_before']}/{r['n_after']}"
            if np.isfinite(r.get("p", np.nan)):
                line += (f"   [{r['lo']:+.3f}, {r['hi']:+.3f}]  p {r['p']:.3f}  BH {r['p_bh']:.3f}  "
                         f"null mean {r['null_mean']:+.3f}")
            if r["note"]:
                line += f"   ({r['note']})"
            P(line)
    P("  If these disagree in sign or size with the main line, the result depends on a choice and is not robust.")
    P("")
    P(f"CONTACT / ELECTRODE EVENTS FOUND IN THE SIGNAL (contact_events.csv): DC step > {CONTACT_DC_MV:g} mV, noise-index")
    P(f"  step > x1.5, 50 Hz pickup step > x3 (raw runs only), or a window's SD > {CONTACT_SD_X:g}x the channel median;")
    P(f"  30-min medians either side. 'Explained' = within {CONTACT_HALF_MIN} min of a logged event or the neighbour time.")
    if len(CE):
        P(CE.drop(columns=["hours"]).round(3).to_string(index=False))
        nu = (CE.explained_by == "UNEXPLAINED").sum()
        P(f"  {nu} unexplained. They are NOT removed from the main analysis; leaving them out is one robustness row.")
    else:
        P("  none found")
    P("")
    P("HOW MUCH EACH LOGGED EVENT MOVED TEST MINUS CONTROL (event_shifts.csv): median of the 3 h after minus the 3 h")
    P("  before (20 min skipped either side), against the same statistic at ordinary times >= 4 h from any event.")
    if len(ES):
        P(ES[["run", "series", "event_utc", "kind", "shift_test_minus_control", "shift_test", "shift_control",
              "z", "p_vs_ordinary", "n_ordinary", "note"]].round(3).to_string(index=False))
    P("")
    P(f"CHANGE POINTS IN TEST MINUS CONTROL ({PRIM} Hz, 30-min medians; found without the event time; changepoints.csv)")
    if len(CP):
        P(CP.round(2).to_string(index=False))
    P("")
    P("TIME TO DIVERGENCE (divergence.csv): first hour after the neighbour where the 3-h rolling test minus control")
    P("  leaves the range the before phase showed (2.5-97.5 %) for at least 3 hours.")
    for _, r in S.iterrows():
        P(f"  run {r['run']}: " + ", ".join(
            f"{n} Hz " + (f"{r[f'divergence_h_{n}']:.0f} h after" if np.isfinite(r[f"divergence_h_{n}"]) else "never")
            for n in LEVEL_NAMES[:2]))
    P("  The before range comes from one stretch of about two days, so 'leaving' it is common by chance too.")
    P("")
    n_cmp = (int(EF["p"].notna().sum()) + int(RB["p"].notna().sum() if "p" in RB else 0)
             + int(SWr["p_fake"].notna().sum() if "p_fake" in SWr else 0) + int(ES["p_vs_ordinary"].notna().sum() if len(ES) else 0))
    P(f"NUMBER OF COMPARISONS: {n_cmp} p-values in this report ({len(FAMILY)} per run in the Holm family; the rest are")
    P("  descriptive). With this many, several small p-values are expected by chance alone.")
    P("")
    P("EXPLORATORY FREQUENCY SWEEP (level change per band, same statistic; sweep.csv, per run with fake-time p and")
    P("  Benjamini-Hochberg p in sweep_per_run.csv)")
    if len(S) >= 2:
        P(f"  p = sign-flip test across runs; p_holm corrects for looking at {len(SW)} bands at once.")
    else:
        P("  Per-run values only: a p-value across runs needs at least 2 runs.")
    piv = SWr.pivot(index="band_hz", columns="run", values="did").reindex(sweep_names).dropna(how="all")
    if len(S) >= 2:
        piv = piv.join(SW.set_index("band_hz")[["mean_diff", "p_signflip", "p_holm"]])
    P(piv.round(3).rename(columns=lambda c: f"run {c}" if not isinstance(c, str) else c).to_string())
    if "p_fake" in SWr:
        P("  per run, fake-time p (BH-adjusted):")
        for _, r in SWr.iterrows():
            P(f"    run {r['run']} {r['band_hz']:>10s} Hz: delta {r['did']:+.3f}  p {r['p_fake']:.3f}  BH {r['p_bh']:.3f}")
    P("  The boxes' low-pass has half power at about 14 Hz and is about -6 dB at 20 Hz; bands above 20 Hz carry little.")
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
        if len(glitches):
            P(f"  {len(glitches)} logger reading(s) dropped as glitches (more than {CLIMATE_GLITCH_C:g} C from both neighbours):")
            P("    " + glitches.to_string(index=False).replace("\n", "\n    "))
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
