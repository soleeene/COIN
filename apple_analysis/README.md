# Apple experiment: analysis code

Question: does a healthy apple's signal change when a rotten apple is added next to it,
compared with adding a healthy apple? Three channels run in parallel (dummy, control, test),
about 48 h before and 48 h after the neighbour is added.

This is **analysis plan v1** (see the Methods section of the report). It was chosen using Testrun 1 only.
Testrun 1 is a pilot; the plan must be locked (`PRIMARY_LOCKED_ON`) before Run 2 and later runs are analysed.

## Files
- `analyze_apples.py`: the analysis.
- `make_demo_data.py`: makes fake data in the server's format, to try the analysis first. It can also add a sudden
  jump on one channel, a warmer test bag, several sites, and writes example climate, event and weight files.
- `power_sim.py`: how many runs do we need? (Rough guide; it rests on an assumed spread between runs.)
- Templates (example values only; times always in UTC, climate `sensor` = the design file's `logger` or `room`):
  `design_example.csv`, `events_example.csv`, `climate_example.csv`, `weights_example.csv`.

## Set up
```
pip install numpy scipy pandas matplotlib
```

## Try it with fake data
```
python make_demo_data.py --out demo_data --runs 3 --hours 24 --fs 100
python analyze_apples.py --data demo_data --design demo_data/design.csv --events demo_data/events.csv --out demo_results
```
The fake test channel gets a real effect of 1.5x amplitude (about 2.25x power, +0.35 in log10).
The report should show a delta near +0.35 in every run. Use `--effect 1.0` for no effect (delta near 0), or
`--effect-band 10 20` to put the effect in one band only and see the sweep pick it out.
Use at least 24 hours per phase so the fake-event check has enough room (it needs 6 h at each end of each phase).

## Use it on the real data
1. Copy the run's folder (`<device>/<device>_<UTC>_<epoch>.wav` plus the CSV files) to your computer.
2. Fill in `design.csv`, one row per run and device:
   - `condition` is `dummy`, `control` or `test`; `sensor_type` is e.g. `diy` or `biolingo`
   - times are UTC. Cologne winter time is UTC+1, so 15:00 in Cologne is `14:00:00Z`.
     `end_utc` is optional (default: as long after as before).
   - optional `site` (e.g. `germany`, `switzerland`) and `logger` (the climate logger in that bag).
3. Optional files (see the `*_example.csv` templates):
   - `events.csv`: `time` (UTC) and `note` for every bag opening or touch; add `end` to drop a whole stretch
     (e.g. lost electrode contact). Everything near an event is left out on all channels.
   - `climate.csv`: `time` (UTC), `sensor`, `temp_c`, `humidity`.
   - `weights.csv`: `run`, `role`, `weight_start_g`, `weight_end_g`.
4. Run (about one minute for a four-day run):
```
python analyze_apples.py --data "Testrun 1 (cologne)" --design "Testrun 1 (cologne)/design.csv" --events "Testrun 1 (cologne)/events.csv" --climate "Testrun 1 (cologne)/climate.csv" --weights "Testrun 1 (cologne)/weights.csv" --out results
```

## What changed in plan v1 (compared with the first version)
| | Before | Now |
|---|---|---|
| Window | 5 minutes | **60 seconds** (`--bin-seconds`, old: 300) |
| One number per phase | mean | **10-90 % trimmed mean** (`--stat`, old: `mean`) |
| Primary band | 5-20 Hz | **2-5 Hz** (team must confirm; 5-20 Hz is now a secondary measure) |
| Dummy | subtracted from each apple | **not subtracted**; its own change is a quality check (`--dummy-qc`, default 0.1) |
| A window failing a check on one channel | dropped on that channel only | **dropped on all channels** |
| Within one run | nothing | **fake event times** give a rough null and p |
| Across runs | t-test | **sign-flip permutation test** + mean and 95 % CI (t-test still shown) |
| Other measures | 2-5 Hz band, sweep | **3 secondary measures** (trend, pattern, 5-20 Hz level), Holm-adjusted; jumpiness and sweep exploratory |
| Robustness | a few lines | **pre-specified checks** for every run (`robustness.csv`) |

## What you get
- `report.txt`: everything below in plain text, with automatic warnings
- `runs_summary.csv`: one row per run: every measure, per channel and test minus control, plus the fake-time p-values
- `null_run_<id>.csv` and `null_run_<id>.png`: the measures at every fake event time
- `robustness.csv`: the primary measure under each pre-specified check
- `dropped.csv`: per run and channel, windows expected, never recorded, dropped (gaps, saturation, another channel
  failed), left out on purpose, and used
- `jumps.csv`: sudden level changes in the primary band, whether another channel saw them, whether an event explains them
- `sweep.csv`, `sweep.png`: exploratory level change in every band
- `windows.csv`: every window (flags and phase)
- `run_<id>.png`: each channel's own signal over the run; `spectrogram_run_<id>.png`; `summary.png`

## How to read it
- **Primary measure:** delta = (test after - test before) - (control after - control before), on log10 band power
  in 2-5 Hz, using trimmed means. +0.30 means the test apple's power grew about 2x more than the control's.
- **Why the dummy is not subtracted:** in test minus control it cancels exactly, (T - D) - (C - D) = T - C. For
  single-channel measures it only adds the dummy's own noise (in Testrun 1 the dummy had the most window-to-window
  noise). The dummy's own change should be near 0; if it moves more than `--dummy-qc`, the report warns.
- **Fake event times (within one run):** the same delta is computed at fake event times every 30 minutes,
  placed inside the real before phase and inside the real after phase (each on its own, at least 6 h from its ends),
  so no fake period contains the real event. The "fake-time p" is a two-sided rank p: where the real delta falls
  among the fake ones (smaller tail doubled, +1 correction). It does not assume the fake values are centred on 0,
  because an apple can drift relative to the other on its own; the report also shows the null mean and the share of
  fake values below the real one. The fake periods are shorter than the real ones and overlap heavily, so this is a **rough guide,
  not a test**. Also look at the null mean: if it is far from 0, the apples drift relative to each other on their own.
- **Across runs:** each run gives one delta. The sign-flip test asks how often a mean this large appears if each
  run's sign were random. With n runs its smallest possible p is 2 / 2^n, so **at least 6 runs** are needed to reach
  p < 0.05. Results per site are shown when there is a `site` column, and all runs are always pooled as well (rule fixed in
  advance, so the pooling decision does not depend on the results).
- **Secondary measures** (Holm-adjusted over the three): trend change (slope per hour), pattern change (how much the
  mix of slow and fast wiggles across 0.5-20 Hz moved, overall level removed), and level change in 5-20 Hz.
  Exploratory: jumpiness (depends on window length) and the band sweep.
- **Robustness checks**, always reported: plain mean, median, first and second half of the after phase, after phase
  starting 6 h after the event, before phase ending 1.5 h before the last unexplained single-channel jump, and
  1.5 h around every such jump left out. If these disagree with the main line, the result is not robust.
- **Sudden jumps:** the detector looks for lasting steps of at least 1.4x within an hour in the primary band. It runs on
  every window that passed the quality checks, including windows left out on purpose. A jump on one apple channel with
  nothing in the event log can fake or hide an effect.
- **Slow bands (below 0.5 Hz):** a 60 s window cannot resolve rhythms slower than about one per 15 s, so
  0.01-0.03 Hz is skipped and 0.03-0.1 Hz is rough (the report says which). Use `--bin-seconds 300` to look at them.
- **Bands above 20 Hz:** the DIY boards low-pass at about 21 Hz, so these carry little.
- **Mains hum:** 50 Hz and harmonics (plus or minus 1.5 Hz) are cut out of every band.
- **Climate:** if the test and control bags changed differently (more than 1 degree or 10 % humidity) the report warns.
  Bags without a logger show "no logger".

## Locking
Before analysing Run 2: agree on `PRIMARY_BAND` (and the other settings), then write the date into
`PRIMARY_LOCKED_ON` at the top of `analyze_apples.py`. The report warns until this is done.

## Runs recorded at different sample rates (Testrun 2 onward)

Testrun 1 boxes filtered on the box (low-pass `y = 0.25x + 0.75y_prev`, 8-sample moving-average mains notch,
mean of 4 samples) and stored 100 Hz. From Testrun 2 the boxes store the **raw 400 Hz** reading. By default
(`--match-box-filter`) raw 400 Hz files get exactly that chain in software (causal, like the box), so every run is
analysed at 100 Hz with the same filter and band powers mean the same thing across runs. Checked against the
firmware equations: gain 0.95 at 5 Hz, 0.81 at 10 Hz, 0.48 at 20 Hz, 0.35 at 25 Hz, 0 at 50 Hz, in both.
`--no-match-box-filter` analyses raw files as they are. `sample_rates.csv` lists how many files came at each rate.

**Channel end times.** If one channel's `end_utc` (or `start_utc`) in `design.csv` differs, e.g. because it lost
contact near the end, the whole run is cut to the time when all channels are recorded (latest start to earliest
end), so the channels always cover the same windows.

## Blind mode (`--blind`)

For confirmatory runs analysed before the plan is locked: the full analysis runs into `<out>/sealed/` with its
console output captured, and the outcome numbers go to `<out>/results_sealed.json`. Only a data-quality report is
printed and written to `<out>/qc_report.txt`: files per sample rate, windows used and dropped per channel and why,
saturation, and the dummy's own quality check. Do not open `sealed/` or `results_sealed.json` until the plan is locked.
