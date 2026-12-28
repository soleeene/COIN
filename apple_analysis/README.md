# Apple experiment: analysis code

Question: does a healthy apple's signal change when a rotten apple is added next to it,
compared with adding a healthy apple? Three channels run in parallel (dummy, control, test),
about 48 h before and 48 h after the neighbour is added.

The analysis is **exploratory**: every measure is reported side by side, with an effect size and an interval,
and none is singled out as "the" outcome. Two test runs cannot confirm anything (see "Across runs" below).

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
     (e.g. lost electrode contact). Everything near an event is left out on all channels. Optional `kind`:
     `handling`, `restart`, `contact`, `touch` or `note`. **Segment rule** (default): the after phase ends at the
     first logged `restart` or `contact` event after the neighbour; a run with under 12 h left is flagged.
     `--full-run` turns the rule off.
   - `climate.csv`: `time` (UTC), `sensor`, `temp_c`, `humidity`.
   - `weights.csv`: `run`, `role`, `weight_start_g`, `weight_end_g`.
4. Run (about one minute for a four-day 100 Hz run, a few minutes for a raw 400 Hz run). `--data` and `--events`
   take several paths, so two runs can be analysed together; `--version-label` is written into the output tables.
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
| Other measures | 2-5 Hz band, sweep | **all side by side**: level 0.5-2, 2-5, 5-20 Hz (noise check), trend, tilt, pattern, jumpiness, noise index; Holm over 0.5-2, 2-5, trend, tilt, pattern |
| Effect sizes | delta only | delta, ratio, **null-based 95 % interval**, z, rank p (`effects.csv`) |
| Robustness | a few lines | **checks for every run, each with its own fake-event null**, BH-adjusted (`robustness.csv`) |
| Contact problems | event log only | also **found in the signal** (DC, noise index, 50 Hz, SD; `contact_events.csv`) |

## What you get
- `report.txt`: everything below in plain text, with automatic warnings
- `runs_summary.csv`: one row per run: every measure, per channel and test minus control, plus the fake-time p-values
- `null_run_<id>.csv` and `null_run_<id>.png`: the measures at every fake event time
- `effects.csv`: one row per run and measure: delta, ratio, null-based 95 % interval (lo, hi), z, p, null mean and SD,
  number of fake times, and whether p is the smallest possible
- `robustness.csv`: level 0.5-2 and 2-5 Hz under each check, each with its own fake-event null (p, BH-adjusted p)
- `contact_events.csv`: contact/electrode problems found in the signal, and whether the event log explains them
- `event_shifts.csv`: how far each logged event moved test minus control (3 h after minus 3 h before), against
  ordinary times
- `changepoints.csv`: change points in test minus control (2-5 Hz, 30-min medians), found without the event time
- `divergence.csv`: hour by hour after the neighbour; time to divergence is in the report
- `sweep_per_run.csv`: the sweep per run with fake-time p and BH-adjusted p
- `dropped.csv`: per run and channel, windows expected, never recorded, dropped (gaps, saturation, another channel
  failed), left out on purpose, and used
- `jumps.csv`: sudden level changes in the primary band, whether another channel saw them, whether an event explains them
- `sweep.csv`, `sweep.png`: exploratory level change in every band
- `windows.csv`: every window (flags and phase)
- `run_<id>.png`: each channel's own signal over the run; `spectrogram_run_<id>.png`; `summary.png`

## How to read it
- **Measures:** delta = (test after - test before) - (control after - control before), on log10 values, using
  trimmed means. +0.30 means the test apple's power grew about 2x more than the control's. Bands: **0.5-2 Hz** (the
  only band clearly above the boxes' noise floor), **2-5 Hz** (pilot band, close to the floor), **5-20 Hz** (noise
  check: at the floor, so it follows the electronics). **Tilt** = log 2-5 Hz minus log 10-20 Hz: a pure change in
  gain or contact cancels out. **Noise index** = the boxes' own floor (raw 400 Hz: 105-195 Hz before the filter;
  100 Hz runs: 35-45 Hz). If the noise index moves as much as a band, the change is in the electrodes or
  electronics, not the apple; `band / noise` is a robustness row.
- **Effect sizes:** the interval is the real delta with the spread seen at fake event times put around it
  (obs - 97.5 % and obs - 2.5 % quantiles of null - null mean). z = (delta - null mean) / null SD.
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
  run's sign were random. With n runs its smallest possible p is 2 / 2^n: with **2 runs it cannot go below 0.5**,
  and **at least 6 runs** are needed to reach p < 0.05 (realistically 8-12). Runs get equal weight; a t-interval is
  shown only from 3 runs. Results per site are shown when there is a `site` column, and all runs are always pooled as well (rule fixed in
  advance, so the pooling decision does not depend on the results).
- **Multiple testing:** Holm over the family level 0.5-2, level 2-5, trend, tilt, pattern (per run). 5-20 Hz and the
  noise index are checks, jumpiness and the sweep are exploratory. Robustness and sweep rows are descriptive with
  Benjamini-Hochberg p. The report gives the total number of p-values.
- **Robustness checks**, always reported, each with its own fake-event null: plain mean, median, first and second
  half of the after phase, after phase starting 6 h after the event, before phase ending 1.5 h before the last
  unexplained single-channel jump, 1.5 h around every such jump left out, equal 12 h windows either side (noted when
  fewer than 60 fake times fit), night only (22-06 Europe/Zurich), band / noise index, interference lines removed,
  fake events at the same clock time (+/- 1 h), and 30 min around unexplained contact events left out.
- **Contact events found in the signal:** a DC step over 3 mV, a noise-index step over x1.5, a 50 Hz pickup step over
  x3 (raw runs) or a window with SD over 10x the median; 30-min medians either side. Unexplained ones are not removed
  from the main analysis, only in one robustness row.
- **Sudden jumps:** the detector looks for lasting steps of at least 1.4x within an hour in the primary band. It runs on
  every window that passed the quality checks, including windows left out on purpose. A jump on one apple channel with
  nothing in the event log can fake or hide an effect.
- **Slow bands (below 0.5 Hz):** a 60 s window cannot resolve rhythms slower than about one per 15 s, so
  0.01-0.03 Hz is skipped and 0.03-0.1 Hz is rough (the report says which). Use `--bin-seconds 300` to look at them.
- **Bands above 20 Hz:** the DIY boards' low-pass has half power at about 14 Hz and is about -6 dB at 20 Hz, so
  these carry little.
- **Mains hum:** 50 Hz and harmonics (plus or minus 1.5 Hz) are cut out of every band.
- **Climate:** if the test and control bags changed differently (more than 1 degree or 10 % humidity) the report warns.
  Bags without a logger show "no logger". A temperature reading more than 5 C away from both neighbours is dropped
  as a logger glitch and listed in the report.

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

For runs analysed before the team has agreed what to look at: the full analysis runs into `<out>/sealed/` with its
console output captured, and the outcome numbers go to `<out>/results_sealed.json`. Only a data-quality report is
printed and written to `<out>/qc_report.txt`: files per sample rate, windows used and dropped per channel and why,
saturation, and the dummy's own quality check. Do not open `sealed/` or `results_sealed.json` before that.
