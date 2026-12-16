# Testrun 1 (Cologne)

Apple experiment, first run: does a healthy apple's signal change when a rotten apple is added
next to it, compared with adding a healthy apple? Recorded with the three DIY sensor boxes
(ESP32 DevKit V1 + AD8232), uploaded over WiFi to the local ingest server
(`biolingo/server/server.py`). All times are local time (CET = UTC+1) unless marked UTC.

## Setup

| Box | Channel | Apple at start |
|---|---|---|
| `biolingo-demo_HPK-04` | control | healthy apple, 202 g |
| `biolingo-demo_HPK-05` | test | healthy apple, 215 g |
| `biolingo-demo_HPK-06` | dummy | none (electrodes only) |

Climate loggers:
- **Temp 1**: room temperature and humidity.
- **Temp 2**: inside the zip bag of the test channel (HPK-05).

Climate data: `climate.csv`, hourly readings for both loggers (see Analysis).

## Timeline

| Date | Time | What happened |
|---|---|---|
| 2026-12-09 | 12:01 | Recording starts (server running continuously from here on) |
| 2026-12-11 | 12:22 | Neighbour apples added: first test channel (rotten apple, 128 g), then control channel (healthy apple, 194 g), then dummy channel (sham: same movements, nothing added) |
| 2026-12-11 | ~18:37 | HPK-05 (test) loses electrode contact (for about 2 h) |
| 2026-12-11 | 20:13 | HPK-05 (test) pads pressed on again and fixed with tape |
| 2026-12-11 | 20:32 | HPK-04 (control) pads also fixed with tape |
| 2026-12-13 | 12:13 | End of run |

## Apple weights

| Channel | Apple | Start | End (2026-12-13) |
|---|---|---|---|
| test (HPK-05) | healthy apple, from start | 215 g | 214 g |
| test (HPK-05) | rotten apple, added 2026-12-11 | 128 g | 127 g |
| control (HPK-04) | healthy apple, from start | 202 g | 202 g |
| control (HPK-04) | healthy apple, added 2026-12-11 | 194 g | 193 g |

The rotten apple weighed 166.31 g on 2026-11-02, so it lost about 23 % of its weight
before it was used in this run.

## Data

| | |
|---|---|
| Recording | 2026-12-09 12:01 to 2026-12-13 12:21 (last chunks run a few minutes past the end of the run) |
| Files | 1156 five-minute WAV chunks per box, 3468 in total, ~208 MB |
| Format | mono int16 WAV, 100 Hz, value = mV × 10, 50 Hz notch + ~21 Hz low-pass applied on the box |
| Mode | plant (all boxes, whole run) |

- `biolingo-demo_HPK-0X/`: one folder per box. File name: `<device>_<start UTC>_<start epoch>.wav`.
- `biolingo.sqlite`: copy of the server database at the end of the run.
- `design.csv`, `events.csv`, `weights.csv`: inputs for `apple_analysis/analyze_apples.py` (see below).

## Data quality

- **No gaps.** The server ran without a restart for the whole run, and every box delivered a chunk
  every 5 minutes.
- **Saturation** (`sat` > 5 % in the 10 s heartbeat): HPK-04 0.2 %, HPK-05 0.1 %, HPK-06 0.0 % of heartbeats.
- **HPK-05 (test) contact problem on 2026-12-11, 18:35–20:20.** Contact was lost at about 18:37
  (run notes). Seen in the data: the noise rises from about 18:10, and from 18:35 the signal spread is
  70–300 mV instead of the usual ~5 mV. It is clean
  again from 20:21, after the pads were pressed on and taped. The ADC did not rail, so the
  saturation check does not catch it. This period is left out of the analysis: `events.csv` has a
  window row (`time` to `end`) covering 18:10–20:21 CET (17:10–19:21 UTC), and the script drops it plus
  15 min either side on all three channels, so the channels stay comparable.
- **HPK-04 (control)**: short disturbance 20:26–20:35 on 2026-12-11 while the pads were taped,
  clean before and after.

## Analysis

```
python apple_analysis/analyze_apples.py --data "Testrun 1 (cologne)" \
    --design "Testrun 1 (cologne)/design.csv" --events "Testrun 1 (cologne)/events.csv" \
    --weights "Testrun 1 (cologne)/weights.csv" --climate "Testrun 1 (cologne)/climate.csv" \
    --out results_testrun1
```

- `design.csv`: before = start to the neighbour being added (about 48 h),
  after = neighbour added to end of run (about 48 h). Times in UTC.
  `sensor_type` is `diy` for all three boxes. `logger` for the test channel is `temp2` (the bag logger).
- `events.csv`: the HPK-05 bad-contact window (with an `end` time) and the two pad fixes (UTC).
- `climate.csv`: columns `time` (UTC), `sensor` (`room` = Temp 1, `temp2` = Temp 2), `temp_c`, `humidity`.
  The loggers record local time, so the times were converted to UTC (one hour earlier).
