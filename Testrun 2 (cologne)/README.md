# Testrun 2 (Cologne)

Apple experiment, second run: same question as Testrun 1. Does a healthy apple's signal change
when a rotten apple is added next to it, compared with adding a healthy apple? Recorded with the
three DIY sensor boxes (ESP32 DevKit V1 + AD8232), uploaded over WiFi to the local ingest server
(`biolingo/server/server.py`). All times are local time (CET = UTC+1) unless marked UTC.

**What is new compared with Testrun 1:** the boxes record at **400 Hz** (raw, unfiltered) in
**75 s** chunks instead of 100 Hz (filtered on the box) in 5-minute chunks. The boxes were
switched to the new firmware during the first hour of the run (see Data quality).

## Setup

| Box | Channel | Apple at start |
|---|---|---|
| `biolingo-demo_HPK-04` | dummy | none (electrodes only) |
| `biolingo-demo_HPK-05` | control | healthy apple, 158 g |
| `biolingo-demo_HPK-06` | test | healthy apple, 160 g |

**Note:** the assignment differs from Testrun 1 (there: 04 control, 05 test, 06 dummy).

Climate loggers (`climate.csv`):
- **Temp 1** (`room`): room temperature and humidity.
- **Temp 2** (`temp2`): inside the zip bag of the test channel (HPK-06), as in Testrun 1.

## Timeline

| Date | Time | What happened |
|---|---|---|
| 2026-12-19 | 15:50 | Start of run. Apples weighed and placed |
| 2026-12-19 | 16:02–16:19 | Boxes flashed from 100 Hz to 400 Hz firmware (recording paused per box, see below) |
| 2026-12-19 | 16:40 | From here on all three boxes record at 400 Hz without interruption |
| 2026-12-20 | 22:46 | Recording stops on all boxes for under 1 min. Not in the run notes; probably a short power interruption |
| 2026-12-21 | 15:53 | Neighbour apples added: rotten apple (130 g) to the test channel, healthy apple (152 g) to the control channel |
| 2026-12-22 | 19:32 | Power loss: recording stops on all boxes for about 1 min (noted as 19:34, day taken from the data) |
| 2026-12-23 | 13:45 | HPK-05 (control) loses electrode contact, until the end of the run |
| 2026-12-23 | 15:50 | End of run. Apples weighed |

## Apple weights

| Channel | Apple | Start | End (2026-12-23) |
|---|---|---|---|
| test (HPK-06) | healthy apple, from start | 160 g | 159 g |
| test (HPK-06) | rotten apple, added 2026-12-21 | 130 g | not weighed |
| control (HPK-05) | healthy apple, from start | 158 g | 156 g |
| control (HPK-05) | healthy apple, added 2026-12-21 | 152 g | 152 g |

The rotten apple weighed 162 g when it was bought, 131 g on 2026-12-19 and 130 g when it was
added on 2026-12-21. It had lost about 20 % of its weight before it was used in this run.

## Data

| | |
|---|---|
| Recording | 2026-12-19 15:46 to 2026-12-23 15:51 (cut at the end of the run; the first chunks start a few minutes before the run) |
| Files | HPK-04: 4592, HPK-05: 4589, HPK-06: 4590 WAV chunks, 13 771 in total, ~827 MB |
| Format | mono int16 WAV, value = mV × 10. From 16:12–16:18 on 2026-12-19 (per box): **400 Hz, 75 s chunks, raw** (no notch or low-pass on the box). Before that: 100 Hz, 5-minute chunks, 50 Hz notch + ~21 Hz low-pass on the box (3–4 files per box) |
| Mode | plant (all boxes, whole run) |

- `biolingo-demo_HPK-0X/`: one folder per box. File name: `<device>_<start UTC>_<start epoch>.wav`.
- `biolingo.sqlite`: copy of the server database at the end of the run.
- `climate.csv`: hourly, columns `time` (UTC), `sensor` (`room`, `temp2`), `temp_c`, `humidity`.
  2026-12-19 00:00 to 2026-12-23 15:00 (`room`) / 16:00 (`temp2`), no gaps.
- `design.csv`, `events.csv`, `weights.csv`: inputs for `apple_analysis/analyze_apples.py` (see below).

The files from the start of the run (2026-12-19 15:46–16:40) had been deleted from the server's
data folder on 2026-12-19 at 16:40. They were restored from the recycle bin; the server
database lists exactly these files, so nothing is missing.

## Data quality

- **Start of run, 2026-12-19 15:50–16:45: leave out.** HPK-04 (dummy) and HPK-05 (control) are railed (0 or 3300 mV)
  until about 16:05. The boxes were then flashed to 400 Hz. Recording paused on HPK-04 16:02–16:12 and 16:15–16:16,
  HPK-05 16:02–16:07 and 16:12–16:18, HPK-06 16:02–16:12 and 16:15–16:19. Each box was reset over USB once or twice up to 16:40, with
  a short disturbance each time. The analysis skips the first 2 h after the start anyway.
- **Gaps.** Apart from the flashing, there are only the two short stops on all boxes
  (2026-12-20 22:46, under 1 min; 2026-12-22 19:32, about 1 min). The boxes restarted by themselves
  and the signal is clean before and after. The chunk that was running when the power went is lost.
- **Saturation**: after 16:40 on 2026-12-19, no 5-minute bin has more than 5 % railed samples on any box.
- **Signal spread** (standard deviation of the 50 Hz-notched signal per 5 minutes, median): HPK-04 10 mV,
  HPK-05 8 mV, HPK-06 9 mV. Higher than Testrun 1 (~5 mV), because the data is no longer
  low-pass filtered on the box.
- **Neighbour apples added, 2026-12-21:** handling is visible first at 15:52 on HPK-06 (test, rotten
  apple), then at 15:53 on HPK-05 (control, healthy apple), and only slightly on HPK-04 (dummy, 15:52).
  Clean again within a minute.
- **HPK-05 (control) contact problem on 2026-12-23 from 13:45 to the end of the run.** The signal spread
  rises from ~8 mV to 350–500 mV and the mean drops from 1565 to ~1330 mV. The ADC does not rail, so the
  saturation check does not catch it. **Leave this period out.** `design.csv` ends the control channel at
  13:35 (12:35 UTC) for this reason; the other two channels run to 15:50.

## Analysis

The options `--climate` and `--weights` are in the version of `apple_analysis/analyze_apples.py`
on branch `testrun-1-cologne`.

```
python apple_analysis/analyze_apples.py --data "Testrun 2 (cologne)" \
    --design "Testrun 2 (cologne)/design.csv" --events "Testrun 2 (cologne)/events.csv" \
    --weights "Testrun 2 (cologne)/weights.csv" --climate "Testrun 2 (cologne)/climate.csv" \
    --out results_testrun2
```

- `design.csv`: before = start to the neighbour being added (about 48 h),
  after = neighbour added to end of run (about 48 h; control channel about 46 h, see above). Times in UTC.
  `sensor_type` is `diy` for all three boxes. `logger` for the test channel is `temp2` (the bag logger).
- `events.csv`: flashing, resets, the two power interruptions, the neighbour being added and the
  HPK-05 (control) contact problem (UTC). Bins within ±15 min of an event are dropped.
- The data is 400 Hz and raw: the analysis cuts the 50 Hz mains line out in the frequency domain.
  The few 100 Hz files at the start fall in the skipped first 2 h.
