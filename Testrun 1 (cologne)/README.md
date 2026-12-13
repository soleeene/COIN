# Testrun 1 (Cologne)

Four days of continuous recording with the three DIY sensor boxes (ESP32 DevKit V1 + AD8232),
uploaded over WiFi to the local ingest server (`biolingo/server/server.py`).

| | |
|---|---|
| Start | 2026-12-09 12:01 CET (11:01 UTC) |
| End | 2026-12-13 12:21 CET (11:21 UTC) |
| Boxes | `biolingo-demo_HPK-04`, `-05`, `-06` |
| Mode | plant (all boxes, whole run) |
| Files | 1156 five-minute WAV chunks per box, 3468 in total, ~208 MB |
| Format | mono int16 WAV, 100 Hz, value = mV × 10, 50 Hz notch + ~21 Hz low-pass applied on the box |

## Contents

- `biolingo-demo_HPK-0X/` — one folder per box. File name: `<device>_<start UTC>_<start epoch>.wav`.
- `biolingo.sqlite` — copy of the server database at the end of the run (file list, sessions,
  events, last heartbeat per box).

## Data quality

- No gaps: the server ran without a restart for the whole run, and every box delivered a chunk
  every 5 minutes.
- Electrode saturation (`sat` > 5 % in the 10 s heartbeat): HPK-04 0.2 %, HPK-05 0.1 %,
  HPK-06 0.0 % of heartbeats.

## Still to fill in

- What each box was attached to (dummy / control / test, which apple) and any events during the run
  (neighbour added, bag opened, touched). Add them to a `design.csv` / `events.csv` as described in
  `apple_analysis/README.md`.
