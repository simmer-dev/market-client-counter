# Market client counter

Counts **every** person crossing between two ROIs (not unique visitors). Built from `people-counter` patterns with **BoT-SORT** and simpler rules.

## Counting rules

| Draw order | Zone | Color |
|------------|------|--------|
| ROI 1 | Inside (shop / market) | Green |
| ROI 2 | Outside (street / corridor) | Blue |

| Event | When |
|-------|------|
| **+1 IN** | Track foot moves **OUT → IN** (outside polygon → inside polygon) |
| **+1 OUT** | Track foot moves **IN → OUT** |

Same person walking in and out five times → **five IN and five OUT** (no deduplication).

No ghost merge, no appearance re-ID, no “count once when track disappears”.

## Install & run

```bash
cd market-client-counter
pip install ultralytics opencv-python numpy

python roi_crossing_counter.py --source "rtsp://user:pass@IP:554/Streaming/Channels/101"
python roi_crossing_counter.py --source video.mp4 --resize 960x540
```

On quit (ESC), each run saves under `recordings/YYYYMMDD_HHMMSS/`:

- `events.csv`
- `annotated.mp4` (with boxes + IN/OUT overlay)
- `summary.json`

Skip video only: `--no-save-video`. Skip everything: `--no-save`.

Requires **ffmpeg** for stable RTSP on Mac: `brew install ffmpeg`

- Passing `…/Channels/101` auto-switches to **`102`** (H.264 substream) unless you pass `--main-stream`.
- Decoder defaults to **ffmpeg pipe** (`--decode auto`), which fixes broken/green HEVC frames from OpenCV.

### Broken / flickering HEVC footage

| Fix | Command |
|-----|---------|
| Substream (default) | `--source …/Channels/101` → uses 102 automatically |
| Force ffmpeg | `--decode ffmpeg` |
| Force OpenCV | `--decode opencv` (may glitch on HEVC) |
| Main 4K stream | `--main-stream --decode ffmpeg` |

PyCharm: pass `--source` in run configuration (required).

1. Draw **inside** polygon (ROI 1), press **S**.
2. Draw **outside** polygon (ROI 2), press **S**, then **Q**.
3. **ESC** to stop — video and CSV are written automatically.

## vs `people-counter/roi_dual_tracker.py`

| | people-counter | market-client-counter |
|--|----------------|------------------------|
| Same person twice | Counted once (canonical ID) | Counted every crossing |
| IN trigger | OUT → IN → leave frame | OUT → IN edge |
| OUT trigger | IN → OUT edge (once per ID) | IN → OUT edge (every time) |
| Ghost / appearance | Yes | No |
