#!/usr/bin/env python3
"""
Market client counter — count IN/OUT when a tracked person leaves the frame.

Uses YOLO person detection + BoT-SORT. A crossing is recorded while the person
is visible; the counter increments only when that track disappears (lost ID):
  • OUT ROI → IN ROI, then track lost  → +1 IN
  • IN ROI  → OUT ROI, then track lost → +1 OUT

If a person crosses multiple times before disappearing, only the most recent
crossing direction is counted.

ROI setup (draw in order):
  • ROI 1 (green)  = inside / IN zone  (e.g. shop floor)
  • ROI 2 (blue)   = outside / OUT zone (e.g. street)
  • S = save polygon, U = undo, Q = done after 2 regions
  • If foot is in both polygons, ROI 2 wins.

Install:
    pip install ultralytics opencv-python numpy

Run:
    python roi_crossing_counter.py --source rtsp://user:pass@ip/stream
    python roi_crossing_counter.py --source video.mp4
    # annotated.mp4 saved on quit (use --no-save-video to skip)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from video_source import (
    FrameReader,
    OpencvReader,
    create_reader,
    is_rtsp_url,
    is_valid_frame,
    read_valid,
)

try:
    from ultralytics import YOLO
except ImportError:
    print("pip install ultralytics")
    sys.exit(1)

try:
    import torch
except ImportError:
    torch = None  # type: ignore

CONF = 0.38
IOU = 0.45
TRACKER = "botsort.yaml"
TRAIL_LEN = 40
CODEC_PREF = ["mp4v", "avc1", "xvid"]

REGION_COLORS = [
    (0, 255, 0),   # ROI 1 — inside (IN zone)
    (0, 0, 255),   # ROI 2 — outside (OUT zone)
]
PANEL_BG = (2, 109, 253)  # #fd6d02
PANEL_TEXT = (255, 255, 255)


def resolve_device(req: str) -> str:
    """Pick YOLO inference device: CUDA GPU, Apple MPS, or CPU."""
    r = (req or "auto").strip().lower()
    if torch is None:
        return "cpu"
    if r == "auto":
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if r == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        print("MPS unavailable — using CPU")
        return "cpu"
    if r == "cpu":
        return "cpu"
    return req


def foot_of(box_xyxy) -> tuple[int, int]:
    """Bottom-center of a YOLO bounding box — used as the person's ground contact point."""
    x1, y1, x2, y2 = map(int, box_xyxy)
    return ((x1 + x2) // 2, y2)


def which_roi(foot: tuple[int, int], poly_in: np.ndarray, poly_out: np.ndarray) -> Optional[str]:
    """
    Classify a foot point as inside the IN zone, OUT zone, or neither.

    Returns 'in', 'out', or None. When polygons overlap, OUT (ROI 2) wins.
    """
    in_out = cv2.pointPolygonTest(poly_out, foot, False) >= 0
    in_in = cv2.pointPolygonTest(poly_in, foot, False) >= 0
    if in_out:
        return "out"
    if in_in:
        return "in"
    return None


def open_writer(path: Path, fps: float, w: int, h: int) -> tuple[cv2.VideoWriter | None, str | None]:
    """Create an MP4 writer, trying several codecs until one opens successfully."""
    out_fps = max(5.0, min(60.0, fps if fps > 1 else 25.0))
    for codec in CODEC_PREF:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), out_fps, (w, h))
        if wr.isOpened():
            return wr, codec
        wr.release()
    return None, None


@dataclass
class TrackRoiState:
    """
    Per-track ROI memory for one BoT-SORT identity.

    last_roi:     Which zone ('in' / 'out') the foot was in on the previous frame.
    pending_cross: Crossing detected but not yet counted — applied when the track
                   is lost. 'in' = out→in, 'out' = in→out.
    """

    last_roi: Optional[str] = None
    pending_cross: Optional[str] = None


class ROISelector:
    """
    Interactive UI to draw the two counting polygons on the first video frame.

    ROI 1 (green) = inside shop / IN zone.
    ROI 2 (blue)  = outside street / OUT zone.
    """
    NUM_REGIONS = 2

    def __init__(self, frame: np.ndarray):
        """Store the reference frame; user clicks vertices on top of it."""
        self.base_frame = frame.copy()
        self.current_pts: list = []
        self.polygons: list = []

    def _on_mouse(self, event, x, y, flags, param):
        """Left-click adds a vertex to the polygon currently being drawn."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_pts.append((x, y))

    def is_complete(self) -> bool:
        """True when both IN and OUT polygons have been saved."""
        return len(self.polygons) >= self.NUM_REGIONS

    def _draw(self) -> np.ndarray:
        """Render saved polygons, in-progress vertices, and on-screen instructions."""
        img = self.base_frame.copy()
        labels = ["IN (inside)", "OUT (outside)"]
        for i, poly in enumerate(self.polygons):
            cv2.polylines(img, [poly], True, REGION_COLORS[i], 2)
            cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
            cv2.putText(img, labels[i], (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, REGION_COLORS[i], 2)
        for pt in self.current_pts:
            cv2.circle(img, pt, 5, (255, 255, 0), -1)
        if len(self.current_pts) > 1:
            cv2.polylines(img, [np.array(self.current_pts, np.int32)], False, (255, 255, 0), 2)
        rn = len(self.polygons) + 1
        hint = "IN zone" if rn == 1 else "OUT zone"
        for i, line in enumerate(
            [
                f"Draw ROI {rn} ({hint}): click vertices",
                "S = save (>=3 pts)  U = undo  Q = start when 2 ROIs saved",
                "Count on track lost: OUT->IN = +1 IN, IN->OUT = +1 OUT",
            ]
        ):
            cv2.putText(img, line, (10, 22 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
        return img

    def run(self) -> list[np.ndarray]:
        """Block until both ROIs are saved; return [poly_in, poly_out] as numpy arrays."""
        win = "ROI setup — market client counter"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self._on_mouse)
        print("Draw ROI 1 = inside (IN), then ROI 2 = outside (OUT)")
        print("S=save  U=undo  Q=finish")
        while True:
            cv2.imshow(win, self._draw())
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if len(self.current_pts) >= 3:
                    self.polygons.append(np.array(self.current_pts, np.int32))
                    print(f"Saved ROI {len(self.polygons)}")
                    self.current_pts = []
                    if len(self.polygons) == self.NUM_REGIONS:
                        break
                else:
                    print("Need at least 3 points")
            elif key == ord("u") and self.current_pts:
                self.current_pts.pop()
            elif key == ord("q"):
                if len(self.polygons) < self.NUM_REGIONS:
                    print(f"Need {self.NUM_REGIONS} regions (have {len(self.polygons)})")
                else:
                    break
        cv2.destroyWindow(win)
        return self.polygons


def print_selected_rois(poly_in: np.ndarray, poly_out: np.ndarray) -> None:
    """Print ROI vertices for copy-paste into camera / module config."""

    def to_list(poly: np.ndarray) -> list[list[int]]:
        return [[int(x), int(y)] for x, y in poly.reshape(-1, 2)]

    config = {
        "polygon_in": to_list(poly_in),
        "polygon_out": to_list(poly_out),
    }
    print("\n--- Selected ROIs (copy into config) ---")
    print("ROI 1 = IN (inside / shop):")
    print(json.dumps(config["polygon_in"], ensure_ascii=False))
    print("ROI 2 = OUT (outside / street):")
    print(json.dumps(config["polygon_out"], ensure_ascii=False))
    print("\nModule config snippet:")
    print(
        json.dumps(
            {
                "type": "market_client_counter",
                "polygon_in": config["polygon_in"],
                "polygon_out": config["polygon_out"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("---\n")


@dataclass
class CounterRuntime:
    """
    Live counting session: YOLO tracks, ROI state, totals, and optional CSV log.

    Counts are deferred until a track ID disappears from the tracker output.
    """

    poly_in: np.ndarray
    poly_out: np.ndarray
    infer_device: str
    track_state: dict[int, TrackRoiState] = field(default_factory=dict)
    foot_history: dict[int, deque] = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=TRAIL_LEN)))
    count_in: int = 0
    count_out: int = 0
    frame_no: int = 0
    csv_fh: object | None = field(default=None, repr=False)
    csv_w: object | None = field(default=None, repr=False)

    def open_csv(self, path: Path) -> None:
        """Start writing one row per counted crossing to events.csv."""
        self.csv_fh = open(path, "w", newline="", encoding="utf-8")
        self.csv_w = csv.writer(self.csv_fh)
        self.csv_w.writerow(
            ["timestamp", "iso_time", "event", "track_id", "detail", "total_in", "total_out"]
        )

    def close_csv(self) -> None:
        """Flush and close the events CSV file handle."""
        if self.csv_fh:
            self.csv_fh.close()
            self.csv_fh = None
            self.csv_w = None

    def _log_event(self, event: str, track_id: int, detail: str) -> None:
        """Append a single IN/OUT event row with running totals."""
        if not self.csv_w:
            return
        self.csv_w.writerow(
            [
                f"{time.time():.3f}",
                datetime.now().isoformat(timespec="seconds"),
                event,
                track_id,
                detail,
                self.count_in,
                self.count_out,
            ]
        )
        self.csv_fh.flush()

    def on_roi_update(self, track_id: int, roi: Optional[str]) -> None:
        """
        Update ROI state for one track on this frame.

        Detects zone transitions (out→in or in→out) and stores them as
        pending_cross. The counter is NOT incremented here — that happens
        in forget_track when the ID vanishes from the tracker.
        """
        st = self.track_state.setdefault(track_id, TrackRoiState())
        prev = st.last_roi

        if roi is not None and prev is not None and roi != prev:
            if prev == "out" and roi == "in":
                st.pending_cross = "in"
            elif prev == "in" and roi == "out":
                st.pending_cross = "out"

        if roi is not None:
            st.last_roi = roi

    def _apply_pending_cross(self, track_id: int, st: TrackRoiState) -> None:
        """Increment IN total when a track with out→in pending cross disappears."""
        if st.pending_cross == "in":
            self.count_in += 1
            print(
                f"  IN +1  track={track_id}  (out→in, track lost)  "
                f"total IN={self.count_in}"
            )
            self._log_event("in", track_id, "out_to_in_on_lost")

    def forget_track(self, track_id: int) -> None:
        """
        Called when BoT-SORT no longer returns this track ID.

        If the person crossed a ROI boundary before disappearing, apply
        the pending count now (out→in → IN, in→out → OUT).
        """
        st = self.track_state.get(track_id)
        if st is not None:
            self._apply_pending_cross(track_id, st)
        self.track_state.pop(track_id, None)
        self.foot_history.pop(track_id, None)


def run(
    source: str,
    model_path: str,
    device_req: str,
    artifact_base: str | None,
    save_csv: bool,
    save_video: bool,
    win_w: int | None,
    win_h: int | None,
    rtsp_tcp: bool,
    warmup_grabs: int,
    decode: str,
    prefer_substream: bool,
    max_width: int,
) -> None:
    """
    Main loop: open video, draw ROIs, track people, count on track loss.

    Each frame: YOLO+BoT-SORT → foot point → which_roi → on_roi_update.
    Tracks that drop out of the result set trigger forget_track → count.
    """
    infer_device = resolve_device(device_req)
    model = YOLO(model_path)
    print(f"Model {model_path}  device={infer_device}  tracker={TRACKER}")
    print("Counting: on track lost after OUT→IN or IN→OUT crossing")

    src: int | str = int(source) if source.isdigit() else source
    try:
        reader: FrameReader = create_reader(
            src,
            decode=decode,
            rtsp_tcp=rtsp_tcp,
            max_width=max_width,
            prefer_substream=prefer_substream,
        )
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    print(f"Decoder: {reader.backend}")
    if hasattr(reader, "warmup"):
        reader.warmup(warmup_grabs)  # type: ignore[attr-defined]

    fps = reader.fps
    ok, frame0 = read_valid(reader)
    if not ok or frame0 is None:
        print("Cannot read a valid video frame.")
        if isinstance(src, str) and is_rtsp_url(src):
            print("Tips:")
            print("  • Install ffmpeg: brew install ffmpeg")
            print("  • Use substream: …/Channels/102 (auto if you pass …/101)")
            print("  • Or: --decode ffmpeg --main-stream only if you need main")
        reader.release()
        sys.exit(1)

    h, w = frame0.shape[:2]
    print(f"Video: {w}×{h}  fps≈{fps:.1f}  backend={reader.backend}")

    if win_w and win_h:
        frame0 = cv2.resize(frame0, (win_w, win_h))

    polys = ROISelector(frame0).run()
    if len(polys) != 2:
        print("Need exactly 2 ROIs")
        sys.exit(1)
    poly_in, poly_out = polys[0], polys[1]
    print_selected_rois(poly_in, poly_out)

    rt = CounterRuntime(poly_in=poly_in, poly_out=poly_out, infer_device=infer_device)

    session_dir: Path | None = None
    writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    if artifact_base:
        session_dir = Path(artifact_base) / datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir.mkdir(parents=True, exist_ok=True)
        if save_csv:
            rt.open_csv(session_dir / "events.csv")
            print(f"CSV → {session_dir / 'events.csv'}")
        if save_video:
            fh, fw = frame0.shape[:2]
            video_path = session_dir / "annotated.mp4"
            writer, vcodec = open_writer(video_path, fps, fw, fh)
            if writer:
                print(f"Video → {video_path}  [{vcodec}]")
            else:
                print("VideoWriter failed — no annotated.mp4")

    win = "Market client counter"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    prev_active: set[int] = set()
    use_first = True

    while True:
        if use_first:
            frame = frame0.copy()
            use_first = False
        else:
            ok, frame = reader.read()
            if not ok or not is_valid_frame(frame):
                if ok and frame is not None:
                    continue
                if isinstance(reader, OpencvReader) and isinstance(src, str) and Path(str(src)).is_file():
                    if reader._cap is not None:
                        reader._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.05)
                    continue
                print("Stream lost — reconnecting…")
                reader.reconnect()
                if hasattr(reader, "warmup"):
                    reader.warmup(max(5, warmup_grabs // 3))  # type: ignore[attr-defined]
                ok, frame = read_valid(reader, max_attempts=60)
                if not ok or frame is None:
                    continue
            if win_w and win_h:
                frame = cv2.resize(frame, (win_w, win_h))

        rt.frame_no += 1

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=CONF,
            iou=IOU,
            tracker=TRACKER,
            device=infer_device,
            verbose=False,
        )

        curr_active: set[int] = set()

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, ids):
                foot = foot_of(box)
                curr_active.add(track_id)
                roi = which_roi(foot, poly_in, poly_out)
                rt.on_roi_update(track_id, roi)

                rt.foot_history[track_id].append(foot)
                x1, y1, x2, y2 = map(int, box)
                if roi == "in":
                    col = REGION_COLORS[0]
                elif roi == "out":
                    col = REGION_COLORS[1]
                else:
                    col = (140, 140, 140)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"id:{track_id}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
                cv2.circle(frame, foot, 4, (255, 255, 255), -1)

        for lost_id in prev_active - curr_active:
            rt.forget_track(lost_id)

        prev_active = curr_active

        cv2.polylines(frame, [poly_in], True, REGION_COLORS[0], 2)
        cv2.polylines(frame, [poly_out], True, REGION_COLORS[1], 2)
        pad = 10
        cv2.rectangle(frame, (pad, pad), (pad + 260, pad + 58), PANEL_BG, -1)
        cv2.putText(
            frame,
            f"CUSTOMERS IN  {rt.count_in:>6}",
            (pad + 8, pad + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            PANEL_TEXT,
            2,
        )
        cv2.putText(
            frame,
            "count on track lost",
            (pad + 8, pad + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            PANEL_TEXT,
            1,
        )
        cv2.putText(frame, "ESC quit", (pad, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

        if writer is not None:
            writer.write(frame)

        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    if writer is not None:
        writer.release()
        if video_path is not None:
            print(f"Video saved: {video_path}")

    if session_dir:
        summary = {
            "total_in": rt.count_in,
            "total_out": rt.count_out,
            "counting_mode": "cross_on_track_lost",
            "tracker": TRACKER,
        }
        if video_path is not None:
            summary["annotated_mp4"] = video_path.name
        (session_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Summary → {session_dir / 'summary.json'}")

    rt.close_csv()
    reader.release()
    cv2.destroyAllWindows()
    print(f"Done. CUSTOMERS IN={rt.count_in}")


def main() -> None:
    """Parse CLI flags and start the counting session."""
    ap = argparse.ArgumentParser(
        description="Dual-ROI market counter — IN/OUT when track is lost after crossing (BoT-SORT)"
    )
    ap.add_argument("--source", required=True, help="RTSP URL, video file, or 0 for webcam")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default="recordings", help="Session folder for CSV / summary / video")
    ap.add_argument("--no-save", action="store_true", help="Do not write CSV, video, or summary.json")
    ap.add_argument(
        "--no-save-video",
        action="store_true",
        help="Do not write annotated.mp4 (CSV still saved unless --no-save)",
    )
    ap.add_argument("--resize", default="", metavar="WxH", help="Optional resize, e.g. 960x540")
    ap.add_argument(
        "--no-rtsp-tcp",
        action="store_true",
        help="Use UDP for RTSP (default is TCP — more reliable)",
    )
    ap.add_argument(
        "--warmup-grabs",
        type=int,
        default=40,
        help="RTSP frames to discard before show (default: 40)",
    )
    ap.add_argument(
        "--main-stream",
        action="store_true",
        help="Keep Hikvision main channel (…/101 HEVC). Default uses substream …/102",
    )
    ap.add_argument(
        "--decode",
        choices=("auto", "ffmpeg", "opencv"),
        default="auto",
        help="RTSP decoder: auto=ffmpeg if installed (recommended), else opencv",
    )
    ap.add_argument(
        "--max-width",
        type=int,
        default=1280,
        help="Max frame width for ffmpeg RTSP (default 1280, faster + stable)",
    )
    args = ap.parse_args()

    artifact_base: str | None = None if args.no_save else args.out_dir
    save_csv = not args.no_save
    save_video = not args.no_save and not args.no_save_video

    wh: tuple[int | None, int | None] = (None, None)
    if args.resize and "x" in args.resize.lower():
        a, b = args.resize.lower().split("x", 1)
        wh = (int(a), int(b))

    run(
        args.source,
        args.model,
        args.device,
        artifact_base,
        save_csv,
        save_video,
        wh[0],
        wh[1],
        rtsp_tcp=not args.no_rtsp_tcp,
        warmup_grabs=args.warmup_grabs,
        decode=args.decode,
        prefer_substream=not args.main_stream,
        max_width=args.max_width,
    )


if __name__ == "__main__":
    main()
