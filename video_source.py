"""RTSP / file / webcam readers. FFmpeg pipe avoids broken HEVC in OpenCV."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Protocol

import cv2
import numpy as np


class FrameReader(Protocol):
    backend: str
    fps: float

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...

    def reconnect(self) -> None: ...


def is_rtsp_url(source: str) -> bool:
    return source.strip().lower().startswith("rtsp://")


def is_valid_frame(frame: np.ndarray | None, min_std: float = 4.0) -> bool:
    if frame is None or frame.size == 0:
        return False
    if frame.ndim != 3 or frame.shape[2] < 3:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) >= min_std


def hikvision_substream_url(url: str) -> str | None:
    """Hikvision …/Channels/101 (main) → …/102 (sub, usually H.264)."""
    if "/Channels/" not in url:
        return None
    head, tail = url.rsplit("/Channels/", 1)
    try:
        ch = int(tail.split("?")[0].split("/")[0])
    except ValueError:
        return None
    if ch % 100 == 1:
        return f"{head}/Channels/{ch + 1}"
    return None


def resolve_rtsp_url(url: str, *, prefer_substream: bool) -> str:
    if prefer_substream:
        sub = hikvision_substream_url(url)
        if sub:
            print(f"RTSP: substream (H.264) — {sub}")
            print("  (pass --main-stream to keep …/Channels/…01 main / HEVC)")
            return sub
    return url


def scaled_dims(width: int, height: int, max_width: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return max_width, int(max_width * 9 / 16)
    if width <= max_width:
        return width, height
    nw = max_width
    nh = int(round(height * nw / width))
    if nh % 2:
        nh += 1
    return nw, nh


def read_valid(
    reader: FrameReader,
    *,
    max_attempts: int = 120,
    min_std: float = 4.0,
) -> tuple[bool, np.ndarray | None]:
    frame: np.ndarray | None = None
    for _ in range(max_attempts):
        ok, frame = reader.read()
        if ok and is_valid_frame(frame, min_std=min_std):
            return True, frame
        time.sleep(0.03)
    return False, frame


# ── OpenCV ───────────────────────────────────────────────────────────────────


def configure_rtsp_ffmpeg(rtsp_tcp: bool, stimeout_sec: int) -> None:
    parts = [
        "fflags;nobuffer",
        "flags;low_delay",
        f"stimeout;{int(stimeout_sec * 1_000_000)}",
    ]
    if rtsp_tcp:
        parts.insert(0, "rtsp_transport;tcp")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(parts)


class OpencvReader:
    backend = "opencv"

    def __init__(
        self,
        source: int | str,
        *,
        rtsp_tcp: bool = True,
        buffer_size: int = 1,
        stimeout_sec: int = 15,
    ):
        self.source = source
        self.rtsp_tcp = rtsp_tcp
        self.buffer_size = buffer_size
        self.stimeout_sec = stimeout_sec
        self._cap: cv2.VideoCapture | None = None
        self.fps = 25.0
        self._open()

    def _open(self) -> None:
        if isinstance(self.source, str) and is_rtsp_url(self.source):
            configure_rtsp_ffmpeg(self.rtsp_tcp, self.stimeout_sec)
        self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if self.buffer_size >= 0:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open source: {self.source}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)

    def warmup(self, n: int) -> None:
        if self._cap is None or n <= 0:
            return
        for _ in range(n):
            self._cap.grab()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def reconnect(self) -> None:
        self.release()
        time.sleep(0.4)
        self._open()


# ── FFmpeg pipe (stable HEVC/H.264 on macOS) ─────────────────────────────────


class FfmpegRtspReader:
    backend = "ffmpeg"

    def __init__(
        self,
        url: str,
        *,
        max_width: int = 1280,
        rtsp_tcp: bool = True,
        stimeout_sec: int = 15,
    ):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found — install: brew install ffmpeg")
        self.url = url
        self.max_width = max_width
        self.rtsp_tcp = rtsp_tcp
        self.stimeout_us = int(stimeout_sec * 1_000_000)
        self.width = 0
        self.height = 0
        self.fps = 25.0
        self._proc: subprocess.Popen | None = None
        self._start()

    def _probe(self) -> tuple[int, int, float, str]:
        if not shutil.which("ffprobe"):
            return self.max_width, int(self.max_width * 9 / 16), 25.0, "unknown"
        cmd = [
            "ffprobe",
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtsp_transport",
            "tcp" if self.rtsp_tcp else "udp",
            "-stimeout",
            str(self.stimeout_us),
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,codec_name",
            "-of",
            "json",
            self.url,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30)
        data = json.loads(out)
        streams = data.get("streams") or [{}]
        st = streams[0]
        w = int(st.get("width") or self.max_width)
        h = int(st.get("height") or int(w * 9 / 16))
        codec = st.get("codec_name") or "unknown"
        fps = 25.0
        rate = st.get("r_frame_rate") or "25/1"
        if "/" in str(rate):
            num, den = str(rate).split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        return w, h, fps, codec

    def _start(self) -> None:
        self.release()
        src_w, src_h, self.fps, codec = self._probe()
        self.width, self.height = scaled_dims(src_w, src_h, self.max_width)
        print(f"FFmpeg RTSP: {self.width}×{self.height}  codec={codec}  fps≈{self.fps:.1f}")

        transport = "tcp" if self.rtsp_tcp else "udp"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtsp_transport",
            transport,
            "-stimeout",
            str(self.stimeout_us),
            "-i",
            self.url,
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"scale={self.width}:{self.height}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.width * self.height * 3 * 4,
        )

    def warmup(self, n: int) -> None:
        for _ in range(max(0, n)):
            self.read()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._proc is None or self._proc.stdout is None:
            return False, None
        if self._proc.poll() is not None:
            return False, None
        nbytes = self.width * self.height * 3
        raw = self._proc.stdout.read(nbytes)
        if len(raw) != nbytes:
            return False, None
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame.copy()

    def release(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def reconnect(self) -> None:
        time.sleep(0.4)
        self._start()


def create_reader(
    source: int | str,
    *,
    decode: str = "auto",
    rtsp_tcp: bool = True,
    max_width: int = 1280,
    prefer_substream: bool = True,
    stimeout_sec: int = 15,
) -> FrameReader:
    """
    decode: auto | ffmpeg | opencv
    For RTSP, auto prefers ffmpeg (fixes broken HEVC on Hikvision main stream).
    """
    url = source
    if isinstance(source, str) and is_rtsp_url(source):
        url = resolve_rtsp_url(source, prefer_substream=prefer_substream)
        want_ffmpeg = decode in ("auto", "ffmpeg") and shutil.which("ffmpeg")
        if want_ffmpeg:
            try:
                return FfmpegRtspReader(
                    url,
                    max_width=max_width,
                    rtsp_tcp=rtsp_tcp,
                    stimeout_sec=stimeout_sec,
                )
            except Exception as exc:
                if decode == "ffmpeg":
                    raise
                print(f"FFmpeg reader failed ({exc}) — falling back to OpenCV")
        elif decode == "ffmpeg":
            raise RuntimeError("ffmpeg not in PATH (brew install ffmpeg)")
        return OpencvReader(
            url,
            rtsp_tcp=rtsp_tcp,
            stimeout_sec=stimeout_sec,
        )

    return OpencvReader(
        source,
        rtsp_tcp=rtsp_tcp,
        stimeout_sec=stimeout_sec,
    )
