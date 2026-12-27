"""Match clock synchronization via broadcast overlay timer ROI OCR.

Handles FRC's typical countdown timer sequence:
1. Auto countdown (e.g., 15s standard or 20s in 2026 REBUILT)
2. Broadcast pause between auto and teleop (timer freezes at 0:00 or resets)
3. Teleop countdown (e.g., 135s standard or 140s in 2026 REBUILT)

Core parsing and state-machine logic are pure Python (stdlib only). Optional
OCR backends (``pytesseract`` / ``easyocr``) are imported lazily inside
``read_timer_roi_ocr`` for Colab/Kaggle execution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_TIMER_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:.]\s*(\d{2})(?!\d)")
_SECONDS_RE = re.compile(r"(?<!\d)(\d{1,3})(?!\d)")


@dataclass(frozen=True)
class ClockROI:
    """Pixel crop ``(x1, y1, x2, y2)`` around the broadcast overlay match timer."""

    x1: int
    y1: int
    x2: int
    y2: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class ClockConfig:
    """Season-configurable FRC match phase durations."""

    auto_duration_s: float = 15.0
    teleop_duration_s: float = 135.0
    pause_hold_s: float = 0.5
    max_jump_s: float = 5.0


def parse_timer_text(raw_text: str) -> int | None:
    """Parse an OCR timer string like ``'2:15'``, ``'0:08'``, or ``'14'`` into remaining seconds."""
    if not raw_text:
        return None
    cleaned = raw_text.strip().replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    match = _TIMER_RE.search(cleaned)
    if match:
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        if 0 <= seconds < 60:
            return minutes * 60 + seconds
    sec_match = _SECONDS_RE.search(cleaned)
    if sec_match:
        val = int(sec_match.group(1))
        if 0 <= val <= 300:
            return val
    return None


class MatchClockSynchronizer:
    """Converts per-frame timer OCR readings into monotonic ``(match_time_s, period)``.

    During the pause between auto and teleop, ``match_time_s`` holds at
    ``auto_duration_s`` and ``period`` reports ``"pause"``. Once the teleop
    countdown begins, ``match_time_s`` advances smoothly from ``auto_duration_s``
    to ``auto_duration_s + teleop_duration_s``.
    """

    def __init__(self, fps: float = 30.0, config: ClockConfig | None = None) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        self.fps = float(fps)
        self.cfg = config or ClockConfig()
        self._period: str = "auto"
        self._match_time_s: float = 0.0
        self._last_frame: int | None = None
        self._last_ocr_remaining_s: int | None = None
        self._zero_hold_s: float = 0.0
        self._started: bool = False

    @property
    def period(self) -> str:
        return self._period

    @property
    def match_time_s(self) -> float:
        return self._match_time_s

    def update(self, frame_idx: int, ocr_remaining_s: int | None) -> tuple[float, str]:
        """Advance state machine for ``frame_idx`` using optional OCR countdown value."""
        dt = 0.0
        if self._last_frame is not None and frame_idx >= self._last_frame:
            dt = (frame_idx - self._last_frame) / self.fps
        self._last_frame = frame_idx

        if not self._started:
            self._started = True
            if ocr_remaining_s is not None and ocr_remaining_s > self.cfg.auto_duration_s + 1:
                self._period = "teleop"
                self._match_time_s = self.cfg.auto_duration_s + max(
                    0.0, self.cfg.teleop_duration_s - float(ocr_remaining_s)
                )
            elif ocr_remaining_s is not None:
                self._period = "auto"
                self._match_time_s = max(0.0, self.cfg.auto_duration_s - float(ocr_remaining_s))
            else:
                self._period = "auto"
                self._match_time_s = 0.0
            self._last_ocr_remaining_s = ocr_remaining_s
            return (round(self._match_time_s, 4), self._period)

        if self._period == "auto":
            if ocr_remaining_s is not None:
                if ocr_remaining_s == 0:
                    self._zero_hold_s += dt
                    self._match_time_s = self.cfg.auto_duration_s
                    if self._zero_hold_s >= self.cfg.pause_hold_s or self._last_ocr_remaining_s == 0:
                        self._period = "pause"
                elif ocr_remaining_s > self.cfg.auto_duration_s + 1:
                    # Jumped straight from auto to teleop countdown.
                    self._period = "teleop"
                    self._match_time_s = self.cfg.auto_duration_s + max(
                        0.0, self.cfg.teleop_duration_s - float(ocr_remaining_s)
                    )
                else:
                    candidate = max(0.0, self.cfg.auto_duration_s - float(ocr_remaining_s))
                    if abs(candidate - (self._match_time_s + dt)) <= self.cfg.max_jump_s:
                        self._match_time_s = candidate
                    else:
                        self._match_time_s = min(self.cfg.auto_duration_s, self._match_time_s + dt)
            else:
                self._match_time_s = min(self.cfg.auto_duration_s, self._match_time_s + dt)
                if self._match_time_s >= self.cfg.auto_duration_s:
                    self._period = "pause"

        elif self._period == "pause":
            self._match_time_s = self.cfg.auto_duration_s
            if ocr_remaining_s is not None and ocr_remaining_s > self.cfg.auto_duration_s + 1:
                self._period = "teleop"
                self._match_time_s = self.cfg.auto_duration_s + max(
                    0.0, self.cfg.teleop_duration_s - float(ocr_remaining_s)
                )

        elif self._period == "teleop":
            max_total = self.cfg.auto_duration_s + self.cfg.teleop_duration_s
            if ocr_remaining_s is not None:
                candidate = self.cfg.auto_duration_s + max(
                    0.0, self.cfg.teleop_duration_s - float(ocr_remaining_s)
                )
                if abs(candidate - (self._match_time_s + dt)) <= self.cfg.max_jump_s:
                    self._match_time_s = min(max_total, max(self._match_time_s, candidate))
                else:
                    self._match_time_s = min(max_total, self._match_time_s + dt)
            else:
                self._match_time_s = min(max_total, self._match_time_s + dt)

        self._last_ocr_remaining_s = ocr_remaining_s
        return (round(self._match_time_s, 4), self._period)


def read_timer_roi_ocr(
    frame_bgr: Any,
    roi: ClockROI,
    backend: str = "pytesseract",
) -> int | None:
    """Read remaining seconds from ``roi`` in a BGR frame using an optional OCR backend.

    Imports ``cv2`` and the OCR engine lazily so local CPU environments never
    need heavy OCR dependencies installed.
    """
    import cv2  # lazy import

    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, min(roi.x1, fw))
    x2 = max(x1, min(roi.x2, fw))
    y1 = max(0, min(roi.y1, fh))
    y2 = max(y1, min(roi.y2, fh))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if backend == "pytesseract":
        import pytesseract  # lazy import

        config = "--psm 7 -c tessedit_char_whitelist=0123456789:"
        text = pytesseract.image_to_string(thresh, config=config)
        return parse_timer_text(text)

    if backend == "easyocr":
        import easyocr  # lazy import

        reader = _get_easyocr_reader(easyocr)
        results = reader.readtext(thresh, detail=0, allowlist="0123456789:")
        return parse_timer_text(" ".join(results))

    raise ValueError(f"Unsupported OCR backend: {backend!r}. Use 'pytesseract' or 'easyocr'.")


_EASYOCR_READER: Any = None


def _get_easyocr_reader(easyocr_module: Any) -> Any:
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        _EASYOCR_READER = easyocr_module.Reader(["en"], gpu=True)
    return _EASYOCR_READER
