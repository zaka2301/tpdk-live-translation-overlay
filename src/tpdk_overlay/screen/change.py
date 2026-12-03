"""Slide-change detection that ignores cursor/caret noise (FR-05, NFR-03).

Consecutive frames are reduced to a small grayscale thumbnail before they are
compared. Each thumbnail cell is the *mean* of a stride x stride block of luma
samples, not a single sampled pixel: video compression and antialiasing jitter
average out while a cursor or text caret still shifts one or two cells and
stays below any sane ``screen.change_threshold``. A 1920x1080 frame still costs
only ~160x90 values per pass.

The first frame after construction (or ``reset``) reports ``1.0`` so the OCR
loop always recognizes the initial slide.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tpdk_overlay.config import ScreenConfig
from tpdk_overlay.contracts import BBox
from tpdk_overlay.ports import ImageArray

# Longest thumbnail side. 160 keeps a 16:9 slide near 90 rows, which renders a
# cursor as at most a couple of pixels after the stride is applied.
_THUMBNAIL_LONG_SIDE = 160
# Per-pixel luma delta that counts as changed (out of 255). Lower values make
# compression/antialiasing noise count as a slide change.
_PIXEL_DELTA = 16


def _thumbnail(image: ImageArray) -> tuple[np.ndarray, int]:
    """Area-averaged luma thumbnail in ``int16`` (BGR input, physical pixels).

    Returns the thumbnail and its sampling stride so callers can map region
    boxes (physical pixels) onto thumbnail cells.
    """

    if image.ndim == 2:
        gray_source = image.astype(np.int32)
    elif image.ndim == 3 and image.shape[2] >= 3:
        # int32: 255 * 150 overflows int16 before the shift.
        bgr = image[:, :, :3].astype(np.int32)
        # ITU-R BT.601 luma with integer weights (B=.114, G=.587, R=.299).
        gray_source = (bgr[:, :, 2] * 77 + bgr[:, :, 1] * 150 + bgr[:, :, 0] * 29) >> 8
    else:
        raise ValueError(f"unexpected image shape: {image.shape!r}")

    height, width = gray_source.shape[:2]
    stride = max(1, int(np.ceil(max(height, width) / _THUMBNAIL_LONG_SIDE)))
    rows = height // stride
    cols = width // stride
    if rows < 1 or cols < 1:
        # Degenerate capture strip: keep physical-pixel coordinates.
        return gray_source.astype(np.int16, copy=False), 1
    cropped = np.ascontiguousarray(gray_source[: rows * stride, : cols * stride])
    pooled = cropped.reshape(rows, stride, cols, stride).mean(axis=(1, 3))
    return np.rint(pooled).astype(np.int16), stride


class SlideChangeDetector:
    """Fraction of thumbnail pixels that changed since the previous frame."""

    def __init__(self, config: ScreenConfig) -> None:
        self._config = config
        self._previous: np.ndarray | None = None
        # Cells that changed while OCR text stayed the same; seeded by
        # ``mark_motion``. ``_motion_hits`` counts down so the mask recovers
        # when the webcam/video stops moving.
        self._last_changed: np.ndarray | None = None
        self._motion_hits: np.ndarray | None = None

    def score(self, image: ImageArray, *, mask: Sequence[BBox] = ()) -> float:
        """Return ``0.0..1.0``; ``1.0`` when there is no comparable previous frame.

        ``mask`` lists region-relative boxes to ignore (the overlay panels the
        OCR loop painted itself). They are excluded from both the changed count
        and the denominator, so an overlay repaint never looks like a slide
        change while a real change elsewhere still trips the threshold.

        Cells marked as motion (a webcam inset, video, animation) are excluded
        the same way, but never more than ``screen.max_motion_fraction`` of the
        frame: a mostly-moving picture falls back to the raw pixel score.
        """

        current, stride = _thumbnail(image)
        previous = self._previous
        self._previous = current
        if previous is None or previous.shape != current.shape:
            self._last_changed = None
            self._motion_hits = None
            return 1.0
        changed = np.abs(current - previous) > _PIXEL_DELTA

        keep = np.ones(current.shape, dtype=bool)
        height, width = keep.shape
        for bbox in mask:
            x0 = max(0, bbox.x // stride - 1)
            y0 = max(0, bbox.y // stride - 1)
            x1 = min(width, (bbox.x + bbox.w) // stride + 2)
            y1 = min(height, (bbox.y + bbox.h) // stride + 2)
            keep[y0:y1, x0:x1] = False

        changed &= keep
        self._last_changed = changed
        motion = self._motion_mask(keep)
        if motion is not None:
            # A cell that is still moving keeps its mark without another OCR
            # pass; cells that stop moving age out after motion_ttl.
            assert self._motion_hits is not None
            self._motion_hits[motion & changed] = self._config.motion_ttl
            keep &= ~motion
        if self._motion_hits is not None:
            np.subtract(
                self._motion_hits,
                1,
                out=self._motion_hits,
                where=self._motion_hits > 0,
            )
        total = int(keep.sum())
        if total == 0:
            return 0.0
        return float(np.count_nonzero(changed & keep)) / total

    def _motion_mask(self, keep: np.ndarray) -> np.ndarray | None:
        """Active motion cells, unless they would blind too much of the frame."""

        hits = self._motion_hits
        if hits is None or hits.shape != keep.shape:
            return None
        motion = hits > 0
        if not motion.any():
            return None
        active = motion & keep
        total = int(np.count_nonzero(keep))
        if total == 0:
            return None
        if int(np.count_nonzero(active)) / total > self._config.max_motion_fraction:
            return None
        return active

    def mark_motion(self) -> None:
        """Treat the last comparison's changed cells as animated.

        The OCR loop calls this only when a capture produced the same
        normalized text as the frame already on screen. Those changed cells are
        therefore a webcam/video/animation (or our own overlay repaint), not new
        slide content, and repeating them must not trigger OCR. Scrolling or a
        real slide change is never marked because its OCR text changes first.
        """

        changed = self._last_changed
        if changed is None or not changed.any():
            return
        if self._motion_hits is None or self._motion_hits.shape != changed.shape:
            self._motion_hits = np.zeros(changed.shape, dtype=np.int16)
        self._motion_hits[changed] = self._config.motion_ttl

    def reset(self) -> None:
        """Forget the previous frame (the next capture counts as a change)."""

        self._previous = None
        self._last_changed = None
        self._motion_hits = None


__all__ = ["SlideChangeDetector"]
