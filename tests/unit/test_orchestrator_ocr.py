"""OCR loop: overlays and webcams must not re-OCR a static slide."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from tpdk_overlay.config import load_config
from tpdk_overlay.contracts import BBox, OcrFrameEvent, ScreenRegion, SettingsPatch
from tpdk_overlay.pipeline.orchestrator import Orchestrator, SessionSettings
from tpdk_overlay.ports import OcrLine
from tpdk_overlay.screen.change import SlideChangeDetector

REGION = ScreenRegion(left=0, top=0, width=160, height=90, monitor=1)
WEBCAM = (58, 86, 100, 156)  # y0, y1, x0, x1


class _Frames:
    """Mutable screen state: the slide under our overlay, and the composed grab."""

    def __init__(self, slide: np.ndarray) -> None:
        self.slide = slide
        self.composed = _composed(slide)

    def set_slide(self, slide: np.ndarray) -> None:
        self.slide = slide
        self.composed = _composed(slide)


class _Screen:
    def __init__(self, frames: _Frames) -> None:
        self._frames = frames

    def capture(self, region: ScreenRegion) -> np.ndarray:
        return self._frames.composed.copy()


class _Ocr:
    def __init__(self, text: str = "Heading") -> None:
        self.text = text
        self.calls = 0

    def recognize(self, image: np.ndarray) -> list[OcrLine]:
        self.calls += 1
        return [
            OcrLine(
                text=self.text,
                bbox=BBox(x=10, y=10, w=120, h=24),
                confidence=0.95,
            )
        ]


class _Translator:
    def translate(
        self, texts: list[str], *, source_lang: str, target_lang: str
    ) -> list[str]:
        return [f"[{target_lang}] {text}" for text in texts]


def _slide(webcam: int | None = None) -> np.ndarray:
    image = np.full((90, 160, 3), 255, dtype=np.uint8)
    image[10:34, 10:130] = 30  # the slide's own text
    if webcam is not None:
        y0, y1, x0, x1 = WEBCAM
        image[y0:y1, x0:x1] = webcam
    return image


def _composed(slide: np.ndarray) -> np.ndarray:
    image = slide.copy()
    # The painted panel is larger than the source box, exactly as the overlay
    # grows a translation, so masking only block boxes cannot hide it.
    image[6:44, 6:152] = 10
    return image


def _setup() -> tuple[Any, ...]:
    base = load_config()
    config = base.model_copy(
        update={"screen": base.screen.model_copy(update={"recording_mode": True})}
    )
    frames = _Frames(_slide())
    detector = SlideChangeDetector(config.screen)
    ocr = _Ocr()
    ports = SimpleNamespace(
        screen_source=_Screen(frames),
        ocr_engine=ocr,
        translator=_Translator(),
        change_detector=detector,
        block_grouper=None,
    )
    published: list[Any] = []
    saved_images: list[tuple[int, np.ndarray]] = []
    orchestrator = Orchestrator(config)
    orchestrator._settings = SessionSettings(
        source_lang="en",
        target_lang="id",
        checkpoint_interval_s=60,
        region=REGION,
    )
    orchestrator._session = SimpleNamespace(
        session_id="session",
        append_slide=lambda event, image: saved_images.append((event.frame_id, image.copy())),
        set_languages=lambda source, target: None,
    )
    orchestrator._ports = ports
    orchestrator._publish = published.append
    orchestrator._capture_with_overlay_hidden = (
        lambda region, ports: frames.slide.copy()
    )
    return orchestrator, ports, published, ocr, frames, saved_images


def _frames(published: list[Any]) -> list[OcrFrameEvent]:
    return [event for event in published if isinstance(event, OcrFrameEvent)]


def test_static_slide_with_a_visible_overlay_ocrs_once() -> None:
    """Regression: composed-vs-clean scored the overlay as a change forever."""

    orchestrator, ports, published, ocr, frames, saved_images = _setup()

    orchestrator._run_ocr_pass(REGION, ports)
    orchestrator._run_ocr_pass(REGION, ports)

    assert ocr.calls == 1, "a static slide must not be OCRed again"
    assert [event.blocks[0].translation for event in _frames(published)] == [
        "[id] Heading"
    ]
    assert len(saved_images) == 1
    assert np.array_equal(saved_images[0][1], frames.slide)


def test_webcam_motion_stops_triggering_ocr() -> None:
    """Cells that move while OCR text is unchanged are treated as motion."""

    orchestrator, ports, published, ocr, frames, _saved_images = _setup()

    orchestrator._run_ocr_pass(REGION, ports)

    # The webcam moves: this pass still OCRs, sees the same text, and teaches
    # the detector where the animation is.
    frames.set_slide(_slide(200))
    orchestrator._run_ocr_pass(REGION, ports)
    assert ocr.calls == 2
    assert len(_frames(published)) == 1

    # The webcam moves again; the marked cells are masked, so no OCR pass.
    frames.set_slide(_slide(90))
    orchestrator._run_ocr_pass(REGION, ports)
    assert ocr.calls == 2

    # A real slide change outside the webcam still gets through.
    changed = _slide(90)
    changed[50:70, 10:90] = 30
    ocr.text = "New heading"
    frames.set_slide(changed)
    orchestrator._run_ocr_pass(REGION, ports)
    assert ocr.calls == 3
    assert len(_frames(published)) == 2


def test_language_switch_repaints_a_static_slide() -> None:
    orchestrator, ports, published, ocr, _frames_state, _saved_images = _setup()

    orchestrator._run_ocr_pass(REGION, ports)
    orchestrator._run_ocr_pass(REGION, ports)
    assert ocr.calls == 1

    orchestrator.update_settings(SettingsPatch(target_lang="en"))
    orchestrator._run_ocr_pass(REGION, ports)

    assert ocr.calls == 2
    assert _frames(published)[-1].blocks[0].translation == "[en] Heading"


def test_manual_recapture_bypasses_both_gates() -> None:
    orchestrator, ports, published, ocr, _frames_state, _saved_images = _setup()

    orchestrator._run_ocr_pass(REGION, ports)
    orchestrator._run_ocr_pass(REGION, ports)
    assert ocr.calls == 1

    # The user presses Re-OCR even though pixels and text are unchanged.
    orchestrator._ocr_recapture.set()
    orchestrator._run_ocr_pass(REGION, ports)

    assert ocr.calls == 2
    assert len(_frames(published)) == 2
