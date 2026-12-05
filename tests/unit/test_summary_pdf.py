"""Unit tests for the final summary Markdown-to-PDF renderer."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from tpdk_overlay.contracts import OcrFrameEvent, ScreenRegion
from tpdk_overlay.pipeline.session import SessionStore
from tpdk_overlay.summarize.pdf import (
    SummaryPdfMetadata,
    render_summary_pdf,
    write_summary_pdf,
)

SAMPLE_MARKDOWN = """\
## Ringkasan
Kuliah ini membahas **gradient descent** dan penjadwalan *learning rate* pada pelatihan model.
Nilai langkah `eta < 0.1` membantu stabilitas saat fungsi loss tidak konveks.

## Poin Penting
- **Gradient descent** — memperbarui parameter ke arah berlawanan gradien.
- Penjadwalan:
  - *Step decay* menurunkan learning rate tiap beberapa epoch.
  - *Cosine annealing* mengikuti kurva kosinus halus.
1. Mulai dengan `warmup` singkat.
2. Pantau `validation loss` untuk mendeteksi overfitting.

> Catatan dosen: cek apakah grafik konvergensi stabil.

```python
theta = theta - eta * grad
```

---

## Istilah Teknis
- **Learning rate** — ukuran langkah pembaruan parameter.
- **Overfitting** — model terlalu menghafal data latih.

## Pertanyaan
- Bandingkan [dokumentasi jadwal](https://example.com) untuk dua seed berbeda.
"""


def test_render_summary_pdf_produces_valid_pdf_bytes() -> None:
    data = render_summary_pdf(
        SAMPLE_MARKDOWN,
        metadata=SummaryPdfMetadata(
            session_id="20261204-130000-abcdef",
            source_lang="en",
            target_lang="id",
            duration_ms=125_000,
            generated_at=datetime(2026, 12, 4, 13, 30),
        ),
    )
    assert data.startswith(b"%PDF-")
    assert b"%%EOF" in data[-64:]
    assert len(data) > 1000


def test_render_summary_pdf_handles_unicode_and_core_font_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unicode_md = "## Overview\n- **勾配降下法** — `θ ← θ - η∇L(θ)` with α ≤ β.\n"

    data_system = render_summary_pdf(
        unicode_md,
        metadata=SummaryPdfMetadata(source_lang="ja", target_lang="en", duration_ms=5_000),
    )
    assert data_system.startswith(b"%PDF-")

    # Force core Type1 fallback (no system TrueType fonts found).
    monkeypatch.setattr("tpdk_overlay.summarize.pdf._find_font", lambda _name: None)
    data_fallback = render_summary_pdf(
        unicode_md,
        metadata=SummaryPdfMetadata(source_lang="ja", target_lang="en", duration_ms=5_000),
    )
    assert data_fallback.startswith(b"%PDF-")
    assert b"%%EOF" in data_fallback[-64:]


def test_write_summary_pdf_is_atomic(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "summary_final.pdf"
    written = write_summary_pdf(target, "## Topik\n- Poin satu\n")

    assert written == target
    assert target.is_file()
    assert target.read_bytes().startswith(b"%PDF-")
    assert not target.with_suffix(".pdf.tmp").exists()


def test_session_store_writes_both_markdown_and_pdf_final(tmp_path: Path) -> None:
    store = SessionStore(
        tmp_path,
        source_lang="en",
        target_lang="id",
        checkpoint_interval_s=300,
        config_snapshot={},
        started_at_ms=1_700_000_000_000,
    )
    md_path = store.write_final("## Ringkasan\nIsi ringkasan kuliah.\n")
    store.append_slide(
        OcrFrameEvent(
            session_id=store.session_id,
            frame_id=1,
            region=ScreenRegion(left=0, top=0, width=64, height=32, monitor=1),
            t_capture_ms=1_000,
        ),
        np.full((32, 64, 3), 255, dtype=np.uint8),
    )
    pdf_path = store.write_final_pdf("## Ringkasan\nIsi ringkasan kuliah.\n", duration_ms=42_000)

    assert md_path == store.dir / "summary_final.md"
    assert pdf_path == store.dir / "summary_final.pdf"
    assert md_path.read_text(encoding="utf-8").startswith("## Ringkasan")
    assert (store.dir / "slide_images" / "slide_0000000001.jpg").is_file()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"/Subtype /Image" in pdf_bytes
