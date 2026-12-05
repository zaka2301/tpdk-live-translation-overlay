"""Render lecture summary Markdown to a clean, Unicode-safe PDF (FR-08).

Uses ``fpdf2`` with Windows/system TrueType fonts when available (so Indonesian,
English, math punctuation like ``—``, and CJK technical terms render cleanly)
and falls back to built-in PDF core fonts in headless environments without
system fonts.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fpdf import FPDF
from PIL import Image

_PAGE_MARGIN_MM = 18.0
_BODY_FONT_SIZE = 10.5
_BODY_LINE_H = 5.4
_CODE_LINE_H = 4.6

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_BLOCKQUOTE_RE = re.compile(r"^>\s?(.*)$")
_FENCE_RE = re.compile(r"^\s*```")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_INLINE_RE = re.compile(
    r"(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\*[^*\n]+\*|_[^_\n]+_)"
)

_FONT_DIRS = (
    Path(r"C:\Windows\Fonts"),
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local" / "share" / "fonts",
)

_SANS_CANDIDATES = (
    ("SegoeUI", ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf")),
    ("Arial", ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")),
    (
        "DejaVuSans",
        (
            "DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf",
            "DejaVuSans-Oblique.ttf",
            "DejaVuSans-BoldOblique.ttf",
        ),
    ),
)

_MONO_CANDIDATES = (
    ("Consolas", ("consola.ttf", "consolab.ttf")),
    ("DejaVuSansMono", ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")),
)

_FALLBACK_CANDIDATES = (
    "seguisym.ttf",
    "malgun.ttf",
)


@dataclass(frozen=True, slots=True)
class SummaryPdfMetadata:
    """Optional header metadata printed above the summary body."""

    session_id: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    duration_ms: int | None = None
    generated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class _TextSpan:
    text: str
    style: str = ""  # "", "B", "I", "BI", "CODE"


def _find_font(filename: str) -> Path | None:
    for directory in _FONT_DIRS:
        if not directory.is_dir():
            continue
        direct = directory / filename
        if direct.is_file():
            return direct
        # Linux distros nest fonts under truetype/<family>/.
        if directory != Path(r"C:\Windows\Fonts"):
            for match in directory.rglob(filename):
                if match.is_file():
                    return match
    return None


def _parse_inline(text: str) -> list[_TextSpan]:
    """Split one Markdown line into bold, italic, code, and plain spans."""

    normalized = _LINK_RE.sub(lambda m: m.group(1), text)
    spans: list[_TextSpan] = []
    pos = 0
    for match in _INLINE_RE.finditer(normalized):
        if match.start() > pos:
            spans.append(_TextSpan(normalized[pos : match.start()]))
        token = match.group(0)
        if token.startswith("`") and token.endswith("`"):
            spans.append(_TextSpan(token[1:-1], "CODE"))
        elif (token.startswith("**") and token.endswith("**")) or (
            token.startswith("__") and token.endswith("__")
        ):
            spans.append(_TextSpan(token[2:-2], "B"))
        elif (token.startswith("*") and token.endswith("*")) or (
            token.startswith("_") and token.endswith("_")
        ):
            spans.append(_TextSpan(token[1:-1], "I"))
        else:  # pragma: no cover - guarded by _INLINE_RE
            spans.append(_TextSpan(token))
        pos = match.end()
    if pos < len(normalized):
        spans.append(_TextSpan(normalized[pos:]))
    return spans or [_TextSpan("")]


def _format_duration(duration_ms: int) -> str:
    total_s = max(0, duration_ms // 1000)
    hours, rem = divmod(total_s, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


class _SummaryPdf(FPDF):
    """Styled A4 document with Unicode font support and page-number footer."""

    def __init__(self, *, footer_label: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self._footer_label = footer_label
        self._unicode = False
        self._sans_family = "helvetica"
        self._mono_family = "courier"
        self.set_margins(_PAGE_MARGIN_MM, _PAGE_MARGIN_MM, _PAGE_MARGIN_MM)
        self.set_auto_page_break(auto=True, margin=_PAGE_MARGIN_MM)
        self.alias_nb_pages()
        self._load_fonts()

    def _load_fonts(self) -> None:
        for family, (regular, bold, italic, bold_italic) in _SANS_CANDIDATES:
            reg_path = _find_font(regular)
            if reg_path is None:
                continue
            try:
                self.add_font(family, "", str(reg_path))
                for style, fname in (("B", bold), ("I", italic), ("BI", bold_italic)):
                    path = _find_font(fname) or reg_path
                    self.add_font(family, style, str(path))
                self._sans_family = family
                self._unicode = True
                break
            except Exception:  # noqa: BLE001 - try next candidate or core fallback
                continue

        if self._unicode:
            for family, (regular, bold) in _MONO_CANDIDATES:
                reg_path = _find_font(regular)
                if reg_path is None:
                    continue
                try:
                    self.add_font(family, "", str(reg_path))
                    bold_path = _find_font(bold) or reg_path
                    self.add_font(family, "B", str(bold_path))
                    self._mono_family = family
                    break
                except Exception:  # noqa: BLE001
                    continue

            fallbacks: list[str] = []
            for fname in _FALLBACK_CANDIDATES:
                path = _find_font(fname)
                if path is None:
                    continue
                name = f"Fallback_{path.stem}"
                try:
                    self.add_font(name, "", str(path))
                    fallbacks.append(name)
                except Exception:  # noqa: BLE001
                    continue
            if fallbacks:
                self.set_fallback_fonts(fallbacks)

    def safe_text(self, text: str) -> str:
        if self._unicode:
            return text
        # Built-in Type1 core fonts only support Latin-1 / WinAnsi.
        return (
            text.replace("—", "-")
            .replace("–", "-")
            .replace("•", "-")
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(self._sans_family, "", 8.5)
        self.set_text_color(120, 128, 138)
        self.cell(0, 6, self.safe_text(self._footer_label), align="L")
        self.set_x(_PAGE_MARGIN_MM)
        self.cell(0, 6, f"{self.page_no()} / {{nb}}", align="R")

    def ensure_space(self, height_mm: float) -> None:
        if self.get_y() + height_mm > self.h - self.b_margin:
            self.add_page()

    def write_spans(
        self,
        spans: list[_TextSpan],
        *,
        size: float = _BODY_FONT_SIZE,
        line_h: float = _BODY_LINE_H,
        color: tuple[int, int, int] = (30, 35, 42),
    ) -> None:
        self.set_text_color(*color)
        for span in spans:
            if span.style == "CODE":
                self.set_font(self._mono_family, "", max(8.5, size - 1.0))
                self.set_text_color(55, 65, 81)
            else:
                self.set_font(self._sans_family, span.style, size)
                self.set_text_color(*color)
            self.write(line_h, self.safe_text(span.text))
        self.ln(line_h)

    def render_header(self, metadata: SummaryPdfMetadata) -> None:
        is_id = (metadata.target_lang or "").strip().lower() == "id"
        title = "Ringkasan Kuliah" if is_id else "Lecture Summary"

        self.set_font(self._sans_family, "B", 18)
        self.set_text_color(17, 24, 39)
        self.cell(0, 9, self.safe_text(title), new_x="LMARGIN", new_y="NEXT")

        parts: list[str] = []
        if metadata.source_lang and metadata.target_lang:
            parts.append(f"{metadata.source_lang.upper()} -> {metadata.target_lang.upper()}")
        if metadata.duration_ms is not None:
            label = "Durasi" if is_id else "Duration"
            parts.append(f"{label}: {_format_duration(metadata.duration_ms)}")
        stamp = metadata.generated_at or datetime.now()
        parts.append(stamp.strftime("%Y-%m-%d %H:%M"))
        if metadata.session_id:
            parts.append(f"Session: {metadata.session_id}")

        if parts:
            self.set_font(self._sans_family, "", 9.0)
            self.set_text_color(100, 116, 139)
            self.cell(0, 5.5, self.safe_text("  |  ".join(parts)), new_x="LMARGIN", new_y="NEXT")

        y = self.get_y() + 2.0
        self.set_draw_color(59, 130, 246)
        self.set_line_width(0.6)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.set_line_width(0.2)
        self.set_y(y + 5.0)

    def render_heading(self, level: int, text: str) -> None:
        sizes = {1: 15.0, 2: 12.5, 3: 11.2, 4: 10.5, 5: 10.5, 6: 10.5}
        size = sizes.get(level, 10.5)
        self.ensure_space(14.0)
        if self.get_y() > _PAGE_MARGIN_MM + 4:
            self.ln(2.8 if level <= 2 else 1.8)
        self.set_font(self._sans_family, "B", size)
        self.set_text_color(15, 23, 42)
        self.multi_cell(0, size * 0.48, self.safe_text(_LINK_RE.sub(r"\1", text)))
        if level == 2:
            y = self.get_y() + 0.8
            self.set_draw_color(203, 213, 225)
            self.line(self.l_margin, y, self.w - self.r_margin, y)
            self.set_y(y + 2.2)
        else:
            self.ln(1.0)

    def render_code_block(self, lines: list[str]) -> None:
        self.ensure_space(10.0)
        self.set_fill_color(241, 245, 249)
        self.set_text_color(30, 41, 59)
        self.set_font(self._mono_family, "", 9.0)
        block = "\n".join(lines) if lines else " "
        self.multi_cell(
            0,
            _CODE_LINE_H,
            self.safe_text(block),
            fill=True,
            padding=2.5,
        )
        self.ln(2.5)

    def render_list_item(self, marker: str, text: str, indent_mm: float) -> None:
        self.ensure_space(8.0)
        item_left = _PAGE_MARGIN_MM + indent_mm
        marker_x = item_left - 5.5
        self.set_font(self._sans_family, "B", _BODY_FONT_SIZE)
        self.set_text_color(59, 130, 246)
        self.set_xy(marker_x, self.get_y())
        self.cell(5.0, _BODY_LINE_H, self.safe_text(marker), align="R")

        self.set_left_margin(item_left)
        self.set_x(item_left)
        try:
            self.write_spans(_parse_inline(text))
        finally:
            self.set_left_margin(_PAGE_MARGIN_MM)
            self.set_x(_PAGE_MARGIN_MM)
        self.ln(1.0)

    def render_blockquote(self, text: str) -> None:
        self.ensure_space(8.0)
        start_y = self.get_y()
        quote_left = _PAGE_MARGIN_MM + 5.0
        self.set_left_margin(quote_left)
        self.set_x(quote_left)
        try:
            self.write_spans(_parse_inline(text), color=(71, 85, 105))
        finally:
            self.set_left_margin(_PAGE_MARGIN_MM)
            self.set_x(_PAGE_MARGIN_MM)
        end_y = self.get_y()
        if end_y > start_y:
            self.set_draw_color(148, 163, 184)
            self.set_line_width(0.8)
            self.line(_PAGE_MARGIN_MM + 1.5, start_y + 0.5, _PAGE_MARGIN_MM + 1.5, end_y - 0.5)
            self.set_line_width(0.2)
        self.ln(1.5)


def render_summary_pdf(
    markdown: str,
    *,
    metadata: SummaryPdfMetadata | None = None,
    slide_images: Sequence[Path] = (),
) -> bytes:
    """Render summary ``markdown`` and optional slide images into PDF bytes."""

    meta = metadata or SummaryPdfMetadata()
    pdf = _SummaryPdf(footer_label="TPdK Live Translation Overlay")
    pdf.add_page()
    pdf.render_header(meta)

    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_code = False
    code_lines: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        text = " ".join(part.strip() for part in paragraph_lines if part.strip())
        paragraph_lines.clear()
        if not text:
            return
        pdf.ensure_space(8.0)
        pdf.write_spans(_parse_inline(text))
        pdf.ln(2.0)

    for raw in lines:
        if in_code:
            if _FENCE_RE.match(raw):
                pdf.render_code_block(code_lines)
                code_lines = []
                in_code = False
            else:
                code_lines.append(raw)
            continue

        if _FENCE_RE.match(raw):
            flush_paragraph()
            in_code = True
            code_lines = []
            continue

        if not raw.strip():
            flush_paragraph()
            continue

        if _HR_RE.match(raw):
            flush_paragraph()
            pdf.ensure_space(6.0)
            y = pdf.get_y() + 2.0
            pdf.set_draw_color(203, 213, 225)
            pdf.line(_PAGE_MARGIN_MM, y, pdf.w - _PAGE_MARGIN_MM, y)
            pdf.set_y(y + 4.0)
            continue

        heading_match = _HEADING_RE.match(raw)
        if heading_match:
            flush_paragraph()
            level = len(heading_match.group(1))
            pdf.render_heading(level, heading_match.group(2).strip())
            continue

        bullet_match = _BULLET_RE.match(raw)
        if bullet_match:
            flush_paragraph()
            nesting = min(3, len(bullet_match.group(1).replace("\t", "  ")) // 2)
            marker = "•" if pdf._unicode else "-"
            pdf.render_list_item(
                marker,
                bullet_match.group(2).strip(),
                indent_mm=6.0 + nesting * 5.0,
            )
            continue

        ordered_match = _ORDERED_RE.match(raw)
        if ordered_match:
            flush_paragraph()
            nesting = min(3, len(ordered_match.group(1).replace("\t", "  ")) // 2)
            pdf.render_list_item(
                f"{ordered_match.group(2)}.",
                ordered_match.group(3).strip(),
                indent_mm=7.5 + nesting * 5.0,
            )
            continue

        quote_match = _BLOCKQUOTE_RE.match(raw)
        if quote_match:
            flush_paragraph()
            pdf.render_blockquote(quote_match.group(1).strip())
            continue

        paragraph_lines.append(raw)

    if in_code:
        pdf.render_code_block(code_lines)
    flush_paragraph()

    if slide_images:
        pdf.add_page()
        title = (
            "Cuplikan Slide"
            if (meta.target_lang or "").strip().lower() == "id"
            else "Captured Slides"
        )
        pdf.render_heading(1, title)
        for index, image_path in enumerate(slide_images, start=1):
            if index > 1:
                pdf.add_page()
            pdf.render_heading(2, f"Slide {index}")
            with Image.open(image_path) as image:
                image_width, image_height = image.size
            available_width = pdf.w - pdf.l_margin - pdf.r_margin
            available_height = pdf.h - pdf.b_margin - pdf.get_y()
            scale = min(
                available_width / image_width,
                available_height / image_height,
            )
            pdf.image(
                str(image_path),
                x=pdf.l_margin,
                y=pdf.get_y(),
                w=image_width * scale,
                h=image_height * scale,
            )

    return bytes(pdf.output())


def write_summary_pdf(
    path: Path,
    markdown: str,
    *,
    metadata: SummaryPdfMetadata | None = None,
    slide_images: Sequence[Path] = (),
) -> Path:
    """Atomically write rendered summary PDF bytes to ``path``."""

    data = render_summary_pdf(
        markdown, metadata=metadata, slide_images=slide_images
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pdf.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return path


__all__ = [
    "SummaryPdfMetadata",
    "render_summary_pdf",
    "write_summary_pdf",
]
