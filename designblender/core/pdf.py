# SPDX-License-Identifier: Apache-2.0
"""Minimal PDF 1.4 vector writer (numpy and standard library only).

Coordinates on a PDFPage are in PDF points (1 pt = 1/72 inch), origin at the
bottom-left corner, +X right, +Y up. Helper constants convert meters and mm
exactly to points.
"""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

PT_PER_INCH = 72.0
PT_PER_METER = PT_PER_INCH / 0.0254  # 2834.6456692913384
PT_PER_MM = PT_PER_METER / 1000.0
PT_PER_CM = PT_PER_METER / 100.0

# PDF 1.4 coordinate space limit (200 inches = 14400 pt = 5.08 m).
MAX_PAGE_PT = 14400.0

# WinAnsi (cp1252) undefined slots that cannot be encoded in standard Type1 fonts.
_WINANSI_UNDEFINED = {0x81, 0x8D, 0x8F, 0x90, 0x9D}

# Standard Adobe Helvetica character widths (in 1/1000 em) for ASCII 32..126.
_HELVETICA_ASCII = (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,  # 32..47
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,  # 48..63
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,  # 64..79
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,  # 80..95
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,  # 96..111
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,        # 112..126
)

_HELVETICA_BOLD_ASCII = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,
    975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
    333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
    611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
)

# Common WinAnsi non-ASCII widths (1/1000 em) for Helvetica.
_WINANSI_EXTRA_WIDTHS = {
    0x80: 556, 0x85: 1000, 0x91: 222, 0x92: 222, 0x93: 333, 0x94: 333,
    0x95: 350, 0x96: 556, 0x97: 1000, 0xA0: 278, 0xB0: 400, 0xB7: 278,
    0xD7: 584, 0xDF: 611, 0xE6: 889, 0xC6: 1000, 0xF8: 611, 0xD8: 778,
}

# Circle Bezier constant: (4/3) * tan(pi/8).
_CIRCLE_K = (4.0 / 3.0) * math.tan(math.pi / 8.0)

TextOutlinesFn = Callable[[str, float, bool], Optional[tuple[float, list[list[np.ndarray]]]]]


def fmt(value: float) -> str:
    """Format a PDF float cleanly without trailing zeros or '-0'."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite PDF coordinate: {value!r}")
    if abs(val) < 1e-9:
        return "0"
    text = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def can_encode_winansi(text: str) -> bool:
    """True when `text` fits cleanly in standard PDF WinAnsiEncoding."""
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\t",):
            return False
    try:
        raw = text.replace("\t", " ").encode("cp1252")
    except UnicodeEncodeError:
        return False
    return not any(b in _WINANSI_UNDEFINED for b in raw)


def encode_winansi(text: str) -> tuple[bytes, bool]:
    """Encode `text` to WinAnsi bytes, returning `(bytes, had_replacements)`."""
    clean = text.replace("\t", " ")
    if can_encode_winansi(clean):
        return clean.encode("cp1252"), False
    out = bytearray()
    replaced = False
    for ch in clean:
        if ord(ch) < 32:
            out.append(0x20)
            replaced = True
            continue
        try:
            raw = ch.encode("cp1252")
            if raw[0] not in _WINANSI_UNDEFINED:
                out.extend(raw)
                continue
        except UnicodeEncodeError:
            pass
        # Try stripping combining marks (NFKD) before falling back to '?'.
        decomposed = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        if decomposed and can_encode_winansi(decomposed):
            out.extend(decomposed.encode("cp1252"))
            replaced = True
        else:
            out.append(ord("?"))
            replaced = True
    return bytes(out), replaced


def escape_pdf_bytes(raw: bytes) -> str:
    """Format raw bytes as a 7-bit-safe PDF literal string `(...)`."""
    parts = ["("]
    for b in raw:
        if b == 0x5C:  # backslash
            parts.append("\\\\")
        elif b == 0x28:  # (
            parts.append("\\(")
        elif b == 0x29:  # )
            parts.append("\\)")
        elif 0x20 <= b <= 0x7E:
            parts.append(chr(b))
        else:
            parts.append(f"\\{b:03o}")
    parts.append(")")
    return "".join(parts)


def escape_pdf_string(text: str) -> tuple[str, bool]:
    """Format `text` as a WinAnsi PDF string literal and report if chars were replaced."""
    raw, replaced = encode_winansi(text)
    return escape_pdf_bytes(raw), replaced


def text_width_pt(text: str, size_pt: float, bold: bool = False,
                  text_outlines: Optional[TextOutlinesFn] = None) -> float:
    """Estimated advance width of `text` in PDF points."""
    if not text:
        return 0.0
    if not can_encode_winansi(text) and text_outlines is not None:
        result = text_outlines(text, size_pt, bold)
        if result is not None and result[0] > 0:
            return float(result[0])
    table = _HELVETICA_BOLD_ASCII if bold else _HELVETICA_ASCII
    total = 0.0
    for ch in text:
        code = ord(ch)
        if 32 <= code <= 126:
            total += table[code - 32]
            continue
        try:
            b = ch.encode("cp1252")[0]
            if b in _WINANSI_EXTRA_WIDTHS:
                total += _WINANSI_EXTRA_WIDTHS[b] * (1.05 if bold else 1.0)
                continue
        except UnicodeEncodeError:
            pass
        # Decompose accented Latin letters to base character width, or wide CJK estimate.
        base = unicodedata.normalize("NFKD", ch)
        if base and 32 <= ord(base[0]) <= 126:
            total += table[ord(base[0]) - 32]
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            total += 1000.0
        else:
            total += 556.0
    return total * (size_pt / 1000.0)


def wrap_text(text: str, width_pt: float, size_pt: float, *, bold: bool = False,
              text_outlines: Optional[TextOutlinesFn] = None) -> list[str]:
    """Wrap text to a measured width, splitting long words when needed."""
    lines = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}" if line else word
            if text_width_pt(candidate, size_pt, bold, text_outlines) <= width_pt:
                line = candidate
                continue
            if line:
                lines.append(line)
            line = ""
            for ch in word:
                if line and text_width_pt(line + ch, size_pt, bold, text_outlines) > width_pt:
                    lines.append(line)
                    line = ""
                line += ch
        lines.append(line)
    return lines


@dataclass
class PDFPage:
    """One page of vector graphics and text in PDF points."""

    width_pt: float
    height_pt: float
    doc: "PDFDocument"
    _ops: list[str] = field(default_factory=list)

    def _emit(self, op: str) -> None:
        self._ops.append(op)

    def save(self) -> None:
        self._emit("q")

    def restore(self) -> None:
        self._emit("Q")

    def clip_rect(self, x: float, y: float, w: float, h: float) -> None:
        self._emit(f"{fmt(x)} {fmt(y)} {fmt(w)} {fmt(h)} re W n")

    def set_stroke_color(self, r: float, g: float, b: float) -> None:
        self._emit(f"{fmt(r)} {fmt(g)} {fmt(b)} RG")

    def set_fill_color(self, r: float, g: float, b: float) -> None:
        self._emit(f"{fmt(r)} {fmt(g)} {fmt(b)} rg")

    def set_line_width(self, width_pt: float) -> None:
        self._emit(f"{fmt(width_pt)} w")

    def set_line_cap(self, cap: int) -> None:
        self._emit(f"{int(cap)} J")

    def set_line_join(self, join: int) -> None:
        self._emit(f"{int(join)} j")

    def set_dash(self, pattern: tuple[float, ...] = (), phase: float = 0.0) -> None:
        if not pattern:
            self._emit("[] 0 d")
        else:
            items = " ".join(fmt(v) for v in pattern)
            self._emit(f"[{items}] {fmt(phase)} d")

    def move_to(self, x: float, y: float) -> None:
        self._emit(f"{fmt(x)} {fmt(y)} m")

    def line_to(self, x: float, y: float) -> None:
        self._emit(f"{fmt(x)} {fmt(y)} l")

    def curve_to(self, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> None:
        self._emit(f"{fmt(x1)} {fmt(y1)} {fmt(x2)} {fmt(y2)} {fmt(x3)} {fmt(y3)} c")

    def close_path(self) -> None:
        self._emit("h")

    def rect(self, x: float, y: float, w: float, h: float) -> None:
        self._emit(f"{fmt(x)} {fmt(y)} {fmt(w)} {fmt(h)} re")

    def stroke(self) -> None:
        self._emit("S")

    def fill(self, even_odd: bool = False) -> None:
        self._emit("f*" if even_odd else "f")

    def fill_stroke(self, even_odd: bool = False) -> None:
        self._emit("B*" if even_odd else "B")

    def draw_line(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.move_to(x0, y0)
        self.line_to(x1, y1)
        self.stroke()

    def draw_rect(self, x: float, y: float, w: float, h: float,
                  stroke: bool = True, fill: bool = False) -> None:
        self.rect(x, y, w, h)
        if fill and stroke:
            self.fill_stroke()
        elif fill:
            self.fill()
        elif stroke:
            self.stroke()

    def draw_polyline(self, points, closed: bool = False,
                      stroke: bool = True, fill: bool = False) -> None:
        pts = np.asarray(points, dtype=float)
        if len(pts) < 2:
            return
        self.move_to(pts[0, 0], pts[0, 1])
        for p in pts[1:]:
            self.line_to(p[0], p[1])
        if closed:
            self.close_path()
        if fill and stroke:
            self.fill_stroke()
        elif fill:
            self.fill()
        elif stroke:
            self.stroke()

    def draw_curves(self, shape, closed: bool = False,
                    stroke: bool = True, fill: bool = False, even_odd: bool = False) -> None:
        """Draw a connected list of 2-point lines and 4-point cubic Beziers."""
        if not shape:
            return
        for i, seg in enumerate(shape):
            c = np.asarray(seg, dtype=float)
            if i == 0:
                self.move_to(c[0, 0], c[0, 1])
            elif np.hypot(*(c[0] - prev_end)) > 1e-4:
                self.move_to(c[0, 0], c[0, 1])
            if len(c) == 2:
                self.line_to(c[1, 0], c[1, 1])
            elif len(c) == 4:
                self.curve_to(c[1, 0], c[1, 1], c[2, 0], c[2, 1], c[3, 0], c[3, 1])
            else:
                raise ValueError(f"Expected 2 or 4 curve points, got {len(c)}")
            prev_end = c[-1]
        if closed:
            self.close_path()
        if fill and stroke:
            self.fill_stroke(even_odd=even_odd)
        elif fill:
            self.fill(even_odd=even_odd)
        elif stroke:
            self.stroke()

    def draw_circle(self, cx: float, cy: float, r: float,
                    stroke: bool = True, fill: bool = False) -> None:
        if r <= 0:
            return
        k = _CIRCLE_K * r
        self.move_to(cx + r, cy)
        self.curve_to(cx + r, cy + k, cx + k, cy + r, cx, cy + r)
        self.curve_to(cx - k, cy + r, cx - r, cy + k, cx - r, cy)
        self.curve_to(cx - r, cy - k, cx - k, cy - r, cx, cy - r)
        self.curve_to(cx + k, cy - r, cx + r, cy - k, cx + r, cy)
        self.close_path()
        if fill and stroke:
            self.fill_stroke()
        elif fill:
            self.fill()
        elif stroke:
            self.stroke()

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        size_pt: float,
        *,
        bold: bool = False,
        italic: bool = False,
        align: str = "left",
        baseline: str = "alphabetic",
        angle: float = 0.0,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        text_outlines: Optional[TextOutlinesFn] = None,
    ) -> None:
        """Draw text using standard Helvetica (WinAnsi) or vector outline fallback."""
        if not text:
            return
        provider = text_outlines if text_outlines is not None else self.doc.text_outlines
        use_outlines = (not can_encode_winansi(text)) and provider is not None
        outlines = provider(text, size_pt, bold) if use_outlines else None

        if outlines is not None and outlines[1]:
            adv_w, contours = outlines
            dx = -adv_w * (0.5 if align == "center" else 1.0 if align == "right" else 0.0)
            dy = (
                -size_pt * 0.32 if baseline == "middle"
                else -size_pt * 0.72 if baseline == "top"
                else 0.0
            )
            ca, sa = math.cos(angle), math.sin(angle)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=float)
            shift = np.array([x, y], dtype=float)
            offset = np.array([dx, dy], dtype=float)
            self.save()
            self.set_fill_color(*color)
            has_path = False
            for contour in contours:
                if not contour:
                    continue
                for i, seg in enumerate(contour):
                    c = (np.asarray(seg, dtype=float) + offset) @ rot.T + shift
                    if i == 0:
                        self.move_to(c[0, 0], c[0, 1])
                    if len(c) == 2:
                        self.line_to(c[1, 0], c[1, 1])
                    else:
                        self.curve_to(c[1, 0], c[1, 1], c[2, 0], c[2, 1], c[3, 0], c[3, 1])
                self.close_path()
                has_path = True
            if has_path:
                self.fill(even_odd=True)
            self.restore()
            return

        literal, replaced = escape_pdf_string(text)
        if replaced:
            self.doc.record_font_fallback(text)

        width = text_width_pt(text, size_pt, bold=bold)
        dx = -width * (0.5 if align == "center" else 1.0 if align == "right" else 0.0)
        dy = (
            -size_pt * 0.32 if baseline == "middle"
            else -size_pt * 0.72 if baseline == "top"
            else 0.0
        )
        font_name = "/F2" if bold else ("/F3" if italic else "/F1")
        ca, sa = math.cos(angle), math.sin(angle)
        tx = x + ca * dx - sa * dy
        ty = y + sa * dx + ca * dy
        self.save()
        self.set_fill_color(*color)
        self._emit("BT")
        self._emit(f"{font_name} {fmt(size_pt)} Tf")
        if abs(angle) < 1e-9:
            self._emit(f"1 0 0 1 {fmt(tx)} {fmt(ty)} Tm")
        else:
            self._emit(f"{fmt(ca)} {fmt(sa)} {fmt(-sa)} {fmt(ca)} {fmt(tx)} {fmt(ty)} Tm")
        self._emit(f"{literal} Tj")
        self._emit("ET")
        self.restore()

    def stream_bytes(self) -> bytes:
        return ("\n".join(self._ops) + "\n").encode("ascii")


class PDFDocument:
    """In-memory PDF 1.4 document serialized with valid xref offsets."""

    def __init__(
        self,
        title: str = "Pattern",
        *,
        creator: str = "DesignBlender",
        text_outlines: Optional[TextOutlinesFn] = None,
    ):
        self.title = title
        self.creator = creator
        self.text_outlines = text_outlines
        self.pages: list[PDFPage] = []
        self.warnings: list[str] = []
        self._warned_texts: set[str] = set()

    def record_font_fallback(self, text: str) -> None:
        if text in self._warned_texts:
            return
        self._warned_texts.add(text)
        self.warnings.append(
            f"Some characters in '{text}' are not in standard PDF fonts and were replaced"
        )

    def add_page(self, width_pt: float, height_pt: float) -> PDFPage:
        if not (math.isfinite(width_pt) and math.isfinite(height_pt) and width_pt > 0 and height_pt > 0):
            raise ValueError("PDF page dimensions must be positive and finite")
        if width_pt > MAX_PAGE_PT or height_pt > MAX_PAGE_PT:
            raise ValueError(
                f"PDF page size ({width_pt:.1f} x {height_pt:.1f} pt) exceeds PDF 1.4 limit ({MAX_PAGE_PT:.0f} pt)"
            )
        page = PDFPage(float(width_pt), float(height_pt), self)
        self.pages.append(page)
        return page

    def to_bytes(self, compress: bool = True) -> bytes:
        if not self.pages:
            raise ValueError("Cannot write a PDF with no pages")

        # Fixed object IDs:
        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold,
        # 5: F3 Helvetica-Oblique, 6: Info dict.
        # Pages start at 7: (stream_id, page_id) pairs.
        page_entries: list[tuple[int, int, PDFPage]] = []
        next_id = 7
        for page in self.pages:
            stream_id = next_id
            page_id = next_id + 1
            next_id += 2
            page_entries.append((stream_id, page_id, page))

        kids = " ".join(f"{pid} 0 R" for _, pid, _ in page_entries)
        # Metadata strings use PDFDocEncoding or UTF-16, not a font's WinAnsi encoding.
        def metadata(text):
            if text.isascii():
                return escape_pdf_bytes(text.encode("ascii"))
            return "<" + (b"\xfe\xff" + text.encode("utf-16-be")).hex() + ">"

        title_lit = metadata(self.title)
        creator_lit = metadata(self.creator)

        objects: dict[int, bytes] = {
            1: b"<< /Type /Catalog /Pages 2 0 R >>",
            2: f"<< /Type /Pages /Kids [{kids}] /Count {len(page_entries)} >>".encode("ascii"),
            3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
            5: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
            6: f"<< /Title {title_lit} /Creator {creator_lit} >>".encode("ascii"),
        }

        for stream_id, page_id, page in page_entries:
            raw = page.stream_bytes()
            if compress:
                payload = zlib.compress(raw, level=6)
                stream_obj = (
                    f"<< /Length {len(payload)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                    + payload
                    + b"\nendstream"
                )
            else:
                stream_obj = (
                    f"<< /Length {len(raw)} >>\nstream\n".encode("ascii")
                    + raw
                    + b"\nendstream"
                )
            objects[stream_id] = stream_obj
            objects[page_id] = (
                f"<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 {fmt(page.width_pt)} {fmt(page.height_pt)}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
                f"/Contents {stream_id} 0 R >>"
            ).encode("ascii")

        out = bytearray()
        out.extend(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: dict[int, int] = {}
        for obj_id in range(1, next_id):
            offsets[obj_id] = len(out)
            out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
            out.extend(objects[obj_id])
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {next_id}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for obj_id in range(1, next_id):
            out.extend(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))

        out.extend(
            f"trailer\n<< /Size {next_id} /Root 1 0 R /Info 6 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def validate_pdf(data: bytes) -> dict:
    """Parse and verify PDF header, xref offsets, page boxes, fonts, and streams."""
    if not data.startswith(b"%PDF-1."):
        raise ValueError("Missing PDF header")
    if not data.rstrip().endswith(b"%%EOF"):
        raise ValueError("Missing %%EOF marker")

    m = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data)
    if not m:
        raise ValueError("Missing startxref")
    xref_pos = int(m.group(1))
    if not (0 < xref_pos < len(data)):
        raise ValueError("startxref offset out of bounds")
    if not data[xref_pos:].startswith(b"xref"):
        raise ValueError("startxref does not point to xref table")

    trailer_pos = data.find(b"trailer", xref_pos)
    if trailer_pos < 0:
        raise ValueError("Missing trailer dictionary")
    xref_lines = data[xref_pos:trailer_pos].decode("ascii").splitlines()
    if len(xref_lines) < 3 or xref_lines[0].strip() != "xref":
        raise ValueError("Malformed xref header")
    start_num, count = map(int, xref_lines[1].split())
    if start_num != 0 or len(xref_lines) - 2 != count:
        raise ValueError("xref entry count mismatch")

    offsets: dict[int, int] = {}
    for idx in range(count):
        line = xref_lines[2 + idx]
        parts = line.split()
        if len(parts) != 3 or len(parts[0]) != 10 or len(parts[1]) != 5:
            raise ValueError(f"Malformed xref entry {idx}: {line!r}")
        offset, gen, status = int(parts[0]), int(parts[1]), parts[2]
        if idx == 0:
            if status != "f" or gen != 65535:
                raise ValueError("Object 0 must be free head with generation 65535")
        elif status == "n":
            prefix = f"{idx} 0 obj".encode("ascii")
            if not data[offset:offset + len(prefix)] == prefix:
                raise ValueError(f"xref offset for object {idx} does not point to '{idx} 0 obj'")
            offsets[idx] = offset

    def obj_body(obj_id: int) -> bytes:
        pos = offsets[obj_id]
        start = data.index(b"obj", pos) + 3
        end = min((p for p in offsets.values() if p > pos), default=xref_pos)
        body = data[start:end].rstrip()
        if not body.endswith(b"endobj"):
            raise ValueError(f"Object {obj_id} missing endobj")
        return body[:-6].strip()

    trailer_text = data[trailer_pos:m.start()].decode("ascii")
    size_m = re.search(r"/Size\s+(\d+)", trailer_text)
    root_m = re.search(r"/Root\s+(\d+)\s+0\s+R", trailer_text)
    if not size_m or int(size_m.group(1)) != count or not root_m:
        raise ValueError("Invalid trailer /Size or /Root")

    catalog = obj_body(int(root_m.group(1))).decode("ascii")
    pages_m = re.search(r"/Pages\s+(\d+)\s+0\s+R", catalog)
    if "/Type /Catalog" not in catalog or not pages_m:
        raise ValueError("Invalid /Catalog")

    pages_obj = obj_body(int(pages_m.group(1))).decode("ascii")
    count_m = re.search(r"/Count\s+(\d+)", pages_obj)
    kids_m = re.search(r"/Kids\s*\[([^\]]*)\]", pages_obj)
    if not count_m or not kids_m:
        raise ValueError("Invalid /Pages")
    kid_ids = [int(x) for x in re.findall(r"(\d+)\s+0\s+R", kids_m.group(1))]
    if len(kid_ids) != int(count_m.group(1)):
        raise ValueError("/Pages /Count does not match /Kids")

    media_boxes: list[tuple[float, float, float, float]] = []
    fonts: set[str] = set()
    streams: list[str] = []
    for pid in kid_ids:
        page_text = obj_body(pid).decode("ascii")
        mb_m = re.search(
            r"/MediaBox\s*\[\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\]",
            page_text,
        )
        if not mb_m:
            raise ValueError(f"Page {pid} missing /MediaBox")
        box = tuple(float(mb_m.group(i)) for i in range(1, 5))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Page {pid} invalid /MediaBox {box}")
        media_boxes.append(box)
        for fid in re.findall(r"/F\d+\s+(\d+)\s+0\s+R", page_text):
            font_text = obj_body(int(fid)).decode("ascii")
            bf = re.search(r"/BaseFont\s+/(\S+)", font_text)
            if not bf:
                raise ValueError(f"Font {fid} missing /BaseFont")
            fonts.add(bf.group(1))
        cont_m = re.search(r"/Contents\s+(\d+)\s+0\s+R", page_text)
        if not cont_m:
            raise ValueError(f"Page {pid} missing /Contents")
        raw_obj = obj_body(int(cont_m.group(1)))
        len_m = re.search(rb"/Length\s+(\d+)", raw_obj)
        s_start = raw_obj.index(b"stream\n") + len(b"stream\n")
        s_end = raw_obj.rindex(b"\nendstream")
        payload = raw_obj[s_start:s_end]
        if not len_m or int(len_m.group(1)) != len(payload):
            raise ValueError(f"Stream {cont_m.group(1)} /Length mismatch")
        if b"/FlateDecode" in raw_obj[:s_start]:
            decoded = zlib.decompress(payload).decode("ascii")
        else:
            decoded = payload.decode("ascii")
        streams.append(decoded)

    return {
        "page_count": len(kid_ids),
        "media_boxes": media_boxes,
        "fonts": sorted(fonts),
        "streams": streams,
    }
