# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import pdf


class PDFWriterTest(unittest.TestCase):
    def test_valid_structure_xref_boxes_fonts_and_compression(self):
        for compress in (True, False):
            with self.subTest(compress=compress):
                doc = pdf.PDFDocument(title="Test (Pattern) \\1")
                p1 = doc.add_page(595.28, 841.89)
                p1.set_stroke_color(0.1, 0.2, 0.3)
                p1.set_line_width(0.7)
                p1.draw_curves([np.array([[10.0, 10.0], [50.0, 80.0], [100.0, 80.0], [140.0, 10.0]])], closed=True)
                p1.draw_text(40.0, 200.0, "Bodice Front", 12.0, bold=True)
                p2 = doc.add_page(612.0, 792.0)
                p2.draw_circle(100.0, 100.0, 25.0)
                data = doc.to_bytes(compress=compress)

                # PDF 1.4 section 3.4.3: each xref row is exactly 20 bytes.
                table = data[data.rindex(b"\nxref\n") + 6:data.rindex(b"trailer\n")]
                rows = table.splitlines(keepends=True)
                self.assertEqual(len(rows[1:]), int(rows[0].split()[1]))
                self.assertTrue(all(len(row) == 20 for row in rows[1:]))

                info = pdf.validate_pdf(data)
                self.assertEqual(info["page_count"], 2)
                self.assertAlmostEqual(info["media_boxes"][0][2], 595.28, places=2)
                self.assertAlmostEqual(info["media_boxes"][0][3], 841.89, places=2)
                self.assertAlmostEqual(info["media_boxes"][1][2], 612.0, places=2)
                self.assertEqual(info["fonts"], ["Helvetica", "Helvetica-Bold", "Helvetica-Oblique"])
                # Real PDF cubic Bezier operator emitted.
                self.assertIn(" c\n", info["streams"][0])
                self.assertIn("Tj", info["streams"][0])

    def test_text_escaping_and_winansi_accents(self):
        literal, replaced = pdf.escape_pdf_string(r"A (b) \ c")
        self.assertFalse(replaced)
        self.assertEqual(literal, r"(A \(b\) \\ c)")

        accented = "Pièce Café Ärmel Español 10° × 2"
        self.assertTrue(pdf.can_encode_winansi(accented))
        lit_acc, rep_acc = pdf.escape_pdf_string(accented)
        self.assertFalse(rep_acc)
        # Escaped string is 7-bit clean ASCII with octal escapes for non-ASCII WinAnsi bytes.
        lit_acc.encode("ascii")
        self.assertIn("\\", lit_acc)

        doc = pdf.PDFDocument(title=accented)
        page = doc.add_page(300.0, 300.0)
        page.draw_text(20.0, 150.0, accented, 10.0)
        info = pdf.validate_pdf(doc.to_bytes(compress=False))
        self.assertEqual(doc.warnings, [])
        self.assertIn("Tj", info["streams"][0])

    def test_non_winansi_fallback_without_and_with_outlines(self):
        # Without outline provider: plain fallback warning and valid PDF.
        doc1 = pdf.PDFDocument(title="型紙")
        p1 = doc1.add_page(300.0, 300.0)
        p1.draw_text(20.0, 100.0, "型紙 Выкройка", 10.0)
        info1 = pdf.validate_pdf(doc1.to_bytes(compress=False))
        self.assertEqual(len(doc1.warnings), 1)
        self.assertIn("not in standard PDF fonts", doc1.warnings[0])
        self.assertIn("?", info1["streams"][0])

        # With outline provider: emits vector filled Bezier paths and zero warnings.
        def fake_outlines(text, size_pt, bold):
            sq = [
                np.array([[0.0, 0.0], [size_pt, 0.0]]),
                np.array([[size_pt, 0.0], [size_pt, size_pt]]),
                np.array([[size_pt, size_pt], [0.0, size_pt]]),
                np.array([[0.0, size_pt], [0.0, 0.0]]),
            ]
            return (size_pt, [sq])

        doc2 = pdf.PDFDocument(title="型紙", text_outlines=fake_outlines)
        p2 = doc2.add_page(300.0, 300.0)
        p2.draw_text(20.0, 100.0, "型紙", 10.0)
        info2 = pdf.validate_pdf(doc2.to_bytes(compress=False))
        self.assertEqual(doc2.warnings, [])
        self.assertIn("f*", info2["streams"][0])
        self.assertNotIn("Tj", info2["streams"][0])

    def test_rejects_oversized_or_empty_pdf(self):
        doc = pdf.PDFDocument()
        with self.assertRaises(ValueError):
            doc.to_bytes()
        with self.assertRaises(ValueError):
            doc.add_page(pdf.MAX_PAGE_PT + 10.0, 500.0)

    def test_unicode_metadata_and_stream_delimiters_inside_text(self):
        title = "€ 型紙 Выкройка (\\)"
        for compress in (False, True):
            doc = pdf.PDFDocument(title=title)
            page = doc.add_page(600, 800)
            page.draw_text(20, 50, "endobj stream endstream trailer startxref 0 %%EOF", 10)
            data = doc.to_bytes(compress=compress)
            self.assertIn(b"/Title <" + (b"\xfe\xff"+title.encode("utf-16-be")).hex().encode() + b">", data)
            info = pdf.validate_pdf(data)
            self.assertEqual(info["page_count"], 1)
            self.assertIn("endobj stream endstream", info["streams"][0])

    def test_wrap_long_words_and_non_latin_without_losing_text(self):
        for text in ("VeryLongWord"*50, "型紙"*100, "Name (\\) & <>"):
            lines = pdf.wrap_text(text, 160, 10)
            self.assertEqual("".join(lines).replace(" ", ""), text.replace(" ", ""))
            self.assertTrue(all(pdf.text_width_pt(line, 10) <= 160 for line in lines))


if __name__ == "__main__":
    unittest.main()
