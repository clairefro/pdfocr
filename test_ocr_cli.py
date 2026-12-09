import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from paddlex.inference.pipelines.layout_parsing.layout_objects import LayoutBlock
from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import _LayoutParsingPipelineV2
from paddlex.inference.pipelines.layout_parsing.result_v2 import LayoutParsingResultV2

import ocr_cli


class FakeResult:
    markdown = {"markdown_texts": "content", "page_continuation_flags": (True, True)}


class FakePipeline:
    def __init__(self, **kwargs):
        pass

    def predict_iter(self, path):
        yield FakeResult()

    def concatenate_markdown_pages(self, pages):
        return _LayoutParsingPipelineV2.concatenate_markdown_pages(None, pages)


class OutputPathTests(unittest.TestCase):
    def run_ocr(self, pdf, *args):
        with patch.object(ocr_cli, "PPStructureV3", FakePipeline), \
             patch.object(sys, "argv", ["pdfocr", str(pdf), *map(str, args)]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            ocr_cli.main()
        return output.getvalue()

    def test_default_output_does_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            pdf.touch()
            original = pdf.with_suffix(".md")
            original.write_text("original", encoding="utf-8")
            (pdf.parent / "document-1.md").write_text("previous", encoding="utf-8")

            output = self.run_ocr(pdf)

            self.assertEqual(original.read_text(encoding="utf-8"), "original")
            self.assertEqual((pdf.parent / "document-1.md").read_text(encoding="utf-8"), "previous")
            result = pdf.parent / "document-2.md"
            self.assertEqual(result.read_text(encoding="utf-8"), "\n\ncontent")
            self.assertIn(str(result), output)

    def test_explicit_output_and_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            pdf.touch()
            requested = pdf.parent / "custom.txt"

            self.run_ocr(pdf, "-o", requested)
            self.run_ocr(pdf, "--output", requested)

            self.assertEqual(requested.read_text(encoding="utf-8"), "\n\ncontent")
            self.assertEqual((pdf.parent / "custom-1.txt").read_text(encoding="utf-8"), "\n\ncontent")

    def test_paddle_concatenates_continued_paragraphs(self):
        class MultiPagePipeline(FakePipeline):
            def predict_iter(self, path):
                for text, flags in (
                    ("First part", (True, False)),
                    ("continues here.", (False, True)),
                    ("Next paragraph.", (True, True)),
                ):
                    result = FakeResult()
                    result.markdown = {"markdown_texts": text, "page_continuation_flags": flags}
                    yield result

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            pdf.touch()
            with patch.object(ocr_cli, "PPStructureV3", MultiPagePipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            markdown = pdf.with_suffix(".md").read_text(encoding="utf-8")
            self.assertEqual(markdown, "\n\nFirst part continues here.\n\nNext paragraph.")

    def test_include_flags_only_enable_requested_labels(self):
        class CapturingPipeline(FakePipeline):
            config = None

            def __init__(self, paddlex_config, **kwargs):
                CapturingPipeline.config = paddlex_config

        labels = {
            "--include-headers": "header",
            "--include-footers": "footer",
            "--include-footnotes": "footnote",
            "--include-page-numbers": "number",
            "--include-asides": "aside_text",
        }
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            pdf.touch()
            for flag, included_label in labels.items():
                with self.subTest(flag=flag), \
                     patch.object(ocr_cli, "PPStructureV3", CapturingPipeline), \
                     patch.object(sys, "argv", ["pdfocr", str(pdf), flag]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    ocr_cli.main()
                    ignored = CapturingPipeline.config["markdown_ignore_labels"]
                    self.assertNotIn(included_label, ignored)
                    for other_label in labels.values():
                        if other_label != included_label:
                            self.assertIn(other_label, ignored)
                    for image_label in ("image", "chart", "seal", "header_image", "footer_image"):
                        self.assertIn(image_label, ignored)

    def test_image_blocks_are_omitted_but_text_and_tables_remain(self):
        class LayoutPipeline(FakePipeline):
            def __init__(self, paddlex_config, **kwargs):
                self.config = paddlex_config

            def predict_iter(self, path):
                text = LayoutBlock("text", [0, 0, 100, 20], "Readable text")
                header = LayoutBlock("header", [0, 20, 100, 40], "Ignored header")
                image = LayoutBlock("image", [0, 40, 100, 80])
                image.image = {"path": "imgs/image.png", "img": np.zeros((2, 2, 3))}
                chart = LayoutBlock("chart", [0, 80, 100, 120])
                chart.image = {"path": "imgs/chart.png", "img": np.zeros((2, 2, 3))}
                table = LayoutBlock("table", [0, 120, 100, 140], "<table><tr><td>Cell</td></tr></table>")
                yield LayoutParsingResultV2({
                    "doc_preprocessor_res": {"output_img": np.zeros((150, 100, 3))},
                    "model_settings": self.config,
                    "parsing_res_list": [text, header, image, chart, table],
                    "page_index": 0,
                    "input_path": str(path),
                    "imgs_in_doc": [],
                })

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            pdf.touch()
            with patch.object(ocr_cli, "PPStructureV3", LayoutPipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            markdown = pdf.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn("Readable text", markdown)
            self.assertIn("Cell", markdown)
            self.assertNotIn("Ignored header", markdown)
            self.assertNotIn("<img", markdown)
            self.assertNotIn("![](", markdown)
            self.assertEqual(sorted(path.name for path in pdf.parent.iterdir()), ["document.md", "document.pdf"])

            with patch.object(ocr_cli, "PPStructureV3", LayoutPipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf), "--include-headers"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            included = (pdf.parent / "document-1.md").read_text(encoding="utf-8")
            self.assertIn("Ignored header", included)
            self.assertNotIn("<img", included)


if __name__ == "__main__":
    unittest.main()
