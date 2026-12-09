import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pypdfium2 as pdfium
from paddlex.inference.pipelines.layout_parsing.layout_objects import LayoutBlock
from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import _LayoutParsingPipelineV2
from paddlex.inference.pipelines.layout_parsing.result_v2 import LayoutParsingResultV2

import ocr_cli


def create_pdf(path, page_count=1):
    with pdfium.PdfDocument.new() as pdf:
        for index in range(page_count):
            page = pdf.new_page(width=100 + index, height=150)
            page.close()
        pdf.save(str(path))


class FakeResult(dict):
    markdown = {"markdown_texts": "content", "page_continuation_flags": (True, True)}

    def __init__(self):
        super().__init__(parsing_res_list=[], model_settings={"markdown_ignore_labels": []})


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
            create_pdf(pdf)
            original = pdf.with_suffix(".ocr.md")
            original.write_text("original", encoding="utf-8")
            (pdf.parent / "document.ocr-1.md").write_text("previous", encoding="utf-8")

            output = self.run_ocr(pdf)

            self.assertEqual(original.read_text(encoding="utf-8"), "original")
            self.assertEqual((pdf.parent / "document.ocr-1.md").read_text(encoding="utf-8"), "previous")
            result = pdf.parent / "document.ocr-2.md"
            self.assertEqual(result.read_text(encoding="utf-8"), "\n\ncontent")
            self.assertIn(str(result), output)

    def test_explicit_output_and_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            create_pdf(pdf)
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
            create_pdf(pdf, 3)
            with patch.object(ocr_cli, "PPStructureV3", MultiPagePipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            markdown = pdf.with_suffix(".ocr.md").read_text(encoding="utf-8")
            self.assertEqual(markdown, "\n\nFirst part continues here.\n\nNext paragraph.")

    def test_ignored_headers_and_page_numbers_do_not_break_continuations(self):
        def block(label, text, start, end):
            item = LayoutBlock(label, [20, 10, 100, 30], text)
            item.seg_start_coordinate = start
            item.seg_end_coordinate = end
            return item

        settings = {
            "markdown_ignore_labels": ["header", "number"],
            "use_table_recognition": True,
            "use_formula_recognition": True,
            "use_chart_recognition": False,
            "use_seal_recognition": False,
        }
        def result(blocks):
            return LayoutParsingResultV2({
                "doc_preprocessor_res": {"output_img": np.zeros((40, 120, 3))},
                "model_settings": settings,
                "parsing_res_list": blocks,
                "page_index": 0,
                "input_path": "test.pdf",
                "imgs_in_doc": [],
            })

        first = result([
            block("text", "First part", 20, 100),
            block("number", "1", 30, 80),
        ])
        second = result([
            block("header", "Running header", 30, 80),
            block("text", "continues here.", 20, 100),
        ])
        self.assertEqual(first.markdown["page_continuation_flags"][1], True)
        self.assertEqual(second.markdown["page_continuation_flags"][0], True)

        pages = [ocr_cli.page_markdown(first), ocr_cli.page_markdown(second)]
        markdown = FakePipeline().concatenate_markdown_pages(pages)["markdown_texts"]
        self.assertEqual(markdown, "\n\nFirst part continues here.")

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
            create_pdf(pdf)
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
            create_pdf(pdf)
            with patch.object(ocr_cli, "PPStructureV3", LayoutPipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            markdown = pdf.with_suffix(".ocr.md").read_text(encoding="utf-8")
            self.assertIn("Readable text", markdown)
            self.assertIn("Cell", markdown)
            self.assertNotIn("Ignored header", markdown)
            self.assertNotIn("<img", markdown)
            self.assertNotIn("![](", markdown)
            self.assertEqual(sorted(path.name for path in pdf.parent.iterdir()), ["document.ocr.md", "document.pdf"])

            with patch.object(ocr_cli, "PPStructureV3", LayoutPipeline), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf), "--include-headers"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            included = (pdf.parent / "document.ocr-1.md").read_text(encoding="utf-8")
            self.assertIn("Ignored header", included)
            self.assertNotIn("<img", included)

    def test_pause_resume_preserves_batch_and_concatenates(self):
        batches = []

        class PausingPipeline(FakePipeline):
            def predict_iter(self, path):
                with pdfium.PdfDocument(path) as batch:
                    widths = [int(batch[index].get_width()) for index in range(len(batch))]
                batches.append(widths)
                for width in widths:
                    result = FakeResult()
                    result.markdown = {
                        "markdown_texts": f"page{width}",
                        "page_continuation_flags": (width == 100, width == 102),
                    }
                    yield result
                if len(batches) == 1:
                    os.kill(os.getpid(), signal.SIGINT)

        load_config = ocr_cli.load_pipeline_config

        def small_batches(name):
            config = load_config(name)
            config["batch_size"] = 2
            return config

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            create_pdf(pdf, 3)
            custom_output = pdf.parent / "result.md"
            with patch.object(ocr_cli, "PPStructureV3", PausingPipeline), \
                 patch.object(ocr_cli, "load_pipeline_config", small_batches), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf), "-o", str(custom_output), "--include-footnotes"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            partial = pdf.parent / "document.ocr.partial.md"
            state_path = pdf.parent / "document.ocr-state" / "state.json"
            self.assertEqual(partial.read_text(encoding="utf-8"), "\n\npage100 page101")
            self.assertEqual(len(json.loads(state_path.read_text(encoding="utf-8"))["pages"]), 2)
            self.assertFalse(custom_output.exists())

            with patch.object(ocr_cli, "PPStructureV3", PausingPipeline), \
                 patch.object(ocr_cli, "load_pipeline_config", small_batches), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf), "--resume"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            self.assertEqual(batches, [[100, 101], [102]])
            self.assertEqual(custom_output.read_text(encoding="utf-8"), "\n\npage100 page101 page102")
            self.assertFalse(partial.exists())
            self.assertFalse(state_path.exists())

    def test_resume_rejects_changed_pdf(self):
        class PausingPipeline(FakePipeline):
            def predict_iter(self, path):
                yield FakeResult()
                os.kill(os.getpid(), signal.SIGINT)

        load_config = ocr_cli.load_pipeline_config

        def small_batches(name):
            config = load_config(name)
            config["batch_size"] = 1
            return config

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            create_pdf(pdf, 2)
            with patch.object(ocr_cli, "PPStructureV3", PausingPipeline), \
                 patch.object(ocr_cli, "load_pipeline_config", small_batches), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            create_pdf(pdf, 3)
            with patch.object(sys, "argv", ["pdfocr", str(pdf), "--resume"]), \
                 contextlib.redirect_stderr(io.StringIO()) as errors, \
                 self.assertRaises(SystemExit):
                ocr_cli.main()
            self.assertIn("PDF has changed", errors.getvalue())
            self.assertTrue((pdf.parent / "document.ocr-state" / "state.json").exists())

    def test_batch_failure_keeps_checkpoint_for_resume(self):
        batches = []

        class FailingPipeline(FakePipeline):
            def predict_iter(self, path):
                with pdfium.PdfDocument(path) as batch:
                    width = int(batch[0].get_width())
                batches.append(width)
                if width == 101 and batches.count(width) == 1:
                    raise RuntimeError("Simulated OCR failure")
                result = FakeResult()
                result.markdown = {
                    "markdown_texts": f"page{width}",
                    "page_continuation_flags": (True, True),
                }
                yield result

        load_config = ocr_cli.load_pipeline_config

        def small_batches(name):
            config = load_config(name)
            config["batch_size"] = 1
            return config

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "document.pdf"
            create_pdf(pdf, 2)
            with patch.object(ocr_cli, "PPStructureV3", FailingPipeline), \
                 patch.object(ocr_cli, "load_pipeline_config", small_batches), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf)]), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "Simulated OCR failure"):
                ocr_cli.main()
            partial = pdf.parent / "document.ocr.partial.md"
            self.assertEqual(partial.read_text(encoding="utf-8"), "\n\npage100")

            with patch.object(ocr_cli, "PPStructureV3", FailingPipeline), \
                 patch.object(ocr_cli, "load_pipeline_config", small_batches), \
                 patch.object(sys, "argv", ["pdfocr", str(pdf), "--resume"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                ocr_cli.main()
            self.assertEqual(batches, [100, 101, 101])
            self.assertEqual(pdf.with_suffix(".ocr.md").read_text(encoding="utf-8"), "\n\npage100\n\npage101")

    def test_resume_recovers_output_linked_before_checkpoint_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_dir = root / "document.ocr-state"
            state_dir.mkdir()
            state_path = state_dir / "state.json"
            partial = root / "document.ocr.partial.md"
            partial.write_text("draft", encoding="utf-8")
            staged = root / ".staged"
            staged.write_text("complete", encoding="utf-8")
            output = root / "document.ocr.md"
            state = {
                "status": "finalizing",
                "output_path": str(output),
                "partial_path": str(partial),
                "final_temp": str(staged),
                "final_candidate": str(output),
                "final_increment": 0,
            }
            ocr_cli.save_state(state_path, state)
            with patch.object(ocr_cli, "save_state", side_effect=OSError("interrupted")), \
                 self.assertRaisesRegex(OSError, "interrupted"):
                ocr_cli.finish_job(state, state_path)
            self.assertTrue(os.path.samefile(output, staged))

            recovered = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(ocr_cli.finish_job(recovered, state_path), output)
            self.assertEqual(output.read_text(encoding="utf-8"), "complete")
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["document.ocr.md"])


if __name__ == "__main__":
    unittest.main()
