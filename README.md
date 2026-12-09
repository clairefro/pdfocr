# PDF OCR

PDF OCR with layout awareness, using PaddleOCR

On macOS, with Python 3.11 and `ocr_cli.py` in `~/.local/share/pdf-ocr`:

```sh
cd ~/.local/share/pdf-ocr
python3.11 -m venv .venv
.venv/bin/python -m pip install "paddlepaddle==3.3.1" "paddleocr==3.4.1" "paddlex[ocr]==3.4.3"

mkdir -p ~/.local/bin
cat > ~/.local/bin/pdfocr <<'EOF'
#!/bin/bash
~/.local/share/pdf-ocr/.venv/bin/python ~/.local/share/pdf-ocr/ocr_cli.py "$@"
EOF
chmod +x ~/.local/bin/pdfocr
```

Add `~/.local/bin` to your `PATH` if needed. Then run:

```sh
pdfocr "/path/to/document.pdf"
pdfocr "/path/to/document.pdf" -o "/path/to/output.md"
pdfocr "/path/to/document.pdf" --resume
pdfocr --help
```

By default, output is saved next to the PDF as `document.ocr.md`. Existing files
are preserved by adding `-1`, `-2`, and so on. The first run may download models.
Images are omitted from the Markdown.

The readable `document.ocr.partial.md` and `document.ocr-state/` checkpoint are
updated after each batch. Press Ctrl+C to pause after the current batch, then
use `--resume` with the same PDF. Saved output and include options are restored
automatically. An interrupted batch may be processed again; a changed PDF or
changed OCR dependencies cannot be resumed. The partial file and checkpoint are
removed after successful completion. Pages saved by older checkpoints retain
their original page-continuation flags.

To include content omitted by default, use `--include-headers`,
`--include-footers`, `--include-footnotes`, `--include-page-numbers`, or
`--include-asides`. Header and footer images are still omitted.

Git ignores the virtual environment, Python caches, and default OCR output and
checkpoint names. PDFs and output with other names are not ignored.
