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
pdfocr --help
```

By default, output is saved next to the PDF. Existing files are preserved by
adding `-1`, `-2`, and so on to the output filename. The first run may download
models. Images are omitted from the Markdown.

To include content omitted by default, use `--include-headers`,
`--include-footers`, `--include-footnotes`, `--include-page-numbers`, or
`--include-asides`. Header and footer images are still omitted.

Git ignores the virtual environment, Python caches, and default OCR output and
checkpoint files. Custom output paths and PDFs are not ignored automatically.
