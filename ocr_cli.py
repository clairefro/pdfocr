import argparse
import logging
import sys
import threading
from pathlib import Path

from paddleocr import PPStructureV3
from paddlex.inference import load_pipeline_config

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("paddlex").setLevel(logging.WARNING)


def show_spinner(stop_event, page_progress, progress_lock):
    symbols = "|/-\\"
    index = 0
    last_output_length = 0
    while not stop_event.is_set():
        with progress_lock:
            completed = page_progress[0]
        message = f"Working... {completed} pages completed {symbols[index % len(symbols)]}"
        sys.stdout.write("\r" + message)
        sys.stdout.flush()
        last_output_length = len(message)
        index += 1
        stop_event.wait(0.1)
    sys.stdout.write("\r" + " " * last_output_length + "\r")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="Convert a PDF to Markdown.")
    parser.add_argument("pdf", type=Path, help="PDF to process")
    parser.add_argument("-o", "--output", type=Path, help="output Markdown path")
    parser.add_argument("--include-headers", action="store_true", help="include header text")
    parser.add_argument("--include-footers", action="store_true", help="include footer text")
    parser.add_argument("--include-footnotes", action="store_true", help="include footnotes")
    parser.add_argument("--include-page-numbers", action="store_true", help="include page numbers")
    parser.add_argument("--include-asides", action="store_true", help="include aside text")
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser().resolve()
    if not pdf_path.exists():
        print(f"Error: File not found -> {pdf_path}")
        sys.exit(1)

    output_md = args.output.expanduser().absolute() if args.output else pdf_path.with_suffix(".md")
    print(f"Parsing layout & transcribing {pdf_path.name}...")

    # Initialize the layout-aware pipeline
    config = load_pipeline_config("PP-StructureV3")
    included_labels = {
        label for label, enabled in (
            ("header", args.include_headers),
            ("footer", args.include_footers),
            ("footnote", args.include_footnotes),
            ("number", args.include_page_numbers),
            ("aside_text", args.include_asides),
        ) if enabled
    }
    config["markdown_ignore_labels"] = [
        label for label in config["markdown_ignore_labels"] if label not in included_labels
    ] + ["image", "chart", "seal"]
    pipeline = PPStructureV3(
        paddlex_config=config,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False
    )
    stop_spinner = threading.Event()
    page_progress = [0]
    progress_lock = threading.Lock()
    spinner = threading.Thread(
        target=show_spinner,
        args=(stop_spinner, page_progress, progress_lock),
        daemon=True
    )
    spinner.start()
    try:
        results = pipeline.predict_iter(str(pdf_path))

        combined_pages = []

        for page_idx, res in enumerate(results):
            markdown = res.markdown
            combined_pages.append({
                "markdown_texts": markdown["markdown_texts"],
                "page_continuation_flags": markdown["page_continuation_flags"],
            })

            with progress_lock:
                page_progress[0] = page_idx + 1

        combined_markdown = pipeline.concatenate_markdown_pages(combined_pages)["markdown_texts"]

        output_path = output_md
        increment = 0
        while True:
            try:
                output_file = output_path.open("x", encoding="utf-8")
            except FileExistsError:
                increment += 1
                output_path = output_md.with_name(
                    f"{output_md.stem}-{increment}{output_md.suffix}"
                )
                continue
            with output_file:
                output_file.write(combined_markdown)
            break
    finally:
        stop_spinner.set()
        spinner.join()

    print(f"Done! Structured Markdown saved to: {output_path}")

if __name__ == "__main__":
    main()
