import argparse
import fcntl
import hashlib
import json
import logging
import os
import signal
import sys
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path

import pypdfium2 as pdfium
from paddleocr import PPStructureV3
from paddlex.inference import load_pipeline_config

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("paddlex").setLevel(logging.WARNING)

INCLUDE_LABELS = {
    "headers": "header",
    "footers": "footer",
    "footnotes": "footnote",
    "page_numbers": "number",
    "asides": "aside_text",
}


def show_spinner(stop_event, page_progress, progress_lock, pause_requested):
    symbols = "|/-\\"
    index = 0
    last_output_length = 0
    while not stop_event.is_set():
        with progress_lock:
            completed = page_progress[0]
        activity = "Pausing after current batch" if pause_requested.is_set() else "Working"
        message = f"{activity}... {completed} pages completed {symbols[index % len(symbols)]}"
        sys.stdout.write("\r" + message)
        sys.stdout.flush()
        last_output_length = len(message)
        index += 1
        stop_event.wait(0.1)
    sys.stdout.write("\r" + " " * last_output_length + "\r")
    sys.stdout.flush()


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def dependency_versions():
    return {name: version(name) for name in ("paddleocr", "paddlex", "paddlepaddle", "pypdfium2")}


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        delete=False
    ) as file:
        temp_path = Path(file.name)
        try:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def save_state(state_path, state):
    atomic_write(state_path, json.dumps(state, ensure_ascii=False))


def combined_text(pipeline, pages):
    return pipeline.concatenate_markdown_pages(pages)["markdown_texts"]


def page_markdown(result):
    ignored = result["model_settings"]["markdown_ignore_labels"]
    # PaddleOCR otherwise uses ignored headers and footers in continuation flags.
    result["parsing_res_list"] = [
        block for block in result["parsing_res_list"] if block.label not in ignored
    ]
    markdown = result.markdown
    return {
        "markdown_texts": markdown["markdown_texts"],
        "page_continuation_flags": markdown["page_continuation_flags"],
    }


def finish_job(state, state_path):
    if state["status"] == "finalizing":
        temp_path = Path(state["final_temp"])
        if not temp_path.is_file():
            raise RuntimeError(f"Final output staging file is missing: {temp_path}")
        requested = Path(state["output_path"])
        candidate = Path(state["final_candidate"])
        increment = state["final_increment"]
        while True:
            try:
                os.link(temp_path, candidate)
                break
            except FileExistsError:
                if os.path.samefile(temp_path, candidate):
                    break
                increment += 1
                candidate = requested.with_name(f"{requested.stem}-{increment}{requested.suffix}")
                state["final_candidate"] = str(candidate)
                state["final_increment"] = increment
                save_state(state_path, state)
        state["status"] = "complete"
        state["final_output"] = str(candidate)
        state["final_hash"] = file_hash(temp_path)
        save_state(state_path, state)

    output_path = Path(state["final_output"])
    if not output_path.is_file() or file_hash(output_path) != state["final_hash"]:
        raise RuntimeError(f"Completed output is missing or changed: {output_path}")
    Path(state["final_temp"]).unlink(missing_ok=True)
    Path(state["partial_path"]).unlink(missing_ok=True)
    state_path.unlink()
    state_path.parent.rmdir()
    return output_path


def stage_final_output(state, state_path, text):
    output_path = Path(state["output_path"])
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent,
        prefix=f".{output_path.name}.", delete=False
    ) as file:
        temp_path = Path(file.name)
        try:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    state.update({
        "status": "finalizing",
        "final_temp": str(temp_path),
        "final_candidate": str(output_path),
        "final_increment": 0,
    })
    try:
        save_state(state_path, state)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return finish_job(state, state_path)


def main():
    parser = argparse.ArgumentParser(description="Convert a PDF to Markdown.")
    parser.add_argument("pdf", type=Path, help="PDF to process")
    parser.add_argument("-o", "--output", type=Path, help="output Markdown path")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted job")
    parser.add_argument("--include-headers", action="store_true", help="include header text")
    parser.add_argument("--include-footers", action="store_true", help="include footer text")
    parser.add_argument("--include-footnotes", action="store_true", help="include footnotes")
    parser.add_argument("--include-page-numbers", action="store_true", help="include page numbers")
    parser.add_argument("--include-asides", action="store_true", help="include aside text")
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser().resolve()
    if not pdf_path.is_file():
        parser.error(f"PDF file not found: {pdf_path}")

    state_dir = pdf_path.with_name(f"{pdf_path.stem}.ocr-state")
    state_path = state_dir / "state.json"
    partial_path = pdf_path.with_name(f"{pdf_path.stem}.ocr.partial.md")
    requested_output = args.output.expanduser().absolute() if args.output else None
    included_labels = {
        label for name, label in INCLUDE_LABELS.items() if getattr(args, f"include_{name}")
    }

    if args.resume:
        if not state_dir.is_dir():
            parser.error(f"No job to resume: {state_dir}")
    else:
        try:
            state_dir.mkdir(mode=0o700)
        except FileExistsError:
            parser.error(f"Job already exists; use --resume: {state_dir}")

    directory_fd = os.open(state_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Job is already running: {state_dir}")

        if args.resume:
            with state_path.open(encoding="utf-8") as file:
                state = json.load(file)
            if state["schema_version"] != 1 or state["pdf_path"] != str(pdf_path):
                parser.error("Checkpoint does not match this PDF or has an unsupported version")
            if file_hash(pdf_path) != state["pdf_hash"]:
                parser.error("PDF has changed since the checkpoint was created")
            if requested_output is not None and str(requested_output) != state["output_path"]:
                parser.error("Output path differs from the saved job")
            if not included_labels.issubset(state["included_labels"]):
                parser.error("Include flags differ from the saved job")
        else:
            try:
                partial_path.open("x", encoding="utf-8").close()
            except FileExistsError:
                state_dir.rmdir()
                parser.error(f"Partial output already exists: {partial_path}")
            except OSError:
                state_dir.rmdir()
                raise
            try:
                config = load_pipeline_config("PP-StructureV3")
                ignored_labels = [
                    label for label in config["markdown_ignore_labels"] if label not in included_labels
                ] + ["image", "chart", "seal"]
                config["markdown_ignore_labels"] = ignored_labels
                state = {
                    "schema_version": 1,
                    "continuation_version": 1,
                    "status": "running",
                    "pdf_path": str(pdf_path),
                    "pdf_hash": file_hash(pdf_path),
                    "output_path": str(requested_output or pdf_path.with_suffix(".ocr.md")),
                    "partial_path": str(partial_path),
                    "included_labels": sorted(included_labels),
                    "ignored_labels": ignored_labels,
                    "versions": dependency_versions(),
                    "config_hash": config_hash(config),
                    "pages": [],
                }
                save_state(state_path, state)
            except BaseException:
                partial_path.unlink(missing_ok=True)
                state_path.unlink(missing_ok=True)
                state_dir.rmdir()
                raise

        if state["status"] in ("finalizing", "complete"):
            output_path = finish_job(state, state_path)
            print(f"Done! Structured Markdown saved to: {output_path}")
            return
        if state["status"] != "running":
            raise RuntimeError(f"Unknown checkpoint status: {state['status']}")
        if args.resume and state.get("continuation_version") != 1 and state["pages"]:
            print(
                "Warning: previously processed pages retain older page-continuation flags.",
                file=sys.stderr,
            )
        if state["versions"] != dependency_versions():
            parser.error("OCR or PDF dependency versions differ from the saved job")
        config = load_pipeline_config("PP-StructureV3")
        config["markdown_ignore_labels"] = state["ignored_labels"]
        if state["config_hash"] != config_hash(config):
            parser.error("PaddleOCR configuration differs from the saved job")

        print(f"Parsing layout & transcribing {pdf_path.name}...")
        print(f"Partial Markdown: {partial_path}")
        pause_requested = threading.Event()
        previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: pause_requested.set())
        try:
            pipeline = PPStructureV3(
                paddlex_config=config,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False
            )
            pages = state["pages"]
            atomic_write(partial_path, combined_text(pipeline, pages))
            stop_spinner = threading.Event()
            page_progress = [len(pages)]
            progress_lock = threading.Lock()
            spinner = threading.Thread(
                target=show_spinner,
                args=(stop_spinner, page_progress, progress_lock, pause_requested),
                daemon=True
            )
            spinner.start()
            try:
                with pdfium.PdfDocument(str(pdf_path)) as pdf:
                    total_pages = len(pdf)
                    if len(pages) > total_pages:
                        raise RuntimeError("Checkpoint contains more pages than the PDF")
                    batch_size = config.get("batch_size", 1)
                    if not isinstance(batch_size, int) or batch_size < 1:
                        raise ValueError(f"Invalid PDF batch size: {batch_size}")

                    while len(pages) < total_pages and not pause_requested.is_set():
                        start = len(pages)
                        end = min(start + batch_size, total_pages)
                        with tempfile.TemporaryDirectory() as temp_dir:
                            batch_path = Path(temp_dir) / "batch.pdf"
                            with pdfium.PdfDocument.new() as batch:
                                batch.import_pages(pdf, pages=list(range(start, end)))
                                batch.save(str(batch_path))
                            batch_pages = []
                            for res in pipeline.predict_iter(str(batch_path)):
                                batch_pages.append(page_markdown(res))
                            if len(batch_pages) != end - start:
                                raise RuntimeError(
                                    f"OCR returned {len(batch_pages)} pages for a {end - start}-page batch"
                                )
                        pages.extend(batch_pages)
                        save_state(state_path, state)
                        atomic_write(partial_path, combined_text(pipeline, pages))
                        with progress_lock:
                            page_progress[0] = len(pages)

                    if file_hash(pdf_path) != state["pdf_hash"]:
                        raise RuntimeError("PDF changed during processing; checkpoint retained")
                    if pause_requested.is_set() and len(pages) < total_pages:
                        paused = True
                    else:
                        paused = False
                        output_path = stage_final_output(
                            state, state_path, combined_text(pipeline, pages)
                        )
            finally:
                stop_spinner.set()
                spinner.join()
        finally:
            signal.signal(signal.SIGINT, previous_handler)

        if paused:
            print(f"Paused after {len(pages)} of {total_pages} pages. Resume with --resume.")
        else:
            print(f"Done! Structured Markdown saved to: {output_path}")
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    main()
