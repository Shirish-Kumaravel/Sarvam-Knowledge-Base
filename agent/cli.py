"""Interactive instance selection and file ingestion through the public agent API.

Run from the project root with: .venv/bin/python -m agent.cli
Switch between /ingest and /ask within the selected instance. Each question
is independent. Entering /ask prepares or reuses search indexes before accepting
questions, then answering retrieves passages and uses the shared LLM provider.
"""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
from itertools import cycle
import json
import shutil
import sys
import textwrap
from threading import Event, Lock, Thread
from urllib.parse import unquote, urlparse

from .api import KnowledgeAgent, create_instance, list_instances, open_instance
from .answering.workflow import AnsweringError


def _select_instance() -> KnowledgeAgent:
    """Offer a new instance by default or reopen a numbered saved instance."""
    existing = list_instances()
    print("Only instances using the current body/metadata source format are listed.")
    print("0. New instance (default)")
    for number, instance in enumerate(existing, 1):
        print(f"{number}. {instance['instance_id']} ({instance['document_count']} documents)")
    while True:
        choice = input("Instance [new]: ").strip()
        if choice.casefold() in {"", "0", "new"}:
            return create_instance()
        if choice.isdigit() and 1 <= int(choice) <= len(existing):
            return open_instance(existing[int(choice) - 1]["instance_id"])
        print("Choose a listed number, or press Enter to create an instance.")


def _show_ingest_help() -> None:
    """Explain the file formats and what the user should enter at the ingestion prompt."""
    print("\nIngest mode")
    print("Save your documents in a file, then enter one file path at ingest>.")
    print("Enter the path, not the document text or JSON contents.")
    print("\nSupported formats (UTF-8):")
    print("  .txt or .md: the entire file becomes one document.")
    print("    Write the body normally; metadata.url is set to the file's resolved file URI.")
    print("  .jsonl: a collection with one JSON object per line, without an outer array.")
    print('    {"body":"First document.","metadata":{"title":"Notes","url":"https://example.com/source"}}')
    print('    {"body":"Second document.","metadata":{}}')
    print('    Required: "body" as a string. Optional: "metadata" as a JSON object (default: {}).')
    print('    Put title, author, source/publisher, published_at, url, and other source fields inside metadata.')
    print('    Metadata can contain nested JSON and null values; do not put batch IDs or ingestion times there.')
    print(r'    For line breaks inside a JSON body string, write \n rather than a literal newline.')
    print("\nFile path examples (absolute, relative, or starting with ~):")
    print("  ingest> ~/Documents/notes.md")
    print('  ingest> "/Users/your-name/Documents/source notes.txt"')
    print("  ingest> data/documents.jsonl")
    print("Paths with spaces work with or without surrounding quotes.")
    print("Each successful file submission creates one batch; document and batch IDs are assigned automatically.")
    print("When finished, enter /ask to prepare search and start asking questions.")


@contextmanager
def _progress(label: str):
    """Animate a changeable status while all actual work stays on the calling thread.

    Only the display runs in the background. Piped output gets ordinary status
    lines, and errors or Ctrl-C always stop the spinner before the next message.
    """
    output = sys.stdout
    terminal = output.isatty()
    stopped = Event()
    lock = Lock()
    current_label = ""
    line_width = 0

    def draw(frame: str) -> None:
        """Replace the progress line, clearing any longer previous label."""
        nonlocal line_width
        text = f"{frame} {current_label}"
        output.write("\r" + text.ljust(line_width))
        output.flush()
        line_width = max(line_width, len(text))

    def update(new_label: str) -> None:
        """Show a phase change immediately, without duplicating unchanged labels."""
        nonlocal current_label
        with lock:
            if new_label == current_label:
                return
            current_label = new_label
            if terminal:
                draw("|")
            else:
                print(new_label, file=output, flush=True)

    def animate() -> None:
        """Advance only the spinner; never move model or search work off-thread."""
        for frame in cycle("/-\\|"):
            if stopped.wait(0.1):
                return
            with lock:
                draw(frame)

    update(label)
    spinner = Thread(target=animate, daemon=True) if terminal else None
    if spinner is not None:
        spinner.start()
    try:
        if terminal:
            # Library progress bars use both streams. Keep them from breaking
            # the one-line display; exceptions are still shown by the caller.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                yield update
        else:
            yield update
    finally:
        stopped.set()
        if spinner is not None:
            spinner.join()
            output.write("\r" + " " * line_width + "\r")
            output.flush()


def _prepare_for_ask(instance: KnowledgeAgent) -> None:
    """Prepare or reuse indexes while displaying the shared terminal spinner."""
    with _progress("Preparing..."):
        instance.prepare_search()


def _ask_with_progress(instance: KnowledgeAgent, question: str) -> dict:
    """Reflect the workflow's actual stages without changing its returned data."""
    with _progress("Preparing...") as update:
        return instance.ask(question, on_progress=lambda phase: update(phase.capitalize() + "..."))


def _show_ask_help() -> None:
    """Explain independent questions once preparation has succeeded."""
    print("Ask mode: enter a question about this instance's documents.")
    print("Each question is independent; previous questions and answers are not included.")
    print("The configured LLM plans source-linked searches; BM25 + mLateOn retrieves the passages.")
    print("The LLM then answers from those passages. Invalid plans use the original-question search.")
    print("Search is prepared. Questions reuse compatible indexes.")
    print("Use /ingest to add documents, or /exit to leave the instance.")


def _interact(instance: KnowledgeAgent) -> None:
    """Switch modes inside one instance, routing questions and ingestion through the public API."""
    mode = "ingest"
    print("Commands: /ingest to add files, /ask to ask questions, /exit to leave.")
    _show_ingest_help()
    while True:
        entered = input(f"{mode}> ").strip()
        if entered == "/exit":
            return
        if not entered:
            continue
        # Handle mode commands before interpreting any input as a file path.
        # Switching modes keeps the same instance and its existing documents.
        if entered == "/ingest":
            mode = "ingest"
            _show_ingest_help()
            continue
        if entered == "/ask":
            if mode == "ingest":
                try:
                    _prepare_for_ask(instance)
                except Exception as error:
                    _show_error(error)
                    print("Still in ingest mode. Fix the problem and enter /ask to try again.")
                    continue
            mode = "ask"
            _show_ask_help()
            continue
        if mode == "ask":
            # The CLI does not construct prompts or choose providers. Answering
            # owns those stages, and questions never fall through to ingestion.
            try:
                result = _ask_with_progress(instance, entered)
            except Exception as error:
                _show_error(error)
                continue
            _show_reply(result)
            continue
        # The input is a path, never a shell command. Matching outer quotes are
        # optional and allow pasted paths that contain spaces.
        if len(entered) >= 2 and entered[0] == entered[-1] and entered[0] in {"'", '"'}:
            entered = entered[1:-1]
        try:
            result = instance.ingest_file(entered)
        except Exception as error:
            _show_error(error)
            continue
        print(f"Batch: {result['batch']['batch_id']}")
        print(f"Added: {result['added']}; Re-ingested: {result['reingested']}; "
              f"Documents: {result['document_count']}")


def _show_text(text: str, *, indent: str = "") -> None:
    """Wrap human-readable text to the terminal width, retaining paragraph breaks."""
    width = max(30, min(shutil.get_terminal_size(fallback=(100, 24)).columns, 110))
    for line in text.splitlines() or [""]:
        print(textwrap.fill(line, width=width, initial_indent=indent, subsequent_indent=indent,
                            break_long_words=False, break_on_hyphens=False) if line else "")


def _show_citation(marker: str, metadata) -> None:
    """Display source fields and a precise passage range; full hashes stay in the log."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("source"), dict):
        _show_text(f"{marker} {json.dumps(metadata, ensure_ascii=False)}")
        return
    source = metadata["source"]
    # Plain text/Markdown files have a file URL rather than a title field.
    title = source.get("title")
    if not isinstance(title, str) or not title:
        url = source.get("url")
        try:
            title = unquote(urlparse(url).path.rsplit("/", 1)[-1]) if isinstance(url, str) else "Source"
        except ValueError:
            # Source metadata is arbitrary JSON. A malformed address should
            # remain visible below without crashing the presentation of a reply.
            title = "Source"
    _show_text(f"{marker} {title or 'Source'}")
    for key, value in source.items():
        if key == "title" or value is None:
            continue
        label = "URL" if key == "url" else key.replace("_", " ").capitalize()
        displayed = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        _show_text(f"{label}: {displayed}", indent="    ")
    location = metadata.get("location")
    if isinstance(location, dict) and "start_char" in location and "end_char" in location:
        _show_text(f"Passage: characters {location['start_char']}–{location['end_char']} (end exclusive)",
                   indent="    ")
    print()


def _show_reply(result: dict) -> None:
    """Format a copy for display; preserve the original API answer and saved JSON."""
    raw = result["answer"] or ""
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        parsed = None
    structured = (isinstance(parsed, dict) and set(parsed) == {"answer", "citations"}
                  and (parsed["answer"] is None or isinstance(parsed["answer"], str))
                  and isinstance(parsed["citations"], dict))
    if structured:
        print("\nAnswer\n------")
        _show_text(parsed["answer"] if parsed["answer"] is not None
                   else "Insufficient evidence in the retrieved sources to answer this question.")
        print("\nCitations\n---------")
        if not parsed["citations"]:
            print("None.\n")
        for marker, metadata in parsed["citations"].items():
            _show_citation(marker, metadata)
    else:
        # A partial or malformed answer must remain visible, not be repaired or
        # mistaken for a successful structured response by the terminal view.
        print(f"\nAssistant: {raw or '(No answer text returned.)'}")
    if result["status"] == "truncated":
        print("The reply reached the output-token limit and is incomplete.")
    stats = result["stats"]
    input_tokens = stats["input_tokens"] if stats["input_tokens"] is not None else "unknown"
    output_tokens = stats["output_tokens"] if stats["output_tokens"] is not None else "unknown"
    print("Statistics\n----------")
    print(f"Model: {stats['model'] or stats['requested_model']}")
    print(f"Answer tokens: {input_tokens} input / {output_tokens} output")
    times = []
    if stats.get("retrieval_elapsed_seconds") is not None:
        times.append(f"Search: {stats['retrieval_elapsed_seconds']:.2f}s")
    if stats.get("model_elapsed_seconds") is not None:
        times.append(f"Answering: {stats['model_elapsed_seconds']:.2f}s")
    times.append(f"Total: {stats['elapsed_seconds']:.2f}s")
    print(" | ".join(times))
    if result["response_log"]:
        print(f"Record: {result['response_log']}")
    print()


def _show_error(error: Exception) -> None:
    """Explain expected local input problems without printing arbitrary input records."""
    if isinstance(error, FileNotFoundError):
        print("File or instance not found. Check the path or instance ID.")
    elif isinstance(error, UnicodeError):
        print("The document must contain UTF-8 text.")
    elif isinstance(error, ValueError):
        print(f"Cannot complete the operation: {error}")
    elif isinstance(error, AnsweringError):
        print(f"Model request failed: {error}")
    elif isinstance(error, OSError):
        print("Cannot read or write the instance or source file. Check the path and permissions.")
    else:
        print(f"Operation failed ({type(error).__name__}). Check the instance logs.")


def main() -> int:
    """Own selection and cleanup, preserving stored data on exit or interruption."""
    instance = None
    try:
        instance = _select_instance()
        print(f"Instance: {instance.instance_id}")
        print(f"Location: {instance.path}")
        print(f"Documents: {instance.document_count}")
        _interact(instance)
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nLeaving the instance. Stored documents and logs are retained.")
        return 0
    except Exception as error:
        _show_error(error)
        return 1
    finally:
        if instance is not None:
            instance.close()


if __name__ == "__main__":
    raise SystemExit(main())
