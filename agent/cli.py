"""Interactive instance selection and file ingestion through the public agent API.

Run from the project root with: .venv/bin/python -m agent.cli
Switch between /ingest and /ask within the selected instance. Each question
is independent: prepare or reuse the instance's search indexes, retrieve source
passages, and answer using the shared LLM provider.
"""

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


def _show_ask_help() -> None:
    """Explain independent questions, source retrieval and automatic index preparation."""
    print("Ask mode: enter a question about this instance's documents.")
    print("Each question is independent; previous questions and answers are not included.")
    print("The configured LLM plans source-linked searches; BM25 + mLateOn retrieves the passages.")
    print("The LLM then answers from those passages. Invalid plans use the original-question search.")
    print("Search indexes are prepared when needed and reused for later questions.")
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
            mode = "ask"
            _show_ask_help()
            continue
        if mode == "ask":
            # The CLI does not construct prompts or choose providers. Answering
            # owns those stages, and questions never fall through to ingestion.
            try:
                result = instance.ask(entered)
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


def _show_reply(result: dict) -> None:
    """Display the public answer and statistics without depending on provider details."""
    print(f"Assistant: {result['answer'] or '(No answer text returned.)'}")
    if result["status"] == "truncated":
        print("The reply reached the output-token limit and is incomplete.")
    stats = result["stats"]
    input_tokens = stats["input_tokens"] if stats["input_tokens"] is not None else "unknown"
    output_tokens = stats["output_tokens"] if stats["output_tokens"] is not None else "unknown"
    print(f"Model: {stats['model'] or stats['requested_model']}; "
          f"answer tokens: {input_tokens} input / {output_tokens} output; "
          f"time: {stats['elapsed_seconds']:.2f}s")
    if result["response_log"]:
        print(f"Record: {result['response_log']}")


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
