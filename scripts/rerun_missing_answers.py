"""Find and rerun annotation records where not all gold answers are present."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kilt_synmes.evaluate import (  # noqa: E402
    evaluate_annotation,
    evaluate_record,
    index_gold_questions,
    read_records,
)
from kilt_synmes.viewer import rerun_record, write_records_atomically  # noqa: E402


def rerun_until_answers_present(
    annotation_path: Path,
    retrieval_path: Path,
    gold_path: Path,
    annotation_index: int,
    record_id: str,
    max_attempts: int,
    progress_callback=None,
    model_override: str | None = None,
    ollama_url: str = "http://localhost:11434",
    vllm_url: str = "http://localhost:8000/v1",
) -> dict:
    result = evaluate_annotation(annotation_path, gold_path, annotation_index)["record"]
    present_answers = set(result["present_answers"])

    for attempt in range(1, max_attempts + 1):
        previous_records = read_records(annotation_path)
        print(
            f"Attempt {attempt}/{max_attempts} for index={annotation_index} id={record_id}; "
            f"target_answers={result['missing_answers']}"
        )
        version = rerun_record(
            annotation_path,
            retrieval_path,
            annotation_index,
            progress_callback=progress_callback,
            model_override=model_override,
            ollama_url=ollama_url,
            vllm_url=vllm_url,
            answer_hints=result["missing_answers"],
        )
        updated = evaluate_annotation(annotation_path, gold_path, annotation_index)["record"]
        updated_present = set(updated["present_answers"])
        if not present_answers < updated_present:
            write_records_atomically(annotation_path, previous_records)
            print(
                f"No improvement on attempt {attempt}; keeping version with "
                f"present_answers={sorted(present_answers)} (attempted version={version})."
            )
            break

        result = updated
        present_answers = updated_present
        print(
            f"Reran index={annotation_index} id={record_id}; version={version}; "
            f"all_answers_present={result['all_answers_present']}; "
            f"missing_answers={result['missing_answers']}"
        )
        if result["all_answers_present"] == 1:
            break

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--retrieval", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument(
        "--model",
        help="Override the saved backend, e.g. ollama:qwen3, hf:org/model, or heuristic",
    )
    parser.add_argument(
        "--index",
        type=int,
        help="Only check and rerun this zero-based annotation record index",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum feedback-guided attempts per record (default: 3)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://localhost:8000/v1",
        help="vLLM OpenAI-compatible API base URL (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List matching records without rerunning them"
    )
    parser.add_argument(
        "--yes", action="store_true", help="Rerun without asking for confirmation"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print model and annotation-step progress"
    )
    args = parser.parse_args()
    if args.index is not None and args.index < 0:
        parser.error("--index must be nonnegative")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")

    records = read_records(args.annotations)
    gold_by_question = index_gold_questions(args.gold)
    targets = []
    for index, record in enumerate(records):
        if args.index is not None and index != args.index:
            continue
        result = evaluate_record(record, gold_by_question, index)
        if result and result["all_answers_present"] == 0:
            targets.append((index, result["id"], result["missing_answers"]))

    if not targets:
        print("No records with all_answers_present=0 were found.")
        return 0

    print(f"Found {len(targets)} record(s):")
    for index, record_id, missing_answers in targets:
        print(f"index={index} id={record_id} missing_answers={missing_answers}")

    if args.dry_run:
        return 0
    print(
        "Feedback retries send the listed gold answers to the model as selection hints; "
        "this is answer-targeted repair, not independent evaluation."
    )
    if not args.yes:
        try:
            confirmed = input("Rerun these records? [y/N] ").strip().lower() in {"y", "yes"}
        except EOFError:
            confirmed = False
        if not confirmed:
            print("No records rerun.")
            return 0

    failures = 0
    unresolved = 0
    for index, record_id, _ in targets:
        try:
            progress_callback = None
            if args.verbose:
                print(
                    f"Starting rerun for index={index} id={record_id}...",
                    file=sys.stderr,
                    flush=True,
                )

                def progress_callback(event: dict) -> None:
                    if event.get("type") == "progress":
                        message = (
                            f"{event.get('annotator', 'annotator')} "
                            f"step {event.get('step')}/{event.get('total')} "
                            f"value={event.get('value')}"
                        )
                    else:
                        message = str(event.get("message", event))
                    print(message, file=sys.stderr, flush=True)

            result = rerun_until_answers_present(
                args.annotations,
                args.retrieval,
                args.gold,
                index,
                record_id,
                args.max_attempts,
                progress_callback=progress_callback,
                model_override=args.model,
                ollama_url=args.ollama_url,
                vllm_url=args.vllm_url,
            )
            if result["all_answers_present"] != 1:
                unresolved += 1
                print(
                    f"Unresolved index={index} id={record_id}; "
                    f"missing_answers={result['missing_answers']}"
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            failures += 1
            print(f"Failed index={index} id={record_id}: {error}", file=sys.stderr)

    return 1 if failures or unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())