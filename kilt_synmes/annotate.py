"""Annotation stage: LLM-in-the-loop multi-entity summarization over candidate triples.

Each annotator runs a task-decomposed Tree-of-Thought search (ToT4ES style) over the
candidate triples produced by `kilt_synmes.pipeline`, yielding one multi-entity
summary per annotator.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from tqdm import tqdm

from kilt_synmes.llm_backends import build_backend
from kilt_synmes.pipeline import load_jsonl, triple_to_text
from kilt_synmes.tot import (
    DEFAULT_OBJECTIVE_WEIGHTS,
    TASKS,
    HeuristicScorer,
    PromptFactory,
    ToTConfig,
    TaskDecomposedToT,
    aggregate_votes,
    extract_first_int,
)

MAX_STATES_PER_EVAL_CHUNK = 5


def availability_fn(
    owners: Sequence[str],
    triples: Sequence[Tuple[str, ...]],
    per_entity_limit: int | None,
):
    """Hard cap: an entity stops accepting triples once it reaches its quota."""

    def available(state: Tuple[int, ...]) -> List[int]:
        selected = {(owners[index], triples[index]) for index in state}
        unselected = [
            index for index in range(len(triples))
            if (owners[index], triples[index]) not in selected
        ]
        if per_entity_limit is None:
            return unselected
        used = Counter(owners[index] for index in state)
        return [index for index in unselected if used[owners[index]] < per_entity_limit]

    return available


def heuristic_thought_fn(scorer: HeuristicScorer, config: ToTConfig):
    def generate(task: str, state: Tuple[int, ...], available: Sequence[int]) -> List[int]:
        ranked = sorted(
            available,
            key=lambda index: (-scorer.objective_score(task, index, state), index),
        )
        return ranked[: config.n_candidates_per_task]

    return generate


def llm_thought_fn(backend, prompts: PromptFactory, scorer: HeuristicScorer, config: ToTConfig):
    fallback = heuristic_thought_fn(scorer, config)

    def generate(task: str, state: Tuple[int, ...], available: Sequence[int]) -> List[int]:
        prompt = prompts.task_prompt(task, state, available)
        outputs = backend.chat(
            [{"role": "user", "content": prompt}],
            temperature=config.thought_temperature,
            max_new_tokens=32,
            n=config.n_candidates_per_task,
        )
        allowed = set(available)
        indices = []
        for text in outputs:
            value = extract_first_int(text)
            if value is not None and (value - 1) in allowed:
                indices.append(value - 1)
        unique = list(dict.fromkeys(indices))
        return unique or fallback(task, state, available)

    return generate


def heuristic_eval_fn(scorer: HeuristicScorer, config: ToTConfig):
    def evaluate(states: Sequence[Tuple[int, ...]]) -> List[float]:
        return [scorer.state_score(state, config.objective_weights) for state in states]

    return evaluate


def llm_eval_fn(backend, prompts: PromptFactory, scorer: HeuristicScorer, config: ToTConfig):
    fallback = heuristic_eval_fn(scorer, config)
    cache: Dict[frozenset, float] = {}

    def evaluate(states: Sequence[Tuple[int, ...]]) -> List[float]:
        scores: List[float | None] = [cache.get(frozenset(state)) for state in states]
        pending = [position for position, score in enumerate(scores) if score is None]
        for chunk_start in range(0, len(pending), MAX_STATES_PER_EVAL_CHUNK):
            chunk = pending[chunk_start : chunk_start + MAX_STATES_PER_EVAL_CHUNK]
            chunk_states = [states[position] for position in chunk]
            outputs = backend.chat(
                [{"role": "user", "content": prompts.evaluation_prompt(chunk_states)}],
                temperature=config.eval_temperature,
                max_new_tokens=max(64, len(chunk_states) * 48),
                n=config.n_evals,
            )
            chunk_scores = aggregate_votes(len(chunk_states), outputs, config.objective_weights)
            if chunk_scores is None:
                chunk_scores = fallback(chunk_states)
            for position, score in zip(chunk, chunk_scores):
                scores[position] = score
                cache[frozenset(states[position])] = score
        return [score if score is not None else 0.0 for score in scores]

    return evaluate


def summarize(triples: Sequence[Sequence[str]], selected: Sequence[int]) -> str:
    return " ".join(triple_to_text(tuple(triples[index])) for index in selected)


def entity_coverage(
    triples: Sequence[Sequence[str]],
    topic_entities: Sequence[str],
    selected: Sequence[int],
) -> Dict[str, int]:
    coverage = {str(topic): 0 for topic in topic_entities}
    for head, _, tail in {tuple(triples[index]) for index in selected}:
        endpoints = {head.lower(), tail.lower()}
        for topic in coverage:
            if topic.lower() in endpoints:
                coverage[topic] += 1
    return coverage


def group_by_entity(
    owners: Sequence[str],
    topic_entities: Sequence[str],
    selected: Sequence[int],
    include_empty: bool = False,
) -> List[Tuple[str, List[int]]]:
    """Bucket selected candidates by seed entity, keeping topic-entity order."""
    groups: Dict[str, List[int]] = (
        {entity: [] for entity in topic_entities} if include_empty else {}
    )
    for index in selected:
        groups.setdefault(owners[index], []).append(index)
    ordered = [entity for entity in topic_entities if entity in groups]
    ordered += [entity for entity in groups if entity not in ordered]
    return [(entity, groups[entity]) for entity in ordered]


def mean_pairwise_jaccard(selections: Sequence[Sequence[int]]) -> float:
    pairs = [
        (set(selections[i]), set(selections[j]))
        for i in range(len(selections))
        for j in range(i + 1, len(selections))
    ]
    if not pairs:
        return 1.0
    scores = [len(left & right) / len(left | right) if (left | right) else 1.0 for left, right in pairs]
    return round(sum(scores) / len(scores), 4)


def annotate_record(
    record: dict,
    annotators: Sequence[dict],
    config: ToTConfig,
    progress: bool = False,
    per_entity_budget: bool = True,
    max_workers: int = 1,
    progress_callback: Callable[[dict], None] | None = None,
    answer_hints: Sequence[str] = (),
) -> dict:
    """Run every annotator over one retrieval record and collect its summaries."""
    triples = [tuple(triple) for triple in record["candidate_triples"]]
    provenance = record.get("provenance", [])
    owners = [item.get("topic_entity", "") for item in provenance] or [""] * len(triples)
    topic_entities = [str(topic) for topic in record.get("meta", {}).get("topic_entities", [])]
    question = record["question"]

    scorer = HeuristicScorer(triples, " ".join((question, *answer_hints)), topic_entities)
    prompts = PromptFactory(question, topic_entities, triples, owners, scorer, answer_hints)

    per_entity_limit = config.max_summary_len if per_entity_budget else None
    available_fn = availability_fn(owners, triples, per_entity_limit)
    candidates_by_owner = Counter(owner for owner, _ in set(zip(owners, triples)))
    max_steps = (
        sum(min(count, config.max_summary_len) for count in candidates_by_owner.values())
        if per_entity_budget
        else min(config.max_summary_len, sum(candidates_by_owner.values()))
    )
    workers = max(1, min(max_workers, len(annotators)))

    def run_annotator(annotator: dict):
        backend = annotator["backend"]
        if backend is None:
            thought_fn = heuristic_thought_fn(scorer, config)
            eval_fn = heuristic_eval_fn(scorer, config)
        else:
            thought_fn = llm_thought_fn(backend, prompts, scorer, config)
            eval_fn = llm_eval_fn(backend, prompts, scorer, config)

        search = TaskDecomposedToT(
            len(triples), thought_fn, eval_fn, config, available_fn, max_steps
        )
        with tqdm(
            total=max_steps,
            desc=f"{record['id']} {annotator['name']}",
            unit="triple",
            leave=False,
            disable=not progress or workers > 1,
        ) as bar:
            def on_step(step: int, total: int, value: float) -> None:
                bar.update(1)
                bar.set_postfix(value=f"{value:.3f}")
                if progress_callback:
                    progress_callback({
                        "type": "progress",
                        "annotator": annotator["name"],
                        "step": step,
                        "total": total,
                        "value": round(value, 4),
                    })

            return search.search(
                on_step=on_step
            )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_annotator, annotators))
    else:
        results = [run_annotator(annotator) for annotator in annotators]

    outputs = []
    selections = []
    for annotator, (best, trace) in zip(annotators, results):
        selected = list(best.state)
        selections.append(selected)
        grouped = group_by_entity(owners, topic_entities, selected, include_empty=per_entity_budget)
        ordered = [index for _, indices in grouped for index in indices]
        counts = {entity: len(indices) for entity, indices in grouped}
        shortfalls = {
            entity: config.max_summary_len - counts[entity]
            for entity in topic_entities
            if counts.get(entity, 0) < config.max_summary_len
        } if per_entity_budget else {}
        outputs.append(
            {
                "answer": summarize(triples, ordered),
                "provenance": [provenance[index] for index in ordered if index < len(provenance)],
                "summary_by_entity": [
                    {
                        "topic_entity": entity,
                        "answer": summarize(triples, indices),
                        "candidate_indices": indices,
                        "triples": [list(triples[index]) for index in indices],
                    }
                    for entity, indices in grouped
                ],
                "meta": {
                    "annotator": annotator["name"],
                    "model": annotator["model"],
                    "seed": annotator["seed"],
                    "selected_candidate_indices": ordered,
                    "selected_triples": [list(triples[index]) for index in ordered],
                    "selection_order": selected,
                    "value": round(best.value, 4),
                    "entity_coverage": entity_coverage(triples, topic_entities, selected),
                    "triples_per_seed_entity": counts,
                    "shortfall_by_seed_entity": shortfalls,
                    "search_trace": trace,
                },
            }
        )

    return {
        "id": record["id"],
        "input": question,
        "output": outputs,
        "meta": {
            "graph_id": record.get("meta", {}).get("graph_id"),
            "topic_entities": topic_entities,
            "candidate_count": len(triples),
            "annotators": [annotator["name"] for annotator in annotators],
            "annotator_models": [annotator["model"] for annotator in annotators],
            "max_summary_len": config.max_summary_len,
            "budget_scope": "per-entity" if per_entity_budget else "total",
            "max_summary_triples": max_steps,
            "objective_weights": config.objective_weights,
            "thought_temperature": config.thought_temperature,
            "eval_temperature": config.eval_temperature,
            "breadth_limit": config.breadth_limit,
            "n_candidates_per_task": config.n_candidates_per_task,
            "n_evals": config.n_evals,
            "tasks": list(TASKS),
            "annotator_agreement": mean_pairwise_jaccard(selections),
        },
    }


def parse_ollama_options(pairs: Sequence[str] | None) -> Dict[str, object]:
    options: Dict[str, object] = {}
    for pair in pairs or []:
        key, separator, raw = pair.partition("=")
        if not separator:
            raise ValueError(f"--ollama-option expects key=value, got {pair!r}")
        value: object = raw
        for caster in (int, float):
            try:
                value = caster(raw)
                break
            except ValueError:
                continue
        options[key.strip()] = value
    return options


def build_annotators(
    count: int,
    default_model: str,
    model_overrides: Sequence[str] | None,
    seed: int,
    ollama_url: str,
    ollama_options: Dict[str, object] | None = None,
    url_overrides: Sequence[str] | None = None,
    vllm_url: str = "http://localhost:8000/v1",
) -> List[dict]:
    overrides = list(model_overrides or [])
    if overrides and len(overrides) not in (1, count):
        raise ValueError("--annotator-model must be given once or once per annotator")
    urls = list(url_overrides or [])
    if urls and len(urls) not in (1, count):
        raise ValueError("--annotator-url must be given once or once per annotator")
    annotators = []
    backends: Dict[Tuple[str, int, str], object] = {}
    for position in range(count):
        model = overrides[position] if len(overrides) == count else (overrides[0] if overrides else default_model)
        default_url = vllm_url if model.startswith("vllm:") else ollama_url
        url = urls[position] if len(urls) == count else (urls[0] if urls else default_url)
        annotator_seed = seed + position
        key = (model, annotator_seed, url)
        if key not in backends:
            backends[key] = build_backend(
                model, seed=annotator_seed, ollama_url=url, ollama_options=ollama_options,
                vllm_url=url,
            )
        annotators.append(
            {
                "name": f"annotator-{position + 1}",
                "model": model,
                "seed": annotator_seed,
                "backend": backends[key],
            }
        )
    return annotators


def describe_config(config: ToTConfig, budget_scope: str) -> str:
    return "\n".join(
        [
            f"budget       : {config.max_summary_len} triples {budget_scope}",
            f"search       : beam={config.breadth_limit}, "
            f"{config.n_candidates_per_task} thoughts/task, {config.n_evals} eval votes",
            f"weights      : {config.objective_weights}",
        ]
    )


def describe_backends(annotators: Sequence[dict]) -> str:
    lines = []
    for annotator in annotators:
        backend = annotator["backend"]
        where = "in-process heuristic scorer (CPU, no LLM)"
        if backend is not None:
            try:
                where = backend.describe()
            except Exception as error:  # diagnostics must never abort a run
                where = f"{type(backend).__name__} (probe failed: {error})"
        lines.append(f"{annotator['name']}  : {annotator['model']} -> {where}")
    return "\n".join(lines)


def completed_counts(target: Path) -> Counter:
    """Count ids already written, removing only a truncated final line.

    Record ids are not unique (one graph yields several questions), so resume
    counts occurrences instead of deduplicating.
    """
    if not target.is_file():
        return Counter()
    counts: Counter = Counter()
    with target.open("rb") as handle:
        lines = handle.readlines()
    truncate_at = None
    offset = 0
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                truncate_at = offset
                break
            raise ValueError(f"Invalid JSON in {target} at line {index + 1}; output was not changed") from error
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError(f"Missing record id in {target} at line {index + 1}; output was not changed")
        try:
            counts[record["id"]] += 1
        except TypeError as error:
            raise ValueError(f"Invalid record id in {target} at line {index + 1}; output was not changed") from error
        offset += len(line)
    if truncate_at is not None:
        print(f"{target.name}: removing incomplete final line before resuming")
        with target.open("r+b") as handle:
            handle.truncate(truncate_at)
    elif lines and not lines[-1].endswith(b"\n"):
        with target.open("ab") as handle:
            handle.write(b"\n")
    return counts


def annotate_dataset(
    input_path: Path,
    output_path: Path,
    annotators: Sequence[dict],
    config: ToTConfig,
    limit: int | None = None,
    progress: bool = False,
    per_entity_budget: bool = True,
    max_workers: int = 1,
    resume: bool = True,
) -> int:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Retrieval input does not exist: {input_path}. "
            "Run kilt_synmes.pipeline first to produce candidate-triple records."
        )
    paths = sorted(input_path.glob("*.jsonl")) if input_path.is_dir() else [input_path]
    if not paths:
        raise FileNotFoundError(f"No retrieval JSONL files found in {input_path}")

    if input_path.is_dir() or output_path.suffix != ".jsonl":
        output_path.mkdir(parents=True, exist_ok=True)
        targets = [output_path / path.name for path in paths]
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        targets = [output_path]

    count = 0
    for path, target in zip(paths, targets):
        records = list(load_jsonl(path))
        if limit is not None:
            records = records[:limit]
        done = completed_counts(target) if resume else Counter()
        written = sum(done.values())
        pending = []
        for record in records:
            if done[record["id"]] > 0:
                done[record["id"]] -= 1
            else:
                pending.append(record)
        if written:
            print(f"{target.name}: resuming, {written} done, {len(pending)} left")
        with target.open("a" if resume else "w", encoding="utf-8") as handle:
            for record in tqdm(
                pending, desc=path.name, unit="record", disable=not progress
            ):
                line = json.dumps(
                    annotate_record(
                        record, annotators, config, progress, per_entity_budget, max_workers
                    ),
                    ensure_ascii=False,
                )
                handle.write(line + "\n")
                handle.flush()
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Retrieval JSONL file or directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--annotators",
        type=int,
        default=None,
        help="Number of LLM annotators (default: 3, or the number of --annotator-model flags)",
    )
    parser.add_argument(
        "--model",
        default="heuristic",
        help="Backend spec: 'heuristic', 'ollama:<model>', 'vllm:<model>', or '[hf:]<model>'",
    )
    parser.add_argument(
        "--annotator-model",
        action="append",
        default=None,
        help="Per-annotator backend spec; repeat once per annotator to mix models",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1", help="vLLM API base URL")
    parser.add_argument(
        "--annotator-url",
        action="append",
        default=None,
        help="Per-annotator Ollama or vLLM URL; repeat once per annotator to spread over servers",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Annotators to run concurrently; use with --annotator-url to keep GPUs busy",
    )
    parser.add_argument(
        "--ollama-option",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Ollama generation option, e.g. num_ctx=8192; repeat for several",
    )
    parser.add_argument("--max-summary-len", type=int, default=5)
    parser.add_argument(
        "--budget-scope",
        choices=["per-entity", "total"],
        default="per-entity",
        help="Whether --max-summary-len caps triples per topic entity or for the whole summary",
    )
    parser.add_argument("--n-candidates-per-task", type=int, default=2)
    parser.add_argument("--n-evals", type=int, default=3)
    parser.add_argument("--breadth-limit", type=int, default=3)
    parser.add_argument("--prune-keep-multiplier", type=float, default=1.5)
    parser.add_argument("--thought-temperature", type=float, default=0.8)
    parser.add_argument("--eval-temperature", type=float, default=0.3)
    parser.add_argument("--w-relatedness", type=float, default=DEFAULT_OBJECTIVE_WEIGHTS["relatedness"])
    parser.add_argument("--w-informativeness", type=float, default=DEFAULT_OBJECTIVE_WEIGHTS["informativeness"])
    parser.add_argument("--w-coverage", type=float, default=DEFAULT_OBJECTIVE_WEIGHTS["coverage"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Skip records already present in the output and append to it (default)",
    )
    output_mode.add_argument(
        "--overwrite",
        dest="resume",
        action="store_false",
        help="Discard existing output and rerun all records",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars")
    args = parser.parse_args()

    overrides = args.annotator_model or []
    annotator_count = args.annotators if args.annotators is not None else (len(overrides) or 3)

    if annotator_count < 1 or args.max_summary_len < 1 or args.breadth_limit < 1:
        parser.error("--annotators, --max-summary-len, and --breadth-limit must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    weight_total = args.w_relatedness + args.w_informativeness + args.w_coverage
    if weight_total <= 0:
        parser.error("objective weights must sum to a positive value")

    config = ToTConfig(
        max_summary_len=args.max_summary_len,
        n_candidates_per_task=args.n_candidates_per_task,
        n_evals=args.n_evals,
        breadth_limit=args.breadth_limit,
        prune_keep_multiplier=args.prune_keep_multiplier,
        thought_temperature=args.thought_temperature,
        eval_temperature=args.eval_temperature,
        objective_weights={
            "relatedness": args.w_relatedness / weight_total,
            "informativeness": args.w_informativeness / weight_total,
            "coverage": args.w_coverage / weight_total,
        },
    )

    annotators = build_annotators(
        annotator_count,
        args.model,
        args.annotator_model,
        args.seed,
        args.ollama_url,
        parse_ollama_options(args.ollama_option),
        args.annotator_url,
        args.vllm_url,
    )
    print(f"input        : {args.input}")
    print(f"output       : {args.output}")
    print(describe_config(config, args.budget_scope))
    print(describe_backends(annotators))

    started = time.monotonic()
    count = annotate_dataset(
        args.input,
        args.output,
        annotators,
        config,
        args.limit,
        not args.no_progress,
        args.budget_scope == "per-entity",
        args.max_workers,
        args.resume,
    )
    elapsed = time.monotonic() - started
    print("after run:")
    print(describe_backends(annotators))
    print(
        f"Annotated {count} records with {len(annotators)} annotators into {args.output} "
        f"in {elapsed:.1f}s ({elapsed / max(count, 1):.1f}s per record)"
    )


if __name__ == "__main__":
    main()
