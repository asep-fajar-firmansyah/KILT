import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from kilt_synmes.annotate import (
    annotate_dataset,
    annotate_record,
    build_annotators,
    main,
    mean_pairwise_jaccard,
)
from kilt_synmes.pipeline import build_retrieval_record
from kilt_synmes.llm_backends import VLLMChat
from kilt_synmes.tot import (
    HeuristicScorer,
    ToTConfig,
    aggregate_votes,
    extract_json_objects,
    semantic_role,
)


def retrieval_record() -> dict:
    triples = [
        ["Entity A", "people.person.profession", "Lawyer"],
        ["Entity A", "common.topic.subject_of", "Article"],
        ["Entity B", "business.business_operation.industry", "Law"],
        ["Entity B", "location.location.containedby", "United States"],
        ["Entity A", "people.person.place_of_birth", "Boston"],
    ]
    owners = ["Entity A", "Entity A", "Entity B", "Entity B", "Entity A"]
    return {
        "id": "m3gqa-1",
        "question": "Which entity practises law in the United States?",
        "candidate_triples": triples,
        "provenance": [
            {
                "source_id": f"m3gqa-1-edge-{index}",
                "source_type": "structured_graph",
                "triple_index": index,
                "topic_entity": owners[index],
                "triple": triple,
            }
            for index, triple in enumerate(triples)
        ],
        "meta": {"graph_id": 1, "topic_entities": ["Entity A", "Entity B"]},
    }


class ScriptedBackend:
    """Returns a fixed index per task and constant evaluation scores."""

    def __init__(self, indices):
        self.indices = indices
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_new_tokens=512, n=1):
        prompt = messages[0]["content"]
        self.calls += 1
        if prompt.startswith("EVALUATE"):
            count = prompt.count("SUMMARY ")
            entries = ", ".join(
                f'{{"idx": {i}, "relatedness": 0.8, "informativeness": 0.7, "coverage": 0.6}}'
                for i in range(count)
            )
            return [f"[{entries}]"] * n
        for task, index in self.indices.items():
            if task.upper() in prompt:
                return [str(index)] * n
        return ["1"] * n


class TestVLLMBackend(unittest.TestCase):
    def test_chat_sends_openai_request_and_returns_all_choices(self):
        response = {
            "choices": [
                {"message": {"content": " first "}},
                {"message": {"content": "second"}},
            ]
        }
        with patch.dict("os.environ", {"VLLM_API_KEY": "test-key"}), patch(
            "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(response).encode())
        ) as urlopen:
            backend = VLLMChat("model/name", "http://127.0.0.1:8011/v1/", seed=43)
            result = backend.chat([{"role": "user", "content": "test"}], 0.3, 64, 2)

        self.assertEqual(result, ["first", "second"])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8011/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(json.loads(request.data), {
            "model": "model/name",
            "messages": [{"role": "user", "content": "test"}],
            "temperature": 0.3,
            "max_tokens": 64,
            "n": 2,
            "seed": 43,
            "stream": False,
        })

    def test_errors_are_reported(self):
        backend = VLLMChat("model/name")
        error = urllib.error.HTTPError(
            "http://localhost:8000/v1/chat/completions", 404, "Not Found",
            {}, io.BytesIO(b"model not found"),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "404.*model not found"):
                backend.chat([{"role": "user", "content": "test"}])
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"choices": []}')):
            with self.assertRaisesRegex(RuntimeError, "expected 1 text responses"):
                backend.chat([{"role": "user", "content": "test"}])

    def test_annotator_url_override_and_default(self):
        annotators = build_annotators(
            2, "heuristic", ["vllm:model/name", "ollama:other"], 42,
            "http://localhost:11434", url_overrides=["http://127.0.0.1:8011/v1", "http://localhost:11435"],
        )
        self.assertEqual(annotators[0]["backend"].base_url, "http://127.0.0.1:8011/v1")
        self.assertEqual(annotators[1]["backend"].base_url, "http://localhost:11435")
        self.assertEqual(annotators[0]["backend"].seed, 42)
        default = build_annotators(1, "vllm:model/name", None, 42, "http://localhost:11434")
        self.assertEqual(default[0]["backend"].base_url, "http://localhost:8000/v1")

    def test_cli_writes_annotation_using_vllm(self):
        requests = []

        def respond(request, timeout):
            payload = json.loads(request.data)
            requests.append((request.full_url, payload))
            prompt = payload["messages"][0]["content"]
            if prompt.startswith("EVALUATE"):
                count = prompt.count("SUMMARY ")
                content = json.dumps([
                    {"idx": i, "relatedness": 0.8, "informativeness": 0.7, "coverage": 0.6}
                    for i in range(count)
                ])
            else:
                content = "1"
            body = {"choices": [{"message": {"content": content}} for _ in range(payload["n"])]}
            return io.BytesIO(json.dumps(body).encode())

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.jsonl"
            output_path = Path(directory) / "output.jsonl"
            input_path.write_text(json.dumps(retrieval_record()) + "\n", encoding="utf-8")
            args = [
                "annotate", "--input", str(input_path), "--output", str(output_path),
                "--annotator-model", "vllm:model/name", "--annotator-url", "http://127.0.0.1:8011/v1",
                "--max-summary-len", "1", "--budget-scope", "total",
                "--breadth-limit", "1", "--n-evals", "1", "--no-progress",
            ]
            with patch("sys.argv", args), patch("urllib.request.urlopen", side_effect=respond):
                main()
            output = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(output["output"][0]["meta"]["model"], "vllm:model/name")
        self.assertTrue(output["output"][0]["provenance"])
        self.assertTrue(any(payload["messages"][0]["content"].startswith("EVALUATE") for _, payload in requests))
        self.assertTrue(all(url == "http://127.0.0.1:8011/v1/chat/completions" for url, _ in requests))


class TestSynMESAnnotation(unittest.TestCase):
    def setUp(self):
        self.record = retrieval_record()
        self.config = ToTConfig(max_summary_len=3, n_candidates_per_task=2, n_evals=1)

    def test_heuristic_annotators_produce_one_summary_each(self):
        annotators = build_annotators(3, "heuristic", None, seed=42, ollama_url="http://localhost:11434")

        output = annotate_record(self.record, annotators, self.config)

        self.assertEqual(len(output["output"]), 3)
        self.assertEqual(output["meta"]["annotators"], ["annotator-1", "annotator-2", "annotator-3"])
        self.assertEqual(output["meta"]["budget_scope"], "per-entity")
        for summary in output["output"]:
            per_entity = summary["meta"]["triples_per_seed_entity"]
            self.assertTrue(all(count <= 3 for count in per_entity.values()))
            self.assertEqual(len(summary["provenance"]), len(summary["meta"]["selected_triples"]))
            self.assertTrue(summary["answer"].strip())

    def test_per_entity_budget_caps_each_entity(self):
        config = ToTConfig(max_summary_len=2, n_candidates_per_task=2, n_evals=1)
        annotators = build_annotators(1, "heuristic", None, seed=42, ollama_url="http://localhost:11434")

        summary = annotate_record(self.record, annotators, config)["output"][0]

        per_entity = summary["meta"]["triples_per_seed_entity"]
        self.assertEqual(sorted(per_entity.values()), [2, 2])
        self.assertEqual(len(summary["meta"]["selected_candidate_indices"]), 4)

    def test_shared_graph_triples_fill_each_entity_without_duplicates(self):
        graph = [("A", "connected_to", "B")]
        graph += [("A", f"relation_{i}", f"A{i}") for i in range(4)]
        graph += [("B", f"relation_{i}", f"B{i}") for i in range(4)]
        record = {
            "graph_id": 18,
            "question": "How are A and B connected?",
            "topic_entities": ["A", "B"],
            "edges": [["A", "connected_to", "B"]],
        }
        retrieval = build_retrieval_record(record, max_evidence=5, full_graph=graph)
        annotators = [
            {"name": "annotator-1", "model": "scripted", "seed": 0, "backend": ScriptedBackend({})}
        ]
        config = ToTConfig(max_summary_len=5, n_candidates_per_task=2, n_evals=1)

        summary = annotate_record(retrieval, annotators, config)["output"][0]

        groups = {group["topic_entity"]: group["triples"] for group in summary["summary_by_entity"]}
        self.assertEqual(set(groups), {"A", "B"})
        for triples in groups.values():
            self.assertEqual(len(triples), 5)
            self.assertEqual(len({tuple(triple) for triple in triples}), 5)
            self.assertIn(["A", "connected_to", "B"], triples)
        self.assertEqual(summary["meta"]["triples_per_seed_entity"], {"A": 5, "B": 5})
        self.assertEqual(summary["meta"]["shortfall_by_seed_entity"], {})

    def test_shortfalls_include_zero_candidate_topics_and_exclude_duplicate_triples(self):
        record = {
            "id": "short",
            "question": "What connects A?",
            "candidate_triples": [["A", "relation", "X"], ["A", "relation", "X"]],
            "provenance": [{"topic_entity": "A"}, {"topic_entity": "A"}],
            "meta": {"topic_entities": ["A", "B"]},
        }
        annotators = build_annotators(1, "heuristic", None, 42, "http://localhost:11434")
        config = ToTConfig(max_summary_len=5, n_candidates_per_task=2, n_evals=1)

        summary = annotate_record(record, annotators, config)["output"][0]

        self.assertEqual([len(group["triples"]) for group in summary["summary_by_entity"]], [1, 0])
        self.assertEqual(summary["meta"]["triples_per_seed_entity"], {"A": 1, "B": 0})
        self.assertEqual(summary["meta"]["shortfall_by_seed_entity"], {"A": 4, "B": 5})

    def test_total_budget_scope_caps_whole_summary(self):
        annotators = build_annotators(1, "heuristic", None, seed=42, ollama_url="http://localhost:11434")

        output = annotate_record(self.record, annotators, self.config, per_entity_budget=False)

        self.assertEqual(output["meta"]["budget_scope"], "total")
        self.assertEqual(len(output["output"][0]["meta"]["selected_candidate_indices"]), 3)

    def test_summary_is_grouped_per_topic_entity(self):
        annotators = build_annotators(1, "heuristic", None, seed=42, ollama_url="http://localhost:11434")

        summary = annotate_record(self.record, annotators, self.config)["output"][0]
        groups = summary["summary_by_entity"]

        self.assertEqual([group["topic_entity"] for group in groups], ["Entity A", "Entity B"])
        grouped_indices = [index for group in groups for index in group["candidate_indices"]]
        self.assertEqual(grouped_indices, summary["meta"]["selected_candidate_indices"])
        self.assertEqual(
            [item["topic_entity"] for item in summary["provenance"]],
            [group["topic_entity"] for group in groups for _ in group["candidate_indices"]],
        )
        self.assertEqual(sorted(summary["meta"]["selection_order"]), sorted(grouped_indices))

    def test_summary_covers_every_topic_entity(self):
        annotators = build_annotators(1, "heuristic", None, seed=7, ollama_url="http://localhost:11434")

        summary = annotate_record(self.record, annotators, self.config)["output"][0]

        self.assertTrue(all(count > 0 for count in summary["meta"]["entity_coverage"].values()))

    def test_llm_backend_thoughts_drive_selection(self):
        backend = ScriptedBackend({"relatedness": 1, "informativeness": 3, "coverage": 4})
        annotators = [{"name": "annotator-1", "model": "scripted", "seed": 0, "backend": backend}]

        summary = annotate_record(self.record, annotators, self.config)["output"][0]

        self.assertIn(summary["meta"]["selected_candidate_indices"][0], {0, 2, 3})
        self.assertGreater(backend.calls, 0)

    def test_unparsable_backend_output_falls_back_to_heuristics(self):
        class GarbageBackend:
            def chat(self, messages, temperature=0.0, max_new_tokens=512, n=1):
                return ["I cannot decide."] * n

        annotators = [{"name": "annotator-1", "model": "garbage", "seed": 0, "backend": GarbageBackend()}]

        summary = annotate_record(self.record, annotators, self.config, per_entity_budget=False)["output"][0]

        self.assertEqual(len(summary["meta"]["selected_candidate_indices"]), 3)

    def test_annotator_agreement_uses_mean_pairwise_jaccard(self):
        self.assertEqual(mean_pairwise_jaccard([[1, 2], [1, 2]]), 1.0)
        self.assertAlmostEqual(mean_pairwise_jaccard([[1, 2], [2, 3]]), 0.3333, places=4)

    def test_resume_skips_written_records_and_drops_truncated_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            with source.open("w", encoding="utf-8") as handle:
                for index in range(3):
                    handle.write(json.dumps({**self.record, "id": f"rec-{index}"}) + "\n")
            target = Path(directory) / "out.jsonl"
            annotators = build_annotators(1, "heuristic", None, 42, "http://localhost:11434")

            annotate_dataset(source, target, annotators, self.config, limit=2)
            with target.open("a", encoding="utf-8") as handle:
                handle.write('{"id": "rec-2", "input": "trunca')

            written = annotate_dataset(source, target, annotators, self.config)

            self.assertEqual(written, 1)
            ids = [json.loads(line)["id"] for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ids, ["rec-0", "rec-1", "rec-2"])

    def test_resume_counts_repeated_ids_instead_of_deduplicating(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            with source.open("w", encoding="utf-8") as handle:
                for _ in range(3):
                    handle.write(json.dumps({**self.record, "id": "shared"}) + "\n")
            target = Path(directory) / "out.jsonl"
            annotators = build_annotators(1, "heuristic", None, 42, "http://localhost:11434")

            annotate_dataset(source, target, annotators, self.config, limit=1)
            written = annotate_dataset(source, target, annotators, self.config, resume=True)

            self.assertEqual(written, 2)
            self.assertEqual(len(target.read_text(encoding="utf-8").splitlines()), 3)

    def test_cli_resumes_by_default_and_overwrites_only_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            target = Path(directory) / "out.jsonl"
            source.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
            args = [
                "annotate", "--input", str(source), "--output", str(target),
                "--annotators", "1", "--max-summary-len", "1", "--no-progress",
            ]
            with patch("sys.argv", args):
                main()
            original = target.read_text(encoding="utf-8")
            with patch("sys.argv", args), patch(
                "kilt_synmes.annotate.annotate_record", side_effect=AssertionError("should resume")
            ):
                main()
            self.assertEqual(target.read_text(encoding="utf-8"), original)

            changed = dict(self.record, question="A different question")
            source.write_text(json.dumps(changed) + "\n", encoding="utf-8")
            with patch("sys.argv", args + ["--overwrite"]):
                main()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["input"], "A different question")

    def test_resume_rejects_malformed_complete_line_without_changing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            target = Path(directory) / "out.jsonl"
            source.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
            original = '{"id":"existing"}\ninvalid\n'
            target.write_text(original, encoding="utf-8")
            annotators = build_annotators(1, "heuristic", None, 42, "http://localhost:11434")
            with self.assertRaisesRegex(ValueError, "Invalid JSON.*line 2"):
                annotate_dataset(source, target, annotators, self.config)
            self.assertEqual(target.read_text(encoding="utf-8"), original)

    def test_aggregate_votes_parses_fenced_json(self):
        raw = '```json\n[{"idx": 0, "relatedness": 1.0, "informativeness": 1.0, "coverage": 1.0}]\n```'

        scores = aggregate_votes(1, [raw], {"relatedness": 0.4, "informativeness": 0.4, "coverage": 0.2})

        self.assertEqual(scores, [1.0])
        self.assertEqual(extract_json_objects("no json here"), [])
        self.assertIsNone(aggregate_votes(1, ["no json here"], {"relatedness": 1.0, "informativeness": 0.0, "coverage": 0.0}))

    def test_heuristic_scorer_rewards_novel_roles_and_entities(self):
        triples = [tuple(triple) for triple in self.record["candidate_triples"]]
        scorer = HeuristicScorer(triples, self.record["question"], ["Entity A", "Entity B"])

        self.assertEqual(semantic_role("location.location.containedby"), "location")
        self.assertGreater(scorer.coverage(2, [0]), scorer.coverage(1, [0]))


if __name__ == "__main__":
    unittest.main()
