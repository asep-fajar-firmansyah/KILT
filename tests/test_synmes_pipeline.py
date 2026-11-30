import json
import tempfile
import unittest
from pathlib import Path

from kilt_synmes.pipeline import (
    build_retrieval_record,
    assign_initial_triples,
    load_graphs_from_directory,
    map_reasoning_triples_to_topics,
    map_triples_to_topics,
    positive_int_or_unlimited,
    select_topk_by_entity,
    triple_rank_score,
)
from kilt_synmes.visualize import render_html


class TestSynMESPipeline(unittest.TestCase):
    def test_retrieval_selects_per_seed_evidence_and_deduplicates(self):
        record = {
            "graph_id": 7,
            "question": "Which city connects the entities?",
            "answer": "City X",
            "answer_entities": ["City X"],
            "topic_entities": ["Entity A", "Entity B"],
            "edges": [
                ["Entity A", "related_to", "City X"],
                ["Entity B", "related_to", "City X"],
                ["Entity A", "has_type", "Person"],
            ],
        }

        full_graph = [
            ("Entity A", "related_to", "City X"),
            ("Entity A", "has_type", "Person"),
            ("Entity B", "related_to", "City X"),
            ("Entity B", "located_in", "City Y"),
        ]
        output = build_retrieval_record(record, max_evidence=10, full_graph=full_graph)

        self.assertEqual(output["id"], "m3gqa-7")
        self.assertEqual(len(output["provenance"]), 4)
        self.assertEqual(output["provenance"][0]["source_type"], "structured_graph")
        self.assertEqual(output["meta"]["max_evidence_per_topic"], 10)
        self.assertTrue(output["meta"]["retrieved_from_full_graph"])

    def test_shared_direct_triple_is_available_to_each_topic_once(self):
        record = {
            "graph_id": 18,
            "question": "How are A and B connected?",
            "topic_entities": ["A", "B"],
            "edges": [["A", "connected_to", "B"]],
        }
        graph = [("A", "connected_to", "B")]

        output = build_retrieval_record(record, max_evidence=5, full_graph=graph)

        self.assertEqual(output["candidate_triples"], [["A", "connected_to", "B"]] * 2)
        self.assertEqual([item["topic_entity"] for item in output["provenance"]], ["A", "B"])
        self.assertEqual(output["provenance"][0]["source_id"], output["provenance"][1]["source_id"])

    def test_retrieval_uses_reasoning_path_candidates(self):
        record = {
            "graph_id": 8,
            "question": "How are the entities connected?",
            "topic_entities": ["Entity A"],
            "edges": [],
            "reasoning_path": [["Entity A", "connected_to", "Entity B"]],
        }

        output = build_retrieval_record(record, max_evidence=1)

        self.assertEqual(
            output["provenance"][0]["triple"],
            ["Entity A", "connected_to", "Entity B"],
        )
        self.assertEqual(output["meta"]["candidate_sources"]["reasoning_path"], 1)
        self.assertEqual(output["provenance"][0]["topic_entity"], "Entity A")
        self.assertEqual(output["provenance"][0]["initial_topic_entities"], ["Entity A"])

    def test_maps_reasoning_triples_to_matching_topic_entities(self):
        triples = [
            ("Entity A", "related_to", "Bridge"),
            ("Bridge", "related_to", "Entity B"),
            ("Other", "related_to", "Node"),
        ]

        mapped = map_reasoning_triples_to_topics(triples, ["Entity A", "Entity B"])

        self.assertEqual(mapped[0][1], ["Entity A"])
        self.assertEqual(mapped[1][1], ["Entity B"])
        self.assertEqual(mapped[2][1], [])

    def test_assigns_initial_triples_by_bfs_distance_and_relevance(self):
        triples = [
            ("Entity A", "question_relation", "Bridge"),
            ("Bridge", "related_to", "Entity B"),
            ("Entity B", "answer_relation", "Answer"),
        ]

        assigned = assign_initial_triples(
            triples,
            ["Entity A", "Entity B"],
            "Which question relation identifies the answer?",
            max_evidence=1,
        )

        self.assertEqual([(triple, topic) for triple, topic, _ in assigned], [
            (("Entity A", "question_relation", "Bridge"), "Entity A"),
            (("Entity B", "answer_relation", "Answer"), "Entity B"),
        ])

    def test_maps_source_triples_to_matching_topic_entities(self):
        mapped = map_triples_to_topics(
            [("Entity A", "related_to", "Bridge"), ("Other", "related_to", "Node")],
            ["Entity A"],
        )

        self.assertEqual(mapped[0][1], ["Entity A"])
        self.assertEqual(mapped[1][1], [])

    def test_topic_owned_source_edges_consume_their_evidence_budget(self):
        record = {
            "graph_id": 15,
            "question": "Which Entity A fact matters?",
            "topic_entities": ["Entity A"],
            "edges": [
                ["Entity A", "related_to", "Entity B"],
                ["Entity B", "located_in", "Entity C"],
            ],
        }
        full_graph = [
            ("Entity A", "related_to", "Entity B"),
            ("Entity B", "located_in", "Entity C"),
            ("Entity A", "has_type", "Entity Type"),
        ]

        output = build_retrieval_record(record, max_evidence=1, full_graph=full_graph)

        self.assertEqual(
            output["candidate_triples"],
            [["Entity A", "related_to", "Entity B"]],
        )
        self.assertEqual(output["meta"]["source_evidence_count"], 1)
        self.assertEqual(output["meta"]["initial_evidence_by_topic"]["Entity A"], 1)
        self.assertEqual(output["meta"]["retrieved_evidence_count"], 0)

    def test_retrieval_budget_scales_with_topic_entity_count(self):
        record = {
            "graph_id": 16,
            "question": "Find topic facts.",
            "topic_entities": ["Entity A", "Entity B"],
            "edges": [],
        }
        full_graph = [
            ("Entity A", "related_to", "Entity C"),
            ("Entity A", "related_to", "Entity D"),
            ("Entity B", "related_to", "Entity E"),
        ]

        output = build_retrieval_record(record, max_evidence=1, full_graph=full_graph)

        self.assertEqual(output["meta"]["max_evidence_per_topic"], 1)
        self.assertEqual(output["meta"]["max_retrieved_evidence"], 2)
        self.assertEqual(output["meta"]["retrieved_evidence_count"], 2)

    def test_question_relevance_outranks_noise_relation(self):
        question_terms = {"law", "industry"}
        weights = {"question_match": 4, "source_priority": 1, "noise_penalty": -4, "generic_relation_penalty": -2}

        relevant = triple_rank_score(
            ("Entity A", "business.business_operation.industry", "Law"),
            question_terms,
            set(),
            weights,
        )
        noise = triple_rank_score(
            ("Entity A", "common.topic.image", "Logo"),
            question_terms,
            set(),
            weights,
        )

        self.assertGreater(relevant, noise)

    def test_retrieval_expands_direct_edges_from_reasoning_path_entities(self):
        record = {
            "graph_id": 12,
            "question": "Which extension is relevant?",
            "topic_entities": ["Entity A"],
            "edges": [],
            "reasoning_path": [["Entity A", "leads_to", "Entity C"]],
        }
        full_graph = [
            ("Entity A", "related_to", "Entity X"),
            ("Entity A", "leads_to", "Entity C"),
            ("Entity C", "has_extension", "Entity D"),
        ]

        output = build_retrieval_record(record, max_evidence=3, full_graph=full_graph)

        self.assertIn(
            ["Entity C", "has_extension", "Entity D"],
            output["candidate_triples"],
        )

    def test_retrieval_allows_unlimited_budgets(self):
        record = {
            "graph_id": 13,
            "question": "Find Entity A facts.",
            "topic_entities": ["Entity A"],
            "edges": [],
        }
        full_graph = [
            ("Entity A", "related_to", "Entity B"),
            ("Entity A", "related_to", "Entity C"),
            ("Entity A", "related_to", "Entity D"),
        ]

        output = build_retrieval_record(record, max_evidence=None, full_graph=full_graph)

        self.assertEqual(len(output["candidate_triples"]), 3)
        self.assertIsNone(output["meta"]["max_evidence_per_topic"])
        self.assertIsNone(output["meta"]["max_retrieved_evidence"])

    def test_positive_int_or_unlimited(self):
        self.assertEqual(positive_int_or_unlimited("3"), 3)
        self.assertIsNone(positive_int_or_unlimited("unlimited"))

    def test_render_html_visualizes_candidate_triples(self):
        record = {
            "id": "m3gqa-14",
            "question": "Which entity is linked?",
            "candidate_triples": [["Entity A", "linked_to", "Entity B"]],
            "meta": {"topic_entities": ["Entity A"]},
        }

        document = render_html(record)

        self.assertIn("<svg", document)
        self.assertIn("Entity A", document)
        self.assertIn("linked_to", document)
        self.assertIn("pointerdown", document)
        self.assertIn('class="cluster"', document)
        self.assertIn('class="group-row"', document)

    def test_render_html_draws_shared_triple_once_but_lists_both_owners(self):
        triple = ["Entity A", "linked_to", "Entity B"]
        record = {
            "id": "shared",
            "question": "Which entities are linked?",
            "candidate_triples": [triple, triple],
            "provenance": [
                {"topic_entity": "Entity A", "triple": triple},
                {"topic_entity": "Entity B", "triple": triple},
            ],
            "meta": {"topic_entities": ["Entity A", "Entity B"]},
        }

        document = render_html(record)

        self.assertEqual(document.count('class="edge"'), 1)
        self.assertIn("Entity A (1 triples)", document)
        self.assertIn("Entity B (1 triples)", document)

    def test_build_retrieval_record_stops_before_annotation(self):
        record = {
            "graph_id": 10,
            "question": "Which entity is connected?",
            "topic_entities": ["Entity A"],
            "edges": [["Entity A", "related_to", "Entity B"]],
        }

        output = build_retrieval_record(record, max_evidence=1)

        self.assertEqual(output["candidate_triples"], [["Entity A", "related_to", "Entity B"]])
        self.assertNotIn("output", output)
        self.assertNotIn("input", output)

    def test_retrieval_expands_question_relevant_path_between_seed_entities(self):
        record = {
            "graph_id": 11,
            "question": "Which bridge connects Entity A and Entity C?",
            "topic_entities": ["Entity A", "Entity C"],
            "edges": [],
        }
        full_graph = [
            ("Entity A", "bridge", "Entity B"),
            ("Entity B", "bridge", "Entity C"),
        ]

        output = build_retrieval_record(
            record,
            max_evidence=2,
            full_graph=full_graph,
            max_hops=2,
        )

        self.assertEqual(
            output["candidate_triples"],
            [["Entity A", "bridge", "Entity B"], ["Entity B", "bridge", "Entity C"]],
        )
        self.assertEqual(output["meta"]["max_hops"], 2)
        self.assertIn("bridge", output["meta"]["question_terms"])

    def test_multihop_fills_remaining_seed_budget_with_question_context(self):
        record = {
            "graph_id": 17,
            "question": "Which relevant detail follows Entity A?",
            "topic_entities": ["Entity A"],
            "edges": [],
        }
        full_graph = [
            ("Entity A", "starts_at", "Entity B"),
            ("Entity B", "relevant_detail", "Entity C"),
        ]

        output = build_retrieval_record(
            record,
            max_evidence=2,
            full_graph=full_graph,
            max_hops=2,
        )

        self.assertEqual(
            output["candidate_triples"],
            [["Entity A", "starts_at", "Entity B"], ["Entity B", "relevant_detail", "Entity C"]],
        )
        self.assertEqual(output["meta"]["retrieved_evidence_by_seed"]["Entity A"], 2)

    def test_load_graphs_from_directory_uses_graph_id_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            graph_path = Path(temp_dir) / "test" / "38.json"
            graph_path.parent.mkdir()
            graph_path.write_text(
                json.dumps(
                    {
                        "graph_id": 38,
                        "subgraph": [["Entity A", "related_to", "Entity B"]],
                    }
                ),
                encoding="utf-8",
            )

            graphs = load_graphs_from_directory(Path(temp_dir), "test", {"38"})

        self.assertEqual(graphs, {"38": [("Entity A", "related_to", "Entity B")]})

    def test_select_topk_preserves_topic_entity_occurrences(self):
        selected = select_topk_by_entity(
            [("Entity A", "related_to", "Entity B")],
            ["Entity A", "Entity A"],
            set(),
            top_k=1,
        )

        self.assertEqual([topic for topic, _ in selected], ["Entity A", "Entity A"])


if __name__ == "__main__":
    unittest.main()
