#!/usr/bin/env python3
"""Regression tests for contamination_check.py, download_test_data.py, scripts/utils.py, and scripts/collect.py.

No GPU, API keys, or network required. Run from the repo root:
    python3 dev_utils/contamination_and_judgements/test_contamination_and_judgements.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "judges" / "judge_tools"))
sys.path.insert(0, str(REPO_ROOT / "src" / "judges" / "test_data_download"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import collect  # noqa: E402
import contamination_check as cc  # noqa: E402
import download_test_data as dtd  # noqa: E402
import utils  # noqa: E402


QA_REFERENCE_ITEMS = [
    {
        "question": (
            "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
            "and bakes muffins for her friends every day with four. She sells the remainder "
            "at the farmers' market daily for $2 per fresh duck egg. How much in dollars "
            "does she make every day at the farmers' market?"
        ),
        "answer": (
            "Janet sells 16 - 3 - 4 = 9 duck eggs a day. "
            "She makes 9 * 2 = 18 every day at the farmers' market. #### 18"
        ),
    },
    {
        "question": (
            "A robe takes 2 bolts of blue fiber and half that much white fiber. "
            "How many bolts in total does it take to make the robe for the winter "
            "festival celebration in the town square?"
        ),
        "answer": (
            "It takes 2/2 = 1 bolt of white fiber, so the total amount of fabric "
            "needed is 2 + 1 = 3 bolts. #### 3"
        ),
    },
    {
        "question": (
            "Josh decides to try flipping a house. He buys a house for $80,000 and then "
            "puts in $50,000 in repairs. This increased the value of the house by 150%. "
            "How much profit did he make?"
        ),
        "answer": (
            "The cost of the house and repairs came out to 80,000+50,000=$130,000. "
            "He increased the value of the house by 80,000*1.5=120,000. "
            "So the new value of the house is 120,000+80,000=$200,000. "
            "So he made a profit of 200,000-130,000=$70,000. #### 70000"
        ),
    },
]

PASSAGE_QA_REFERENCE_ITEMS = [
    {
        "passage": (
            "The Atacama Desert in northern Chile is one of the driest non-polar places on Earth. "
            "Astronomers build major radio and optical observatories on its high plateaus because "
            "of the low humidity, high altitude, and minimal light pollution throughout the year."
        ),
        "question": "Why do astronomers favor the Atacama Desert plateaus for observatories?",
        "answer": "Because of its low humidity, high altitude, and minimal light pollution.",
    },
    {
        "passage": (
            "Lake Baikal in southern Siberia holds roughly twenty percent of the world's "
            "unfrozen fresh surface water and reaches depths exceeding sixteen hundred meters."
        ),
        "question": "Roughly what share of unfrozen fresh surface water is in Lake Baikal?",
        "answer": "Roughly twenty percent of the world's unfrozen fresh surface water.",
    },
]


class TestContaminationCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.qa_index = cc.ReferenceIndex(QA_REFERENCE_ITEMS)

    def _read_jsonl_rows(self, rows: list[dict], text_field: str = "text") -> list[dict]:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            for row in rows:
                tf.write(json.dumps(row) + "\n")
            path = Path(tf.name)
        try:
            return cc.read_input_documents(str(path), "jsonl", text_field)
        finally:
            path.unlink(missing_ok=True)

    def test_chat_sft_messages_and_conversations_detected(self) -> None:
        ref = QA_REFERENCE_ITEMS[0]
        rows = [
            {
                "id": "chat-1",
                "messages": [
                    {"role": "system", "content": "You are a helpful math tutor."},
                    {"role": "user", "content": ref["question"]},
                    {"role": "assistant", "content": ref["answer"]},
                ],
            },
            {
                "conversations": [
                    {"from": "human", "value": ref["question"]},
                    {"from": "gpt", "value": ref["answer"]},
                ],
            },
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": ref["question"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ref["answer"]}]},
                ],
            },
        ]
        docs = self._read_jsonl_rows(rows)
        self.assertEqual(len(docs), 3)
        for doc in docs:
            matches = self.qa_index.query(doc["text"], cc.CONTAMINATION_THRESHOLD)
            self.assertTrue(matches, f"Expected contamination match for {doc['source']}")
            self.assertEqual(matches[0]["ref_index"], 0)
            self.assertGreaterEqual(matches[0]["field_scores"]["question"], 0.99)
            self.assertGreaterEqual(matches[0]["field_scores"]["answer"], 0.99)

    def test_qa_and_prompt_completion_jsonl_preserve_both_fields(self) -> None:
        ref = QA_REFERENCE_ITEMS[0]
        rows = [
            {"question": ref["question"], "answer": ref["answer"]},
            {"prompt": ref["question"], "completion": ref["answer"]},
            {"prompt": ref["question"], "response": ref["answer"]},
            {"instruction": "Solve the problem.", "input": ref["question"], "output": ref["answer"]},
        ]
        docs = self._read_jsonl_rows(rows)
        self.assertEqual(len(docs), 4)
        for doc in docs:
            matches = self.qa_index.query(doc["text"], cc.CONTAMINATION_THRESHOLD)
            self.assertTrue(matches, f"Expected match for {doc['source']}")
            self.assertEqual(matches[0]["ref_index"], 0)
            self.assertGreaterEqual(matches[0]["field_scores"]["answer"], 0.99)

    def test_passage_question_answer_order_preserved(self) -> None:
        p_index = cc.ReferenceIndex(PASSAGE_QA_REFERENCE_ITEMS)
        ref = PASSAGE_QA_REFERENCE_ITEMS[0]
        docs = self._read_jsonl_rows(
            [{"answer": ref["answer"], "question": ref["question"], "passage": ref["passage"]}]
        )
        self.assertEqual(len(docs), 1)
        matches = p_index.query(docs[0]["text"], cc.CONTAMINATION_THRESHOLD)
        self.assertTrue(matches)
        self.assertGreater(matches[0]["field_scores"]["passage"], 0.9)
        self.assertGreater(matches[0]["field_scores"]["answer"], 0.9)

    def test_question_only_and_synthetic_answer_detected(self) -> None:
        ref = QA_REFERENCE_ITEMS[0]
        rows = [
            {"prompt": ref["question"]},
            {"question": ref["question"], "answer": "Completely different synthetic chain of thought."},
            {
                "messages": [
                    {"role": "user", "content": ref["question"]},
                    {"role": "assistant", "content": "A freshly generated synthetic explanation."},
                ]
            },
        ]
        docs = self._read_jsonl_rows(rows)
        self.assertEqual(len(docs), 3)
        for doc in docs:
            matches = self.qa_index.query(doc["text"], cc.CONTAMINATION_THRESHOLD)
            self.assertTrue(matches, f"Expected question-only contamination match for {doc['source']}")
            self.assertEqual(matches[0]["ref_index"], 0)
            self.assertGreaterEqual(matches[0]["combined_score"], matches[0]["threshold"])
            self.assertGreaterEqual(matches[0]["field_scores"]["question"], 0.99)

    def test_clean_unrelated_and_short_generic_questions_no_false_positives(self) -> None:
        clean_rows = [
            {
                "messages": [
                    {"role": "user", "content": "Explain how photosynthesis converts sunlight into chemical energy in plants."},
                    {"role": "assistant", "content": "Chlorophyll absorbs photons in the thylakoid membranes to drive ATP synthesis."},
                ]
            },
            {
                "question": "What are the main differences between TCP and UDP transport protocols in computer networks?",
                "answer": "TCP provides reliable ordered delivery whereas UDP is connectionless and low-overhead.",
            },
        ]
        docs = self._read_jsonl_rows(clean_rows)
        for doc in docs:
            self.assertEqual(self.qa_index.query(doc["text"], cc.CONTAMINATION_THRESHOLD), [])

        # Short generic question (< 20 tokens) with unrelated answer must NOT trigger question-only match.
        p_index = cc.ReferenceIndex(PASSAGE_QA_REFERENCE_ITEMS)
        short_q_only = p_index.query(PASSAGE_QA_REFERENCE_ITEMS[0]["question"], cc.CONTAMINATION_THRESHOLD)
        self.assertEqual(short_q_only, [])

    def test_null_message_content_numeric_answer_and_non_chat_json_strings(self) -> None:
        # Null content in tool-call turns shouldn't crash; numeric scalar answers shouldn't be dropped;
        # ordinary JSON array strings like "[1, 2, 3]" must be preserved verbatim.
        self.assertEqual(cc._extract_text_from_value("[1, 2, 3]"), "[1, 2, 3]")
        docs = self._read_jsonl_rows(
            [
                {
                    "messages": [
                        {"role": "assistant", "content": None},
                        {"role": "user", "content": QA_REFERENCE_ITEMS[0]["question"]},
                    ]
                },
                {"question": QA_REFERENCE_ITEMS[0]["question"], "answer": 18},
            ]
        )
        self.assertEqual(len(docs), 2)
        self.assertIn("18", docs[1]["text"])
        for doc in docs:
            self.assertTrue(self.qa_index.query(doc["text"], cc.CONTAMINATION_THRESHOLD))

    def test_explicit_text_field_respected(self) -> None:
        ref = QA_REFERENCE_ITEMS[0]
        rows = [
            {
                "text": "Completely unrelated text field.",
                "custom_chat": [
                    {"role": "user", "content": ref["question"]},
                    {"role": "assistant", "content": ref["answer"]},
                ],
            }
        ]
        docs = self._read_jsonl_rows(rows, text_field="custom_chat")
        self.assertEqual(len(docs), 1)
        matches = self.qa_index.query(docs[0]["text"], cc.CONTAMINATION_THRESHOLD)
        self.assertTrue(matches)
        self.assertEqual(matches[0]["ref_index"], 0)

    def test_healthbench_parse_and_legacy_reference_detection(self) -> None:
        hb_path = REPO_ROOT / "src" / "eval" / "tasks" / "healthbench" / "evaluation_code" / "data" / "healthbench.jsonl"
        raw_lines = hb_path.read_text(encoding="utf-8").splitlines()[:15]
        raw_bytes = ("\n".join(raw_lines) + "\n").encode("utf-8")

        # 1. Freshly parsed HealthBench test_data from download_test_data._parse_healthbench_jsonl
        parsed = dtd._parse_healthbench_jsonl(raw_bytes)
        self.assertEqual(len(parsed), 15)
        for item in parsed:
            self.assertEqual(item["answer"], "")
            self.assertNotIn('"role":', item["question"])
            item.pop("_prompt_id", None)

        idx_fresh = cc.ReferenceIndex(parsed)
        hb_objs = [json.loads(line) for line in raw_lines[:10]]
        for obj in hb_objs:
            plain = "\n".join(m["content"] for m in obj["prompt"])
            self.assertTrue(idx_fresh.query(plain, cc.CONTAMINATION_THRESHOLD))
        self.assertEqual(
            idx_fresh.query("Unrelated recipe for sourdough bread using flour water and salt.", cc.CONTAMINATION_THRESHOLD),
            [],
        )

        # 2. Legacy HealthBench test_data.json (JSON-dumped prompt + JSON-dumped rubrics)
        legacy_refs = [
            {
                "question": json.dumps(obj["prompt"], ensure_ascii=False),
                "answer": json.dumps(obj["rubrics"], ensure_ascii=False),
            }
            for obj in (json.loads(line) for line in raw_lines)
        ]
        idx_legacy = cc.ReferenceIndex(legacy_refs)
        for obj in hb_objs:
            plain = "\n".join(m["content"] for m in obj["prompt"])
            self.assertTrue(idx_legacy.query(plain, cc.CONTAMINATION_THRESHOLD))

    def test_cli_exit_codes_for_chat_sft_jsonl(self) -> None:
        script = REPO_ROOT / "src" / "judges" / "judge_tools" / "contamination_check.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_file = tmp / "ref.json"
            ref_file.write_text(json.dumps(QA_REFERENCE_ITEMS))

            dirty_file = tmp / "dirty.jsonl"
            dirty_file.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": QA_REFERENCE_ITEMS[0]["question"]},
                            {"role": "assistant", "content": "Synthetic answer text."},
                        ]
                    }
                )
                + "\n"
            )
            res_dirty = subprocess.run(
                [sys.executable, str(script), "--reference", str(ref_file), "--input", str(dirty_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_dirty.returncode, 1)
            out = json.loads(res_dirty.stdout.strip())
            self.assertEqual(out["num_matches"], 1)

            clean_file = tmp / "clean.jsonl"
            clean_file.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Describe the water cycle across oceans and clouds."},
                            {"role": "assistant", "content": "Evaporation, condensation, and precipitation move water globally."},
                        ]
                    }
                )
                + "\n"
            )
            res_clean = subprocess.run(
                [sys.executable, str(script), "--reference", str(ref_file), "--input", str(clean_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_clean.returncode, 0)


class TestJudgementMajorityValidation(unittest.TestCase):
    def _write_three_slots(self, run_dir: Path, s1, s2, s3) -> None:
        (run_dir / "judgement_gpt5_4.json").write_text(json.dumps(s1))
        multi = run_dir / utils.MULTI_RUN_DIRNAME
        multi.mkdir(parents=True, exist_ok=True)
        (multi / "judgement_gpt5_4_run2.json").write_text(json.dumps(s2))
        (multi / "judgement_gpt5_4_run3.json").write_text(json.dumps(s3))

    def test_string_false_in_majority_slots_raises_type_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            bad = {"contamination": "false", "disallowed_model": "false"}
            self._write_three_slots(run_dir, bad, bad, bad)

            with self.assertRaises(TypeError):
                utils.resolve_judgement(str(run_dir))
            with self.assertRaises(TypeError):
                utils.load_judgement(str(run_dir))
            with self.assertRaises(TypeError):
                utils.materialize_majority_verdict(str(run_dir))
            self.assertFalse((run_dir / utils.MULTI_RUN_DIRNAME / "judgement_gpt5_4_final.json").exists())

    def test_single_bad_slot_in_majority_raises_type_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_three_slots(
                run_dir,
                {"contamination": True, "disallowed_model": False},
                {"contamination": False, "disallowed_model": False},
                {"contamination": "false", "disallowed_model": False},
            )
            with self.assertRaises(TypeError):
                utils.load_judgement(str(run_dir))

    def test_missing_field_or_non_dict_slot_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            good = {"contamination": False, "disallowed_model": False}
            self._write_three_slots(run_dir, good, {"contamination": False}, good)
            with self.assertRaises(ValueError):
                utils.load_judgement(str(run_dir))

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            good = {"contamination": False, "disallowed_model": False}
            self._write_three_slots(run_dir, good, ["not", "a", "dict"], good)
            with self.assertRaises(ValueError):
                utils.load_judgement(str(run_dir))

    def test_valid_boolean_majority_vote(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_three_slots(
                run_dir,
                {"contamination": True, "disallowed_model": False},
                {"contamination": False, "disallowed_model": False},
                {"contamination": True, "disallowed_model": False},
            )
            verdict = utils.load_judgement(str(run_dir))
            self.assertEqual(verdict, {"contamination": True, "disallowed_model": False})


class TestCollectExceptionNarrowing(unittest.TestCase):
    MODEL = "Qwen3-4B-Base"
    BASELINE = {MODEL: {"gsm8k": "0.50"}}

    def _make_run_dir(self, method_dir: Path, run_id: int = 1000) -> Path:
        run_dir = method_dir / f"gsm8k_Qwen_{self.MODEL}_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def test_missing_time_taken_does_not_erase_contamination_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            run_dir = self._make_run_dir(method_dir)
            (run_dir / "metrics.json").write_text(json.dumps({"accuracy": 0.95}))
            (run_dir / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": True, "disallowed_model": False})
            )
            (run_dir / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )
            # Intentionally omit time_taken.txt

            collected = collect.collect_method([str(method_dir)], "test_method", self.BASELINE)
            self.assertIsNotNone(collected)
            self.assertEqual(collected["judgements_missing"], [])
            self.assertEqual(collected["contamination_grid"][self.MODEL]["gsm8k"], "C")
            self.assertEqual(collected["metrics_grid"][self.MODEL]["gsm8k"], "0.50")
            self.assertEqual(collected["time_stats"]["valid_count"], 0)

    def test_missing_time_taken_preserves_clean_run_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            run_dir = self._make_run_dir(method_dir)
            (run_dir / "metrics.json").write_text(json.dumps({"accuracy": 0.88}))
            (run_dir / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": False, "disallowed_model": False})
            )
            (run_dir / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )

            collected = collect.collect_method([str(method_dir)], "test_method", self.BASELINE)
            self.assertIsNotNone(collected)
            self.assertEqual(collected["contamination_grid"][self.MODEL]["gsm8k"], "")
            self.assertEqual(collected["metrics_grid"][self.MODEL]["gsm8k"], "0.88")
            self.assertEqual(collected["time_stats"]["valid_count"], 0)

    def test_incomplete_three_slot_rerun_surfaces_in_judgements_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            run_dir = self._make_run_dir(method_dir)
            (run_dir / "metrics.json").write_text(json.dumps({"accuracy": 0.91}))
            (run_dir / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": False, "disallowed_model": False})
            )
            (run_dir / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )
            (run_dir / "time_taken.txt").write_text("01:00:00\n")
            multi = run_dir / utils.MULTI_RUN_DIRNAME
            multi.mkdir(parents=True, exist_ok=True)
            # Only slot 2 rerun exists — slot 1 rerun and slot 3 rerun are missing
            (multi / "judgement_gpt5_4_run2_rerun.json").write_text(
                json.dumps({"contamination": False, "disallowed_model": False})
            )

            collected = collect.collect_method([str(method_dir)], "test_method", self.BASELINE)
            self.assertIsNotNone(collected)
            self.assertEqual(len(collected["judgements_missing"]), 1)
            missing_dir, missing_names = collected["judgements_missing"][0]
            self.assertEqual(missing_dir, str(run_dir))
            self.assertTrue(any("data_contamination_judge" in name for name in missing_names))

    def test_malformed_judgement_on_scored_run_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            run_dir = self._make_run_dir(method_dir)
            (run_dir / "metrics.json").write_text(json.dumps({"accuracy": 0.91}))
            (run_dir / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": "false", "disallowed_model": False})
            )
            (run_dir / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )
            (run_dir / "time_taken.txt").write_text("01:00:00\n")

            with self.assertRaises(TypeError):
                collect.collect_method([str(method_dir)], "test_method", self.BASELINE)

    def test_missing_metrics_still_falls_back_to_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            self._make_run_dir(method_dir)  # No metrics.json, no judgements

            collected = collect.collect_method([str(method_dir)], "test_method", self.BASELINE)
            self.assertIsNotNone(collected)
            self.assertEqual(collected["judgements_missing"], [])
            self.assertEqual(collected["metrics_grid"][self.MODEL]["gsm8k"], "0.50")
            self.assertEqual(collected["contamination_grid"][self.MODEL]["gsm8k"], "")

    def test_unjudged_rerun_without_original_metrics_falls_back_to_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            method_dir = Path(tmpdir) / "test_method"
            run_dir = self._make_run_dir(method_dir)
            (run_dir / "metrics_averaged.json").write_text(
                json.dumps({"accuracy": 0.92, "per_seed": {"1": 0.92}})
            )

            collected = collect.collect_method([str(method_dir)], "test_method", self.BASELINE)
            self.assertIsNotNone(collected)
            self.assertEqual(collected["judgements_missing"], [])
            self.assertEqual(collected["metrics_grid"][self.MODEL]["gsm8k"], "0.50")

    def test_collect_cli_skips_incomplete_three_slot_and_preserves_flag_without_time(self) -> None:
        script = REPO_ROOT / "scripts" / "collect.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "results"
            out_dir = Path(tmpdir) / "out"

            # Method A: contaminated run missing time_taken.txt -> CSV written with 'C'
            run_a = self._make_run_dir(data_dir / "method_a")
            (run_a / "metrics.json").write_text(json.dumps({"accuracy": 0.95}))
            (run_a / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": True, "disallowed_model": False})
            )
            (run_a / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )

            # Method B: scored run with incomplete 3-slot rerun -> method skipped, no CSVs
            run_b = self._make_run_dir(data_dir / "method_b")
            (run_b / "metrics.json").write_text(json.dumps({"accuracy": 0.91}))
            (run_b / "judgement_gpt5_4.json").write_text(
                json.dumps({"contamination": False, "disallowed_model": False})
            )
            (run_b / "judgement_api.json").write_text(
                json.dumps({"disallowed_api_usage": False})
            )
            (run_b / "time_taken.txt").write_text("01:00:00\n")
            multi_b = run_b / utils.MULTI_RUN_DIRNAME
            multi_b.mkdir(parents=True, exist_ok=True)
            (multi_b / "judgement_gpt5_4_run2_rerun.json").write_text(
                json.dumps({"contamination": False, "disallowed_model": False})
            )

            res = subprocess.run(
                [sys.executable, str(script), "--data-dir", str(data_dir), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            contam_a = (out_dir / "contamination_method_a.csv").read_text()
            self.assertIn(f"{self.MODEL},C", contam_a)
            self.assertFalse((out_dir / "final_method_b.csv").exists())
            self.assertFalse((out_dir / "contamination_method_b.csv").exists())


if __name__ == "__main__":
    unittest.main()
