"""Automated tests for Campus Helpdesk AI inference and Streamlit UI."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from inference import (
    ENV_MODEL_DIR,
    ModelAssetError,
    REQUIRED_TEAM_MAPPING,
    clean_text,
    load_assets,
    predict,
    predict_ticket,
    resolve_package_dir,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = PROJECT_ROOT / "final_model_package"
TICKETS_CSV = PROJECT_ROOT / "Student_Helpdesk_Tickets.csv"
TEST_PREDS_CSV = PROJECT_ROOT / "model_artifacts" / "test_predictions.csv"


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = load_assets(PACKAGE_DIR)

    def test_load_assets_default_package(self) -> None:
        meta, model, label_encoder, vectorizer, tokenizer = self.assets
        self.assertEqual(meta["selected_model_type"], "logistic_regression")
        self.assertEqual(meta["selected_model_name"], "TF-IDF + Logistic Regression")
        self.assertAlmostEqual(float(meta["manual_review_threshold"]), 0.60)
        self.assertEqual(meta["teams"], REQUIRED_TEAM_MAPPING)
        self.assertIsNotNone(model)
        self.assertIsNotNone(label_encoder)
        self.assertIsNotNone(vectorizer)
        self.assertIsNone(tokenizer)

    def test_configurable_package_dir_via_env(self) -> None:
        original = os.environ.get(ENV_MODEL_DIR)
        try:
            os.environ[ENV_MODEL_DIR] = str(PACKAGE_DIR)
            self.assertEqual(resolve_package_dir(), PACKAGE_DIR)
            meta, *_ = load_assets()
            self.assertEqual(meta["selected_model_type"], "logistic_regression")
        finally:
            if original is None:
                os.environ.pop(ENV_MODEL_DIR, None)
            else:
                os.environ[ENV_MODEL_DIR] = original

    def test_missing_package_dir_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_dir = Path(tmpdir) / "does_not_exist"
            with self.assertRaises(ModelAssetError) as ctx:
                load_assets(missing_dir)
            self.assertIn("not found", str(ctx.exception).lower())

    def test_missing_required_artifact_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pkg = Path(tmpdir) / "pkg"
            shutil.copytree(PACKAGE_DIR, tmp_pkg)
            (tmp_pkg / "tfidf_vectorizer.joblib").unlink()
            with self.assertRaises(ModelAssetError) as ctx:
                load_assets(tmp_pkg)
            self.assertIn("tfidf_vectorizer.joblib", str(ctx.exception))

    def test_invalid_metadata_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pkg = Path(tmpdir) / "pkg"
            shutil.copytree(PACKAGE_DIR, tmp_pkg)
            (tmp_pkg / "metadata.json").write_text("{invalid json", encoding="utf-8")
            with self.assertRaises(ModelAssetError) as ctx:
                load_assets(tmp_pkg)
            self.assertIn("metadata", str(ctx.exception).lower())

    def test_clean_text_normalization(self) -> None:
        self.assertEqual(
            clean_text("  My   ATTENDANCE\nis\tNOT updated!  "),
            "my attendance is not updated!",
        )

    def test_empty_or_whitespace_rejected(self) -> None:
        meta, model, le, vec, tok = self.assets
        for bad_input in ("", "   ", "\n\t  "):
            with self.assertRaises(ValueError):
                predict_ticket(bad_input, meta, model, le, vec, tok)

    def test_step6_sample_predictions_exact_match(self) -> None:
        meta, model, le, vec, tok = self.assets
        samples = [
            ("I cannot log in to the college portal.", "Technical", "IT Support", 0.4682),
            ("My attendance is not updated.", "Attendance", "Attendance Coordinator", 0.4583),
            ("I have a problem with my assignment marks.", "Assessment", "Assessment Team", 0.4878),
            ("Please tell me when the next class is scheduled.", "Schedule", "Academic Coordinator", 0.4735),
        ]
        for msg, exp_cat, exp_team, exp_prob in samples:
            cat, team, conf = predict(msg, meta, model, le, vec, tok)
            self.assertEqual(cat, exp_cat)
            self.assertEqual(team, exp_team)
            self.assertAlmostEqual(conf, exp_prob, places=4)

            res = predict_ticket(msg, meta, model, le, vec, tok)
            self.assertTrue(res.manual_review)
            self.assertAlmostEqual(sum(res.probabilities.values()), 1.0, places=6)
            self.assertEqual(set(res.probabilities.keys()), set(REQUIRED_TEAM_MAPPING.keys()))
            self.assertGreater(res.nlp_details["matched_feature_count"], 0)

    def test_high_confidence_query_clears_manual_review(self) -> None:
        meta, model, le, vec, tok = self.assets
        res = predict_ticket(
            "When is the next class scheduled and what is the venue for tomorrow training?",
            meta,
            model,
            le,
            vec,
            tok,
        )
        self.assertEqual(res.category, "Schedule")
        self.assertEqual(res.team, "Academic Coordinator")
        self.assertGreaterEqual(res.confidence, 0.60)
        self.assertFalse(res.manual_review)

    def test_matches_saved_test_predictions_csv(self) -> None:
        meta, model, le, vec, tok = self.assets
        test_preds = pd.read_csv(TEST_PREDS_CSV)
        for _, row in test_preds.iterrows():
            cat, team, conf = predict(str(row["Message"]), meta, model, le, vec, tok)
            self.assertEqual(cat, str(row["Selected Model Prediction"]))
            self.assertEqual(team, REQUIRED_TEAM_MAPPING[cat])
            self.assertTrue(0.0 <= conf <= 1.0)

    def test_lstm_inference_branch_when_selected_in_temp_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pkg = Path(tmpdir) / "pkg_lstm"
            shutil.copytree(PACKAGE_DIR, tmp_pkg)
            keras_home = Path(tmpdir) / "keras_home"
            keras_home.mkdir(parents=True, exist_ok=True)

            meta_path = tmp_pkg / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["selected_model_type"] = "lstm"
            meta["selected_model_name"] = "Embedding + LSTM (32 units)"
            meta_path.write_text(json.dumps(meta, indent=4), encoding="utf-8")

            prev_keras_home = os.environ.get("KERAS_HOME")
            os.environ["KERAS_HOME"] = str(keras_home)
            try:
                loaded_meta, model, le, vec, tok = load_assets(tmp_pkg)
                self.assertIsNone(vec)
                self.assertIsNotNone(tok)
                res = predict_ticket(
                    "I cannot log in to the college portal.",
                    loaded_meta,
                    model,
                    le,
                    vec,
                    tok,
                )
                self.assertIn(res.category, REQUIRED_TEAM_MAPPING)
                self.assertEqual(res.team, REQUIRED_TEAM_MAPPING[res.category])
                self.assertAlmostEqual(sum(res.probabilities.values()), 1.0, places=5)
                self.assertEqual(res.nlp_details["max_length"], 40)
            finally:
                if prev_keras_home is None:
                    os.environ.pop("KERAS_HOME", None)
                else:
                    os.environ["KERAS_HOME"] = prev_keras_home


class StreamlitAppTests(unittest.TestCase):
    def _all_markdown_text(self, at: AppTest) -> str:
        return "\n".join(el.value for el in at.markdown)

    def test_initial_render_and_empty_submission(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        md = self._all_markdown_text(at)
        self.assertIn("Campus Helpdesk AI", md)
        self.assertIn("TF-IDF + Logistic Regression", md)
        self.assertIn("does not replace staff judgement", md)

        # Submit whitespace-only input
        at.text_area[0].set_value("   \n  ").run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.warning), 1)
        self.assertIn("enter a helpdesk query", at.warning[0].value.lower())

    def test_low_confidence_prediction_shows_manual_review_warning(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.run()
        at.text_area[0].set_value("My attendance is not updated.").run()
        at.button[0].click().run()
        self.assertFalse(at.exception)

        md = self._all_markdown_text(at)
        self.assertIn("Attendance", md)
        self.assertIn("Attendance Coordinator", md)
        self.assertIn("45.8%", md)
        self.assertIn("Manual Review Recommended", md)

    def test_high_confidence_prediction_shows_ai_suggestion_notice(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.run()
        at.text_area[0].set_value(
            "When is the next class scheduled and what is the venue for tomorrow training?"
        ).run()
        at.button[0].click().run()
        self.assertFalse(at.exception)

        md = self._all_markdown_text(at)
        self.assertIn("Schedule", md)
        self.assertIn("Academic Coordinator", md)
        self.assertIn("65.1%", md)
        self.assertIn("AI Suggestion:", md)
        self.assertNotIn("Manual Review Recommended", md)

    def test_html_special_characters_are_escaped(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.run()
        at.text_area[0].set_value("<script>alert('xss')</script> portal error").run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        md = self._all_markdown_text(at)
        self.assertNotIn("<script>alert", md)

    def test_missing_model_dir_renders_clear_error(self) -> None:
        original = os.environ.get(ENV_MODEL_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing_pkg"
            os.environ[ENV_MODEL_DIR] = str(missing)
            try:
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
                # Clear st.cache_resource so it attempts loading from the overridden env dir
                import streamlit as st
                st.cache_resource.clear()
                at.run()
                self.assertFalse(at.exception)
                self.assertGreaterEqual(len(at.error), 1)
                self.assertIn("Model files could not be loaded", at.error[0].value)
            finally:
                if original is None:
                    os.environ.pop(ENV_MODEL_DIR, None)
                else:
                    os.environ[ENV_MODEL_DIR] = original
                import streamlit as st
                st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
