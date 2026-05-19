"""Unit tests for llm_review_detector.

Run with:
    python -m unittest discover -s tests
"""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm_review_detector as det  # noqa: E402


SAMPLES = ROOT / "samples"


def _xml(submission: str, overall: str, confidential: str = "") -> bytes:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<review id=":t" submission="{submission}" title="T" pc_member="P">'
        f'<field id="1" name="Overall evaluation">'
        f'<text required="required">{overall}</text></field>'
        f'<field id="2" name="Confidential remarks for the program committee">'
        f'<text optional="optional">{confidential}</text></field>'
        f"</review>"
    ).encode("utf-8")


class ExtractionTests(unittest.TestCase):
    def test_extracts_metadata_and_text(self):
        rep = det.extract_review(
            _xml("42", "Some review text here.", "Confidential note."),
            "synthetic.xml",
        )
        self.assertIsNotNone(rep)
        self.assertEqual(rep.submission, "42")
        self.assertIn("Some review text", rep.overall_text)
        self.assertIn("Confidential note", rep.confidential_text)

    def test_malformed_xml_returns_none(self):
        rep = det.extract_review(b"<not-xml", "bad.xml")
        self.assertIsNone(rep)

    def test_non_review_root_returns_none(self):
        rep = det.extract_review(b"<other/>", "other.xml")
        self.assertIsNone(rep)


class ScanTests(unittest.TestCase):
    def _scan(self, overall: str, confidential: str = "") -> det.ReviewReport:
        rep = det.extract_review(_xml("1", overall, confidential), "t.xml")
        assert rep is not None
        return det.scan(rep)

    def test_empty_review_is_clean(self):
        self.assertEqual(self._scan("").verdict, "CLEAN")

    def test_specific_human_review_is_clean(self):
        text = (
            "Equation (4) drops the variance term from Eq. (2). Please clarify. "
            "Table 3 reports 5 seeds but appendix says 10. Typo on p. 4."
        )
        self.assertEqual(self._scan(text).verdict, "CLEAN")

    def test_disclosure_leak_is_high(self):
        text = "As a large language model, I cannot fully assess novelty."
        self.assertEqual(self._scan(text).verdict, "HIGH")

    def test_random_start_template_is_flagged(self):
        text = (
            "This paper explores an important problem in graph learning. "
            "The contribution is solid."
        )
        rep = self._scan(text)
        self.assertIn(rep.verdict, {"MEDIUM", "HIGH"})
        self.assertTrue(any(h.category == "random_start" for h in rep.hits))

    def test_vocab_density_drives_score(self):
        text = (
            "The authors delve into a multifaceted, nuanced analysis. "
            "Moreover, they leverage a comprehensive framework. "
            "Furthermore, the work underscores a pivotal, cutting-edge contribution."
        )
        rep = self._scan(text)
        self.assertGreaterEqual(rep.score, 5)

    def test_em_dash_density_contributes(self):
        text = "Privacy \u2014 a cutting-edge concern \u2014 is central. " * 3
        rep = self._scan(text)
        self.assertGreater(rep.em_dash_density, 0)

    def test_section_template_detected(self):
        text = "Summary:\nfine.\nStrengths:\n- ok.\nWeaknesses:\n- none."
        rep = self._scan(text)
        self.assertTrue(
            any(h.category == "section_template" for h in rep.hits)
        )


class IOTests(unittest.TestCase):
    def test_iter_xml_sources_directory(self):
        labels = [lbl for lbl, _ in det.iter_xml_sources(SAMPLES)]
        self.assertTrue(any(l.endswith("sample_human_specific.xml") for l in labels))

    def test_iter_xml_sources_zip(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("a.xml", _xml("7", "Some text"))
            zf.writestr("readme.txt", b"ignored")
        tmp = ROOT / "tests" / "_tmp.zip"
        tmp.write_bytes(buf.getvalue())
        try:
            labels = [lbl for lbl, _ in det.iter_xml_sources(tmp)]
            self.assertEqual(len(labels), 1)
            self.assertTrue(labels[0].endswith("a.xml"))
        finally:
            tmp.unlink()


class EndToEndTests(unittest.TestCase):
    def test_run_over_samples_directory(self):
        reports = det.run(SAMPLES, out_csv=None)
        by_source = {Path(r.source).name: r for r in reports}
        self.assertEqual(by_source["sample_human_specific.xml"].verdict, "CLEAN")
        self.assertEqual(by_source["sample_llm_disclosure_leak.xml"].verdict, "HIGH")
        self.assertIn(
            by_source["sample_llm_random_start.xml"].verdict, {"MEDIUM", "HIGH"}
        )
        self.assertEqual(by_source["sample_llm_vocab_dense.xml"].verdict, "HIGH")


class ConfigTests(unittest.TestCase):
    def test_default_config_file_loads(self):
        cfg = det.load_config()
        self.assertIn("llm_vocab", cfg)
        self.assertIn("weights", cfg)
        self.assertIn("delve into", [v.lower() for v in cfg["llm_vocab"]])

    def test_missing_file_returns_defaults(self):
        cfg = det.load_config(ROOT / "tests" / "does_not_exist.json")
        self.assertEqual(cfg, det.DEFAULT_CONFIG)

    def test_custom_keyword_takes_effect(self):
        custom = {
            **det.DEFAULT_CONFIG,
            "llm_vocab": ["bananasplit"],
        }
        rep = det.extract_review(
            _xml("1", "The reviewer wrote bananasplit nine times. " * 3),
            "t.xml",
        )
        assert rep is not None
        det.scan(rep, custom)
        self.assertTrue(any(h.value == "bananasplit" for h in rep.hits))

    def test_custom_thresholds_change_verdict(self):
        strict = {
            **det.DEFAULT_CONFIG,
            "thresholds": {"high": 1, "medium": 1, "low": 1},
        }
        rep = det.extract_review(_xml("1", "Furthermore, this is brief."), "t.xml")
        assert rep is not None
        det.scan(rep, strict)
        self.assertEqual(rep.verdict, "HIGH")

    def test_custom_weight_change_score(self):
        rep1 = det.extract_review(
            _xml("1", "As a large language model, I cannot say."), "t.xml"
        )
        assert rep1 is not None
        det.scan(rep1, det.DEFAULT_CONFIG)
        baseline = rep1.score

        light = {
            **det.DEFAULT_CONFIG,
            "weights": {**det.DEFAULT_CONFIG["weights"], "ai_disclosure": 1},
        }
        rep2 = det.extract_review(
            _xml("1", "As a large language model, I cannot say."), "t.xml"
        )
        assert rep2 is not None
        det.scan(rep2, light)
        self.assertLess(rep2.score, baseline)


if __name__ == "__main__":
    unittest.main()
