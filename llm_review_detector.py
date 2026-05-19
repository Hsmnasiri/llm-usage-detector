"""
LLM-usage heuristic scanner for EasyChair review XML files.

Background
----------
Rao et al. (2025), "Detecting LLM-generated peer reviews" (PLOS One, DOI
10.1371/journal.pone.0331871), argue that purely lexical heuristics are
unreliable for this task: linguistic features have non-trivial base rates in
human reviews, human style drifts, and the multiple-testing problem inflates
false positives. Their preferred method is *active* watermarking via indirect
prompt injection into the manuscript PDF before it is sent to reviewers.

That preventive approach is not available for reviews already collected, so
this script implements a lightweight *post-hoc* heuristic. It flags suspicious
reviews for manual inspection; it is not a classifier and does not produce
calibrated probabilities. Treat hits as triage signals, not evidence.

Signals
-------
1. "Random start" openings (Table 1 of Rao et al.): a tell-tale LLM template,
   e.g. "This paper explores an important problem".
2. Common LLM transition / hedging vocabulary (delve, underscore, multifaceted,
   ...). Each phrase is weak on its own; density matters.
3. Direct AI-disclosure leaks ("as an AI language model", "I cannot ...").
4. Em-dash density (LLMs over-use U+2014 vs. typical human review prose).
5. Rigid section headers ("Strengths:", "Weaknesses:", "Summary:") in a fixed
   order, characteristic of templated LLM output.

Usage
-----
    python llm_review_detector.py <path-to-zip-or-dir> [-o report.csv]
    python llm_review_detector.py --self-test
    python llm_review_detector.py <path> --config my_keywords.json

Configuration
-------------
Keyword lists, weights, and verdict thresholds live in
``config/keywords.json`` (next to this script by default). Edit that file to
tune sensitivity; no code changes required. Pass ``--config <path>`` to use a
different file. If the file is missing or malformed the built-in defaults
below are used and a warning is printed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET


# Default config used when no JSON file is provided or it is malformed. Kept
# in sync with config/keywords.json; the JSON file is the source of truth for
# users -- this dict only exists so the tool works out of the box.
DEFAULT_CONFIG: dict = {
    "weights": {
        "random_start": 5,
        "ai_disclosure": 10,
        "llm_vocab": 1,
        "section_template": 2,
        "em_dash_density": 3,
    },
    "thresholds": {"high": 8, "medium": 3, "low": 1},
    "em_dash_density_threshold": 0.01,
    "section_template_min_headers": 3,
    "random_start": {
        "pos1": ["this", "the"],
        "pos2": ["paper", "study", "research", "manuscript", "article"],
        "pos3": ["explores", "addresses", "examines", "focuses on", "investigates"],
        "pos4": ["the", "an important", "a critical", "the key"],
        "pos5": ["problem", "topic", "issue", "aspect", "area", "context"],
    },
    "llm_vocab": [
        "delve into", "delves into", "delving into",
        "underscores", "underscore the importance",
        "multifaceted", "nuanced", "intricate",
        "in the realm of", "in the landscape of", "in today's",
        "it is worth noting", "it is important to note",
        "noteworthy", "compelling", "robust framework",
        "comprehensive analysis", "comprehensive overview",
        "meticulous", "meticulously",
        "moreover,", "furthermore,", "additionally,", "in conclusion,",
        "on the other hand,", "however, it is",
        "leverages", "leveraging", "leverage",
        "novel approach", "groundbreaking", "pioneering",
        "paradigm shift", "cutting-edge", "state-of-the-art",
        "holistic", "synergy", "synergistic",
        "pivotal", "pivotal role",
        "tapestry", "vibrant",
    ],
    "ai_disclosure": [
        "as an ai language model", "as a language model", "as an ai",
        "i'm an ai", "i am an ai", "i cannot provide",
        "i do not have the ability", "as a large language model",
        "i was trained", "my training data",
        "openai", "chatgpt", "gpt-4", "gpt-3", "claude", "gemini",
    ],
    "section_headers": [
        r"^\s*summary\s*[:\-]",
        r"^\s*strengths?\s*[:\-]",
        r"^\s*weakness(es)?\s*[:\-]",
        r"^\s*pros\s*[:\-]",
        r"^\s*cons\s*[:\-]",
        r"^\s*overall\s*[:\-]",
        r"^\s*recommendation\s*[:\-]",
    ],
}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "keywords.json"


def load_config(path: Path | None = None) -> dict:
    """Load config from JSON, falling back to defaults if missing/invalid."""
    target = path if path is not None else DEFAULT_CONFIG_PATH
    if not target.exists():
        if path is not None:
            print(f"[warn] config file not found: {target}; using defaults",
                  file=sys.stderr)
        return DEFAULT_CONFIG
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[warn] failed to load {target}: {e}; using defaults",
              file=sys.stderr)
        return DEFAULT_CONFIG
    merged = {**DEFAULT_CONFIG, **{k: v for k, v in data.items()
                                   if not k.startswith("_")}}
    # Strip nested _comment keys so they cannot leak into matching.
    if isinstance(merged.get("random_start"), dict):
        merged["random_start"] = {
            k: v for k, v in merged["random_start"].items()
            if not k.startswith("_")
        }
    return merged

# EasyChair namespace handling: the sample files have no namespace, but be
# defensive in case future exports add one.
NS_STRIP = re.compile(r"^\{[^}]+\}")


@dataclass
class Hit:
    category: str
    value: str
    snippet: str = ""


@dataclass
class ReviewReport:
    source: str
    submission: str
    title: str
    pc_member: str
    overall_text: str
    confidential_text: str
    hits: list[Hit] = field(default_factory=list)
    em_dash_count: int = 0
    word_count: int = 0
    score: int = 0
    verdict: str = "CLEAN"

    @property
    def em_dash_density(self) -> float:
        return self.em_dash_count / self.word_count if self.word_count else 0.0


def _classify(score: int, thresholds: dict) -> str:
    if score >= thresholds.get("high", 8):
        return "HIGH"
    if score >= thresholds.get("medium", 3):
        return "MEDIUM"
    if score >= thresholds.get("low", 1):
        return "LOW"
    return "CLEAN"


def _localname(tag: str) -> str:
    return NS_STRIP.sub("", tag)


def _itertext(elem: ET.Element) -> str:
    return "".join(elem.itertext())


def extract_review(xml_bytes: bytes, source_label: str) -> ReviewReport | None:
    """Parse an EasyChair review XML and pull out the free-text fields."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        print(f"[warn] {source_label}: XML parse error: {e}", file=sys.stderr)
        return None

    if _localname(root.tag) != "review":
        return None

    submission = root.attrib.get("submission", "")
    title = root.attrib.get("title", "")
    pc_member = root.attrib.get("pc_member", "")

    overall = ""
    confidential = ""
    for field_el in root.iter():
        if _localname(field_el.tag) != "field":
            continue
        name = field_el.attrib.get("name", "").strip().lower()
        text_el = next(
            (c for c in field_el.iter() if _localname(c.tag) == "text"), None
        )
        if text_el is None:
            continue
        content = _itertext(text_el).strip()
        if name == "overall evaluation":
            overall = content
        elif "confidential" in name:
            confidential = content

    return ReviewReport(
        source=source_label,
        submission=submission,
        title=title,
        pc_member=pc_member,
        overall_text=overall,
        confidential_text=confidential,
    )


def _snippet(text: str, idx: int, span: int = 60) -> str:
    start = max(0, idx - span)
    end = min(len(text), idx + span)
    return text[start:end].replace("\n", " ")


def scan(report: ReviewReport, config: dict | None = None) -> ReviewReport:
    cfg = config if config is not None else DEFAULT_CONFIG
    weights: dict = cfg.get("weights", DEFAULT_CONFIG["weights"])
    thresholds: dict = cfg.get("thresholds", DEFAULT_CONFIG["thresholds"])
    rs: dict = cfg.get("random_start", DEFAULT_CONFIG["random_start"])
    ai_disclosure = cfg.get("ai_disclosure", DEFAULT_CONFIG["ai_disclosure"])
    llm_vocab = cfg.get("llm_vocab", DEFAULT_CONFIG["llm_vocab"])
    section_headers = cfg.get("section_headers", DEFAULT_CONFIG["section_headers"])
    em_threshold = cfg.get("em_dash_density_threshold", 0.01)
    min_section_headers = cfg.get("section_template_min_headers", 3)

    combined = f"{report.overall_text}\n{report.confidential_text}"
    lower = combined.lower()
    report.word_count = len(combined.split())
    report.em_dash_count = combined.count("\u2014")  # em dash

    # 1. Random-start template (Rao et al. Table 1).
    head = lower.lstrip()[:200]
    head_tokens = re.split(r"\s+", head)
    if len(head_tokens) >= 5:
        t1, t2, t3 = head_tokens[0], head_tokens[1], head_tokens[2]
        # Position 3 may be a two-word phrase ("focuses on") so probe both.
        t3b = " ".join(head_tokens[2:4])
        t4_one = head_tokens[3]
        t4_two = " ".join(head_tokens[3:5])
        t5 = head_tokens[4] if len(head_tokens) > 4 else ""
        t5b = head_tokens[5] if len(head_tokens) > 5 else ""

        match = (
            t1.strip(",.") in rs.get("pos1", [])
            and t2.strip(",.") in rs.get("pos2", [])
            and (
                t3.strip(",.") in rs.get("pos3", [])
                or t3b.strip(",.") in rs.get("pos3", [])
            )
            and (
                t4_one.strip(",.") in rs.get("pos4", [])
                or t4_two.strip(",.") in rs.get("pos4", [])
            )
            and (
                t5.strip(",.") in rs.get("pos5", [])
                or t5b.strip(",.") in rs.get("pos5", [])
            )
        )
        if match:
            report.hits.append(
                Hit("random_start", head[:80], snippet=head[:120])
            )

    # 2. Direct disclosure leaks (high-signal).
    for phrase in ai_disclosure:
        p = phrase.lower()
        i = lower.find(p)
        if i != -1:
            report.hits.append(
                Hit("ai_disclosure", phrase, snippet=_snippet(combined, i))
            )

    # 3. LLM vocabulary (low-signal individually).
    for phrase in llm_vocab:
        p = phrase.lower()
        i = lower.find(p)
        if i != -1:
            report.hits.append(
                Hit("llm_vocab", phrase, snippet=_snippet(combined, i))
            )

    # 4. Rigid templated section headers.
    header_hits = 0
    for line in combined.splitlines():
        for pat in section_headers:
            try:
                if re.match(pat, line, flags=re.IGNORECASE):
                    header_hits += 1
                    break
            except re.error as e:
                print(f"[warn] bad section_headers regex {pat!r}: {e}",
                      file=sys.stderr)
                break
    if header_hits >= min_section_headers:
        report.hits.append(
            Hit("section_template", f"{header_hits} templated headers")
        )

    # 5. Score and verdict.
    s = 0
    for h in report.hits:
        s += weights.get(h.category, 1)
    if report.em_dash_density > em_threshold:
        s += weights.get("em_dash_density", 3)
    report.score = s
    report.verdict = _classify(s, thresholds)
    return report


def iter_xml_sources(path: Path):
    """Yield (label, bytes) for every XML in a zip or directory tree."""
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".xml"):
                    continue
                yield f"{path.name}!{info.filename}", zf.read(info)
    elif path.is_file() and path.suffix.lower() == ".xml":
        yield path.name, path.read_bytes()
    elif path.is_dir():
        for p in sorted(path.rglob("*.xml")):
            yield str(p.relative_to(path)), p.read_bytes()
    else:
        raise ValueError(f"unsupported input: {path}")


def write_csv(reports: list[ReviewReport], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "source", "submission", "verdict", "score",
            "word_count", "em_dash_density", "categories",
            "hits", "title", "pc_member",
        ])
        for r in reports:
            cats = sorted({h.category for h in r.hits})
            hits = " | ".join(f"{h.category}:{h.value}" for h in r.hits)
            w.writerow([
                r.source, r.submission, r.verdict, r.score,
                r.word_count, f"{r.em_dash_density:.4f}",
                ",".join(cats), hits, r.title, r.pc_member,
            ])


def print_summary(reports: list[ReviewReport]) -> None:
    print(f"\nScanned {len(reports)} review(s)\n" + "-" * 60)
    for r in reports:
        print(
            f"[{r.verdict:6}] score={r.score:<3} "
            f"sub={r.submission or '?':<6} words={r.word_count:<5} "
            f"em_dash/100w={r.em_dash_density * 100:.2f}  {r.source}"
        )
        for h in r.hits:
            print(f"          - {h.category}: {h.value!r}")
    print("-" * 60)
    by_v = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "CLEAN": 0}
    for r in reports:
        by_v[r.verdict] += 1
    print(f"HIGH={by_v['HIGH']}  MEDIUM={by_v['MEDIUM']}  "
          f"LOW={by_v['LOW']}  CLEAN={by_v['CLEAN']}")
    print("Heuristic only — confirm flagged reviews manually.")


def run(path: Path, out_csv: Path | None,
        config: dict | None = None) -> list[ReviewReport]:
    cfg = config if config is not None else DEFAULT_CONFIG
    reports: list[ReviewReport] = []
    for label, data in iter_xml_sources(path):
        rep = extract_review(data, label)
        if rep is None:
            continue
        scan(rep, cfg)
        reports.append(rep)
    print_summary(reports)
    if out_csv is not None:
        write_csv(reports, out_csv)
        print(f"\nWrote {out_csv}")
    return reports


# --- self test ------------------------------------------------------------

_SAMPLE_XML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<review id=":x" submission="{sub}" title="Sample" pc_member="Tester">
  <field id="1" name="Overall evaluation">
    <text required="required">{overall}</text>
  </field>
  <field id="2" name="Confidential remarks for the program committee">
    <text optional="optional">{conf}</text>
  </field>
</review>
"""

_SUSPICIOUS = (
    "This paper explores an important problem in the field of privacy. "
    "The authors delve into a multifaceted, nuanced analysis and propose "
    "a novel approach that leverages a comprehensive framework. "
    "Moreover, the work underscores the pivotal role of differential privacy "
    "\u2014 a cutting-edge paradigm \u2014 in modern systems.\n\n"
    "Summary:\nGood paper.\nStrengths:\n- clear\nWeaknesses:\n- limited."
)

_HUMAN = (
    "The threat model assumes a passive adversary, which conflicts with "
    "Sect. 3.2 where the protocol resists a malicious server. Please "
    "clarify. Equation (4) seems to drop the noise term; was that "
    "intentional? Also, Table 2 reports accuracy but not variance over "
    "the 5 seeds you mention in the appendix."
)

_DISCLOSURE = (
    "As a large language model, I cannot fully assess the novelty, but "
    "the paper appears well written."
)


def self_test(config: dict | None = None) -> int:
    cfg = config if config is not None else load_config()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("r_suspicious.xml",
                    _SAMPLE_XML_TEMPLATE.format(sub="901", overall=_SUSPICIOUS, conf=""))
        zf.writestr("r_human.xml",
                    _SAMPLE_XML_TEMPLATE.format(sub="902", overall=_HUMAN, conf=""))
        zf.writestr("r_disclosure.xml",
                    _SAMPLE_XML_TEMPLATE.format(sub="903", overall=_DISCLOSURE, conf=""))
    buf.seek(0)
    reports = []
    with zipfile.ZipFile(buf) as zf:
        for info in zf.infolist():
            rep = extract_review(zf.read(info), info.filename)
            if rep is not None:
                scan(rep, cfg)
                reports.append(rep)
    print_summary(reports)
    by = {r.submission: r.verdict for r in reports}
    assert by["901"] in {"HIGH", "MEDIUM"}, f"suspicious flagged too low: {by}"
    assert by["902"] == "CLEAN", f"human flagged: {by}"
    assert by["903"] == "HIGH", f"disclosure leak not flagged HIGH: {by}"
    print("\nself-test: OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", help="zip file, single .xml, or directory")
    ap.add_argument("-o", "--out", type=Path, default=None, help="CSV report path")
    ap.add_argument("-c", "--config", type=Path, default=None,
                    help=f"keyword/weights JSON file (default: {DEFAULT_CONFIG_PATH})")
    ap.add_argument("--self-test", action="store_true",
                    help="run built-in tests on synthetic reviews")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.self_test:
        return self_test(cfg)
    if not args.path:
        ap.error("path is required unless --self-test is given")
    run(Path(args.path), args.out, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
