# llm-usage-detector

A small script that scans peer-review text for signs it was written by a
language model. It reads EasyChair review XML files and prints a score
and a verdict (`HIGH`, `MEDIUM`, `LOW`, `CLEAN`) for each one.

The result is a triage signal, not proof. Flagged reviews should be
read by a human before any decision is made.

## What it checks

Five signals. Each match adds to the score; the score determines the
verdict.

- **random_start** — the review opens with a generic academic template
  such as "This paper explores an important problem". A short list of
  interchangeable words for each of the first five positions is matched
  against the start of the review.
- **ai_disclosure** — phrases that sometimes leak from a language model,
  for example "as a large language model", "I cannot provide", or the
  name of a model (`chatgpt`, `gpt-4`, `claude`, `gemini`).
- **llm_vocab** — words that appear far more often in machine-written
  text than in human writing, for example `delve into`, `multifaceted`,
  `nuanced`, `leverage`, `moreover`, `furthermore`, `cutting-edge`,
  `pivotal`, `paradigm shift`. A single hit means little; a high count
  in a short review is suspicious.
- **section_template** — three or more rigid headers in the same
  review (`Summary:`, `Strengths:`, `Weaknesses:`, `Pros:`, `Cons:`).
- **em_dash_density** — more than one em-dash (`—`) per 100 words.

## What it does not do

- It does not give a probability or a calibrated confidence.
- It does not bound the false-positive rate.
- It is easily defeated if the reviewer paraphrases the model output
  before pasting it in.
- A CLEAN verdict does not mean the review was written by a human.

## Install

Python 3.9 or later. Standard library only.

```
git clone <repo-url>
cd llm-usage-detector
```

## Usage

```
python llm_review_detector.py samples/
python llm_review_detector.py one_review.xml
python llm_review_detector.py reviews.zip -o report.csv
python llm_review_detector.py samples/ --config my.json
python llm_review_detector.py --self-test
```

Input can be a single XML file, a directory, or a zip archive. Output
goes to stdout; `-o` also writes a CSV with one row per review.

## Configuration

All keyword lists, weights, and thresholds live in
`config/keywords.json`. Edit that file to add or remove terms, change
how much each signal contributes to the score, or move the threshold
between verdicts. No code change is needed.

```json
{
  "weights": {
    "random_start": 5,
    "ai_disclosure": 10,
    "llm_vocab": 1,
    "section_template": 2,
    "em_dash_density": 3
  },
  "thresholds": { "high": 8, "medium": 3, "low": 1 },
  "llm_vocab": ["delve into", "multifaceted", "..."],
  "ai_disclosure": ["as a large language model", "chatgpt", "..."]
}
```

If the file is missing or invalid, the script falls back to built-in
defaults and prints a warning.

## Tests

```
python -m unittest discover -s tests
python llm_review_detector.py --self-test
```

## Layout

```
llm-usage-detector/
  llm_review_detector.py
  config/keywords.json
  samples/sample_*.xml
  tests/test_detector.py
  README.md
```
