# School Support Tickets — Dataset Improvement

Hinglish/English school helpdesk messages classified into six categories:
`fees`, `transport`, `attendance`, `exam`, `admission`, `complaint`.

Built for the Adaption Dataset Challenge (Unstop). Demo: https://pintu544.github.io/adaption-dataset-challenge/

## Data (honest provenance)

All rows are **synthetic**, generated from hand-written Hinglish/English templates
(`generate.py`, fixed seed 42). No real student or parent data is used.

| File | Rows | What it is |
|---|---|---|
| `data/original.csv` | 460 | Noisy original: class-imbalanced, ~8% mislabelled, injected duplicates, ALL-CAPS/extra-space/urgency noise |
| `data/improved.csv` | 720 | Cleaned, deduplicated, label-audited, class-balanced, paraphrase-augmented (augmented rows are flagged in `quality_flags`/`source`) |
| `data/gold_test.csv` | 150 | Held-out gold test: unseen paraphrase templates, 25 per class, never used in training or augmentation |

## Improvement method

1. **Normalise** — lowercase, collapse whitespace, tame repeated punctuation.
2. **Deduplicate** — exact-duplicate removal on normalised text.
3. **Label audit** — keyword-evidence relabelling; corrected rows carry
   `label_corrected=true` and the `label_audited` quality flag.
4. **Balance** — cap majority classes, then paraphrase-augment (prefix/suffix
   variants + new phrasings for minority classes) to exactly 120 rows/class.
   Augmented rows are explicitly flagged, never passed off as collected data.

## Evaluation (`evaluate.py` → `evaluation_results.json`)

Same model both sides: TF-IDF (1–2 grams) + Logistic Regression, trained on
original vs improved, tested on the 150-row gold paraphrase set.

| Metric | Original | Improved |
|---|---|---|
| Rows | 460 | 720 |
| Duplicate rate | 51.5% | 12.1% |
| Class balance (max/min) | 3.00 | 1.00 |
| Gold-test accuracy | 66.7% | **70.0%** |

Per-class precision/recall/F1 are in `evaluation_results.json`. The gold set uses
wording never seen in training, so accuracy reflects paraphrase generalisation,
not template memorisation.

## Adaption API

Run with the official `adaption` Python SDK against `api.prod.adaptionlabs.ai`:
uploaded `data/original.csv` (dataset `2182f71c-6b4b-429d-91b6-cd51e3c5dafa`),
column mapping prompt=`text`, completion=`label`, estimate 5 credits / ~16 min,
adapt run `dataset-75404944-b124-436b-b8b6-21d90c4e8ef3-1796452494913` — **succeeded**.
Downloaded output: `data/adaption_adapted.csv` (460 rows, adds `enhanced_prompt` /
`enhanced_completion` columns). Full record in `adaption_run.json`; reproduce with
`python3 adaption_run.py` (needs `ADAPTION_API_KEY`).

## Run it

```bash
python3 generate.py                 # regenerate datasets (seed-fixed)
pip install scikit-learn
python3 evaluate.py                 # writes evaluation_results.json
python3 -m http.server              # demo at http://localhost:8000
```

## Limitations

Synthetic template data: useful for pipeline/method demonstration, not a substitute
for real helpdesk logs. Keyword label audit can itself err on ambiguous messages;
augmentation variants are shallow paraphrases.
