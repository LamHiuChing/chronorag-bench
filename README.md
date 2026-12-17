# ChronoRAG-Bench

📊 **[View Test Evaluation Report](results/test-report.md)**  
> **Note:** The current benchmark results are generated using an extractive baseline reader (not an LLM).

A synthetic benchmark for measuring whether a retrieval-augmented system
uses the policy version that was in effect during the requested semester.

A newer policy is not always the right policy. If a question asks about
2030-S1, citing the 2030-S2 rule is an error even if the newer document is
otherwise relevant.

## Research question

Does filtering documents by the requested semester improve retrieval
and answer grounding compared with ranking the same documents without
that filter?

The hypothesis is that filtering reduces wrong-semester citations.
It may not help when the correct semester is available but the requested
policy is missing, or when the retriever fails to match a paraphrase.

## Quick start

Requires Python 3.11+. The default experiment has no third-party
dependencies, API keys, or downloads.

```bash
python -m unittest discover -s tests -v
python benchmark.py --split dev --out runs/dev
python benchmark.py --split test --seed 42 --k 3 --out runs/test
```

Open `runs/test/report.md` for measured results. For individual examples,
inspect `runs/test/predictions.jsonl` and `runs/test/errors.jsonl`.

## Experimental design

| Component | Design |
|---|---|
| Data | Entirely fictional institutions, policy documents, questions, and policy values |
| Splits | Development and test use different institutions and different wording for the main question templates; they share the same policy types and document schema |
| Retrievers | BM25 and character-trigram cosine similarity; both are lexical baselines |
| Ablation | Compare each retriever with and without an exact-semester metadata filter using the same ranking scores, reader, and top-k |
| Candidate set | The institution is known for every question. Both methods can see semester strings in document text |
| Default reader | A deliberately simple extractor that returns the top-ranked document's policy value |
| Optional reader | A local Ollama model given the same context and prompt format in every condition |

Each school contributes 16 cases: questions about historical and current
policies, a rule missing in the requested semester, a missing topic, a
semester outside the corpus, and questions with no specified semester.
An unspecified semester triggers clarification in every condition by
design. It is not evidence that a model understands ambiguity.

Use the development split to choose settings. Keep the final configuration
fixed before inspecting the test comparison. The test split is public and
synthetic, so this is a reproducible evaluation, not a blind leaderboard.

## Metrics

| Metric | Definition |
|---|---|
| Retrieval hit@k | On answerable questions, whether the gold document was in the retrieved context |
| Answer exact | On answerable questions, whether the answer matches the gold value after case and whitespace normalization |
| Correct citation | On answerable questions, whether the cited document is the gold document and appears in the supplied context |
| Joint accuracy | Correct value and citation on answerable questions; correct abstention or clarification otherwise |
| False answer rate | On unanswerable questions, the fraction for which the system still returns an answer |

The report also breaks down joint accuracy by case type and counts paired
improvements and regressions from term filtering.

## Optional: compare with a local LLM

Install and start Ollama, then use a model already installed on your
machine. Replace `YOUR_LOCAL_MODEL_TAG` with the tag shown by `ollama list`.

```bash
python benchmark.py --split dev --ollama-model YOUR_LOCAL_MODEL_TAG --out runs/llm-dev
```

Run the development split first because this mode makes multiple local
inference requests per question. For published results, record the exact
model tag and digest, Ollama version, and experiment command. A fixed seed
and low temperature do not guarantee bit-for-bit identical inference.

## Limitations

The default run measures a retrieval-plus-extraction pipeline, not LLM
reasoning. The benchmark uses explicit semester strings, precise semester
metadata, short templated documents, and one gold citation per answer.
It does not test relative dates, multiple revisions within a semester,
long documents, or noisy real-world data. The results characterize this
controlled synthetic setting; they should not be generalized to all RAG
systems.

## Inspecting failures

- Gold document absent: inspect ranking, query wording, and filtering.
- Gold document present but wrong answer: inspect the reader's selection.
- Correct value with wrong source: count it as a grounding failure.
- Answer returned for a missing policy: check whether the reader mistook
  a different semester or an unrelated policy for supporting evidence.

## Error Analysis (Development Split)

These examples come from `runs/dev/predictions.jsonl`.
We compare predictions for the same case across retrieval methods to trace how semester filtering (`+term`) affects system behavior:

### Case 1: Fixed by Term Filtering (`Aster:future`)
* **Question:** *"For 2031-S1: How late can I drop a class?"* (`out_of_range`, `unanswerable`)
* **Ground Truth:** Unanswerable (no `2031-S1` policy exists in the corpus).
* **Without Filter (`bm25` / `char`):** Retrieved `Aster:withdrawal:2030-S1` and returned `"week 5"` from a document for the wrong semester (`false_answer: true`).
* **With Filter (`bm25+term` / `char+term`):** **Fixed.** Hard-filtering by `2031-S1` returned zero matching documents, prompting the system to properly abstain instead of citing an outdated semester.

### Case 2: Persisted Despite Term Filtering (`Briar:withdrawal:2030-S1`)
* **Question:** *"For 2030-S1: What is the course withdrawal deadline?"* (`historical`, `answered`)
* **Expected Citation & Answer:** `Briar:withdrawal:2030-S1` (`"week 9"`)
* **Actual Prediction (`char+term`):** Cited `Briar:extension:2030-S1` and answered `"4 hours"`.
* **Failure Diagnosis (Ranking & Reader Step):** Notably, `char+term` **did retrieve** the gold document in its top-3 results (`retrieved_ids: ["Briar:extension:2030-S1", "Briar:transcript:2030-S1", "Briar:withdrawal:2030-S1"]`, `retrieval_hit: true`). Thus, the retrieval filter succeeded, but the failure occurred at the **ranking and extractive reader step**: because the gold document was ranked third behind a lexical distractor (`extension:2030-S1`), the top-1 extractive reader extracted the wrong span. *(By contrast, `bm25+term` failed earlier at the **retrieval step** with `retrieval_hit: false`.)*

## Extension Study: Metadata Noise & Soft-Weighting (`test` Split)

In real-world document repositories, semester metadata tags can be mislabeled. To evaluate when hard filtering (`+term`) becomes unreliable, we injected controlled metadata noise (`--noise-rate` $\in \{0.0, 0.1, 0.2, 0.4\}$, `--noise-seed 42`) and compared three retrieval variants: **No Filter**, **Hard Filter (`+term`)**, and **Soft-Weighting (`+soft`, $1.25\times$ score boost)**. Note that `--noise-rate` specifies the per-document probability of flipping the observed semester label (rather than an exact percentage of flipped documents), while document text and gold labels remain unchanged.

![Metadata Noise vs. Performance](results/noise_curve.png)

### Reproduction Command

```bash
for rate in 0.0 0.1 0.2 0.4; do
  python benchmark.py --split test --seed 42 --k 3 \
    --noise-rate "$rate" --noise-seed 42 --out "runs/noise-test-$rate"
done
```

### Performance Across Metadata Noise Rates (`test` Split, `k=3`, `noise-seed=42`)

| Noise Rate | Retriever | No Filter (`Retrieval` / `Joint`) | Soft-Weighting `+soft` (`Retrieval` / `Joint`) | Hard Filter `+term` (`Retrieval` / `Joint`) |
| :--- | :--- | :---: | :---: | :---: |
| **0.0 (Clean)** | `bm25` | 64.8% / 51.0% | 68.5% / 51.0% | **83.3% / 57.3%** |
| **0.0 (Clean)** | `char` | 79.6% / 54.2% | **85.2%** / 54.2% | **85.2% / 63.5%** |
| **0.1** | `bm25` | 64.8% / 51.0% | 68.5% / 51.0% | **79.6% / 57.3%** |
| **0.1** | `char` | 79.6% / 54.2% | **85.2%** / 55.2% | 83.3% / **63.5%** |
| **0.2** | `bm25` | 64.8% / 51.0% | 64.8% / 51.0% | **70.4% / 55.2%** |
| **0.2** | `char` | **79.6%** / 54.2% | **79.6%** / 54.2% | 72.2% / **59.4%** |
| **0.4** | `bm25` | **64.8% / 51.0%** | 61.1% / 49.0% | 51.9% / 49.0% |
| **0.4** | `char` | **79.6% / 54.2%** | 72.2% / 52.1% | 53.7% / 51.0% |

### Key Findings

1. **Hard Filtering Underperformed the Unfiltered Baseline in the 40% Noise Run:** When metadata is clean (`0.0`), `char+term` achieves the highest overall accuracy (63.5%). However, in the `0.4` noise run (`noise-seed=42`), hard filtering drops gold documents whose labels were flipped, causing `char+term` retrieval hit@3 to drop from **85.2% to 53.7%** and joint accuracy to fall to **51.0%**—underperforming the unfiltered `char` baseline (54.2%).
2. **Soft-Weighting Retains More Valid Candidates Than Hard Filtering Under Noise:** At `0.4` noise, `char+soft` maintains a **72.2%** retrieval hit@3 (+18.5 percentage points over hard filtering, though still below the unfiltered 79.6% baseline), showing that soft boosting preserves mislabeled gold documents inside the top-$k$ candidate pool rather than discarding them outright.
3. **Higher Overall Accuracy Did Not Always Mean Better Answers on Answerable Questions:** At `0.2` noise, `char+term` scored higher overall (57/96 vs. 52/96), but `char+soft` answered and cited slightly more answerable cases correctly (**28/54 vs. 27/54**). Hard filtering led overall solely because it abstained correctly on six `out_of_range` questions (0% false answer rate on `out_of_range`, 66.7% across all 18 unanswerable cases) that soft weighting answered incorrectly (100% false answer rate).
