# ChronoRAG-Bench results

Split: `test` · Seed: `42` · k: `3` · Reader: `extractive`

| Method | Retrieval hit@k ↑ | Answer exact ↑ | Correct citation ↑ | Joint accuracy ↑ | False answer on unanswerable ↓ |
|---|---:|---:|---:|---:|---:|
| bm25 | 35/54 (64.8%) | 25/54 (46.3%) | 25/54 (46.3%) | 49/96 (51.0%) | 18/18 (100.0%) |
| bm25+term | 45/54 (83.3%) | 25/54 (46.3%) | 25/54 (46.3%) | 55/96 (57.3%) | 12/18 (66.7%) |
| char | 43/54 (79.6%) | 28/54 (51.9%) | 28/54 (51.9%) | 52/96 (54.2%) | 18/18 (100.0%) |
| char+term | 46/54 (85.2%) | 31/54 (57.4%) | 31/54 (57.4%) | 61/96 (63.5%) | 12/18 (66.7%) |

## Breakdown by case type

| Method | Case type | Joint accuracy |
|---|---|---:|
| bm25 | current | 11/24 (45.8%) |
| bm25 | historical | 14/30 (46.7%) |
| bm25 | missing_topic | 0/6 (0.0%) |
| bm25 | missing_version | 0/6 (0.0%) |
| bm25 | out_of_range | 0/6 (0.0%) |
| bm25 | unspecified_term | 24/24 (100.0%) |
| bm25+term | current | 11/24 (45.8%) |
| bm25+term | historical | 14/30 (46.7%) |
| bm25+term | missing_topic | 0/6 (0.0%) |
| bm25+term | missing_version | 0/6 (0.0%) |
| bm25+term | out_of_range | 6/6 (100.0%) |
| bm25+term | unspecified_term | 24/24 (100.0%) |
| char | current | 12/24 (50.0%) |
| char | historical | 16/30 (53.3%) |
| char | missing_topic | 0/6 (0.0%) |
| char | missing_version | 0/6 (0.0%) |
| char | out_of_range | 0/6 (0.0%) |
| char | unspecified_term | 24/24 (100.0%) |
| char+term | current | 15/24 (62.5%) |
| char+term | historical | 16/30 (53.3%) |
| char+term | missing_topic | 0/6 (0.0%) |
| char+term | missing_version | 0/6 (0.0%) |
| char+term | out_of_range | 6/6 (100.0%) |
| char+term | unspecified_term | 24/24 (100.0%) |

## Paired changes from term filtering

| Retriever | Fixed (wrong → right) | Regressed (right → wrong) |
|---|---:|---:|
| bm25 | 6 | 0 |
| char | 9 | 0 |

Clarification is a shared rule, not a learned capability. Inspect `errors.jsonl` for wrong answers and wrong citations.
