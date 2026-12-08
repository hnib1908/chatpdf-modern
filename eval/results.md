# Retrieval Benchmark Results (Deterministic Offline Concept Embedder)

Dataset: `20 chunks` · `20 bilingual queries` (10 exact-code + 10 semantic-paraphrase).

| Retrieval Mode | Hit@1 | Hit@3 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|
| `vector` | 65.0% (13/20) | 85.0% | 95.0% | 0.775 |
| `bm25` | 85.0% (17/20) | 95.0% | 100.0% | 0.902 |
| `hybrid` | 80.0% (16/20) | 100.0% | 100.0% | 0.900 |
