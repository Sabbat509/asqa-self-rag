# ASQA Self-RAG

Self-RAG-style retrieval-augmented generation evaluation on the ASQA dev set from Google Research ASQA.

This repo contains only the Self-RAG variant. Each ambiguous ASQA question retrieves top passages from the shared full Wikipedia vector index with `all-MiniLM-L6-v2`; `gemma2:2b` generates the answer and then produces a Self-RAG reflection payload with retrieval/support/utility judgments.

## Result

Dataset: ASQA dev split, 948 ambiguous questions.

| Method | R-L | Faith. | Rel. | G-Sem | EM/DR | Tok |
|---|---:|---:|---:|---:|---:|---:|
| Self-RAG | 33.26 | 70.49 | 58.64 | 50.04 | 22.97/28.14 | 80.46 |

LaTeX row:

```latex
Self-RAG & 33.26 & 70.49 & 58.64 & 50.04 & 22.97/28.14 & 80.46
```

## Modifications / Adaptations

The official ASQA dataset is used without changing the questions, disambiguated QA pairs, or long-answer references. The changes in this repo are only for the RAG experiment setup:

- Used the public ASQA dev split from `ASQA.json` because the official test set is not released.
- Adapted [`akariasai/self-rag`](https://github.com/akariasai/self-rag) into a local two-step flow: always retrieve, generate an answer, then ask the local model for reflection tokens/judgments.
- Retrieved from a prebuilt full Wikipedia vector index rather than from ASQA gold annotations.
- Used `gemma2:2b` locally through Ollama for answer generation, Self-RAG reflection, and judge-based metrics.
- Added local judge-based `Faith.`, `Rel.`, and `G-Sem` scoring to match the long-form table metrics.
- Reported `EM/DR` as `STR-EM/DR`: `STR-EM` follows ASQA short-answer exact-presence scoring, while `DR` follows the official `sqrt(rougeLsum * QA-F1)` form with `QA-F1` approximated from short-answer presence/F1 because the heavyweight RoBERTa SQuAD inference stage was not run.
- Logged retrieved contexts, Self-RAG reflection payloads, and raw judge outputs in `results/records.jsonl` for auditability.

## Metrics

- `R-L`: official-style ROUGE-Lsum F1 against the best ASQA long-answer reference.
- `Faith.`: local Gemma judge score for support by retrieved Wikipedia excerpts.
- `Rel.`: local Gemma judge score for relevance/completeness to the ambiguous question.
- `G-Sem`: local Gemma semantic-equivalence judge score against the reference answer.
- `EM/DR`: `STR-EM / DR`, where DR uses the ASQA combined score formula.
- `Tok`: average normalized output-token count.

## Files

- `evaluate_asqa_self_rag.py`: ASQA Self-RAG evaluator.
- `evaluate_asqa_naive_rag.py`: shared ASQA metric/retrieval helpers used by the evaluator.
- `self_rag/`: Self-RAG reflection parsing helpers.
- `naive_rag/`: retrieval and Ollama/OpenAI-compatible LLM client helpers.
- `raw/ASQA.json`: official ASQA train/dev data.
- `results/summary.json`: final metrics.
- `results/predictions.json`: ASQA-format prediction dictionary.
- `results/predictions.csv`: generated predictions.
- `results/records.jsonl`: full per-example records with retrieved contexts, reflections, and judge outputs.

The full Wikipedia index is not committed because it is several GB. Place or symlink it at `result/naive_rag/` with `manifest.json`, `chunks.jsonl`, and `embeddings.npy`.

## Reproduce

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt rouge-score nltk
ollama serve
ollama pull gemma2:2b

python evaluate_asqa_self_rag.py \
  --asqa-file raw/ASQA.json \
  --index-dir result/naive_rag \
  --output-dir results \
  --model gemma2:2b \
  --resume
```
