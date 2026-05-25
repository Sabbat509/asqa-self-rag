#!/usr/bin/env python3
"""Evaluate Self-RAG-style RAG on ASQA with long-form and ASQA metrics."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from evaluate_asqa_naive_rag import (
    aggregate,
    answer_prompt,
    asqa_short_answer_scores,
    judge_score,
    load_completed,
    load_examples,
    load_index,
    retrieve,
    rouge_lsum,
    word_tokens,
)
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings
from self_rag.reflection import normalize_reflection_payload, parse_json_object, self_rag_output_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Self-RAG-style RAG on ASQA dev.")
    parser.add_argument("--asqa-file", type=Path, default=Path("datasets/asqa/raw/ASQA.json"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--index-dir", type=Path, default=Path("result/naive_rag"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/asqa/self_rag/reference_self_rag_fullwiki"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=160)
    parser.add_argument("--reflection-max-tokens", type=int, default=160)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-save-prompts", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    return parser.parse_args()


def reflection_prompt(question: str, answer: str, contexts: list[dict[str, Any]]) -> list[dict[str, str]]:
    context_text = "\n\n".join(f"[{ctx['rank']}] {ctx.get('title') or ''}\n{ctx['text']}" for ctx in contexts)
    return [
        {
            "role": "system",
            "content": (
                "You are a Self-RAG reflection module. Return only compact JSON with keys "
                "retrieval, support, utility, and doc_judgments. Use retrieval='retrieval'. "
                "support must be one of: fully supported, partially supported, no support. "
                "utility must be an integer from 1 to 5. doc_judgments is a list of "
                "{rank, relevance} where relevance is relevant or irrelevant."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\nRetrieved Wikipedia excerpts:\n{context_text}\n\n"
                f"Generated answer:\n{answer}\n\nJSON:"
            ),
        },
    ]


def reflect_answer(
    question: str,
    answer: str,
    contexts: list[dict[str, Any]],
    base_url: str,
    model_name: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    messages = reflection_prompt(question, answer, contexts)
    raw = call_chat_completion(messages, base_url, model_name, api_key, temperature, max_tokens)
    payload = normalize_reflection_payload(parse_json_object(raw), fallback_answer=answer)
    return payload, raw, messages


def self_rag_counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"retrieval": 0, "no_retrieval": 0, "fully_supported": 0, "partially_supported": 0, "no_support": 0, "avg_utility": 0.0}
    utilities = []
    for record in records:
        reflection = record.get("self_rag_reflection", {})
        counts["no_retrieval" if reflection.get("retrieval") == "[No Retrieval]" else "retrieval"] += 1
        support = reflection.get("support")
        if support == "[Fully supported]":
            counts["fully_supported"] += 1
        elif support == "[No support]":
            counts["no_support"] += 1
        else:
            counts["partially_supported"] += 1
        try:
            utilities.append(float(reflection.get("utility", 3)))
        except (TypeError, ValueError):
            utilities.append(3.0)
    if utilities:
        counts["avg_utility"] = sum(utilities) / len(utilities)
    return counts


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    predictions_path = args.output_dir / "predictions.csv"
    predictions_json_path = args.output_dir / "predictions.json"
    summary_path = args.output_dir / "summary.json"

    load_default_env_files(args.env_file)
    base_url, model_name, api_key = resolve_llm_settings(args.base_url, args.model)

    examples = load_examples(args.asqa_file, args.split)[args.start :]
    if args.limit is not None:
        examples = examples[: args.limit]

    embedder = SentenceTransformer(args.embedding_model, device=args.device)
    chunks, embeddings, manifest = load_index(args.index_dir)

    completed = load_completed(records_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    all_records = []
    if args.resume and records_path.exists():
        with records_path.open("r", encoding="utf-8") as f:
            all_records = [json.loads(line) for line in f if line.strip()]

    with records_path.open(mode, encoding="utf-8") as out:
        for example in examples:
            if example["id"] in completed:
                continue
            contexts = retrieve(chunks, embeddings, example["question"], embedder, args.top_k)
            messages = answer_prompt(example["question"], contexts)
            prediction = call_chat_completion(messages, base_url, model_name, api_key, args.answer_temperature, args.answer_max_tokens)
            reflection, reflection_raw, reflection_messages = reflect_answer(
                example["question"], prediction, contexts, base_url, model_name, api_key,
                args.answer_temperature, args.reflection_max_tokens,
            )
            reference = example["references"][0] if example["references"] else ""
            r_l = rouge_lsum(prediction, example["references"])
            short_scores = asqa_short_answer_scores(prediction, example["qa_pairs"])
            faith, faith_raw = judge_score("faithfulness", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            rel, rel_raw = judge_score("relevance", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            g_sem, g_sem_raw = judge_score("g_sem", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            record = {
                "id": example["id"],
                "question": example["question"],
                "references": example["references"],
                "qa_pairs": example["qa_pairs"],
                "prediction": prediction,
                "self_rag_output": self_rag_output_text(reflection),
                "self_rag_reflection": reflection,
                "self_rag_reflection_raw": reflection_raw,
                "retrieved_contexts": contexts,
                "metrics": {"R-L": r_l, "Faith.": faith, "Rel.": rel, "G-Sem": g_sem, "Tok": len(word_tokens(prediction)), **short_scores},
                "judge_outputs": {"Faith.": faith_raw, "Rel.": rel_raw, "G-Sem": g_sem_raw},
            }
            if not args.no_save_prompts:
                record["answer_prompt"] = messages
                record["reflection_prompt"] = reflection_messages
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            all_records.append(record)
            if args.sleep_sec:
                time.sleep(args.sleep_sec)
            if args.progress_every and len(all_records) % args.progress_every == 0:
                metrics = aggregate(all_records)
                print(
                    f"{len(all_records)}/{len(examples)} examples | R-L {metrics['R-L']:.2f} "
                    f"Faith. {metrics['Faith.']:.2f} Rel. {metrics['Rel.']:.2f} G-Sem {metrics['G-Sem']:.2f} "
                    f"EM/DR {metrics['EM/DR']} Tok {metrics['Tok']:.2f}",
                    flush=True,
                )

    metrics = aggregate(all_records)
    predictions_json_path.write_text(json.dumps({r["id"]: r["prediction"] for r in all_records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "prediction", "self_rag_output"])
        writer.writeheader()
        for record in all_records:
            writer.writerow({key: record[key] for key in writer.fieldnames})
    summary = {
        "count": len(all_records),
        "config": {
            "dataset": "asqa",
            "source": "google-research/language/language/asqa + gs://gresearch/ASQA/data/ASQA.json",
            "split": args.split,
            "rag": "self_rag",
            "retrieval_scope": "fullwiki",
            "top_k": args.top_k,
            "self_rag_source": "akariasai/self-rag adapted two-step local flow",
            "mode": "always_retrieve",
            "model_name": model_name,
            "embedding_model": args.embedding_model,
            "index_manifest": {k: manifest.get(k) for k in ["chunk_count", "embedding_model", "index_type"]},
            "metrics": ["R-L", "Faith.", "Rel.", "G-Sem", "EM/DR", "Tok"],
            "em_dr_note": "EM/DR is reported as STR-EM/DR. DR uses official sqrt(rougeLsum * QA-F1) form with QA-F1 approximated from short-answer presence/F1 because the heavyweight RoBERTa QA stage was not run.",
        },
        "metrics": metrics,
        "self_rag": self_rag_counts(all_records),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Records: {records_path}")
    print(f"Predictions CSV: {predictions_path}")
    print(f"Predictions JSON: {predictions_json_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
