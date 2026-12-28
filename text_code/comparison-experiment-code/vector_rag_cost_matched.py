# -*- coding: utf-8 -*-
r"""
B1 cost-matched vector-RAG baseline.

This script keeps the original B1 question set, corpus, embedding model,
generation model and decoding temperature. It increases only the retrieval
context budget so that the estimated mean total token use matches C1.
"""

import argparse
import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

from vector_rag import QA_TEMPLATE, INDEX_DIR, QUESTIONS_FILE

HERE = Path(__file__).resolve().parent
CHUNKS_PATH = HERE / "corpus_chunks.jsonl"
QUERY_PREFIX = "Represent this question for searching relevant passages: "
MODEL = "gpt-4o-mini"
C1_MEAN_TOTAL_TOKENS = 8710.7
B1_MEAN_OUTPUT_TOKENS = 445.5


def log(fp, message):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    fp.write(line + "\n")
    fp.flush()


def load_questions(limit):
    if QUESTIONS_FILE.suffix.lower() == ".csv":
        frame = pd.read_csv(QUESTIONS_FILE, encoding="utf-8-sig")
    else:
        frame = pd.read_excel(QUESTIONS_FILE, sheet_name="Sheet1")
    questions = [str(value).strip() for value in frame["Test Question"].tolist()]
    return [question for question in questions if question][:limit]


def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def deduplicate(indices, distances, chunks, keep):
    seen = set()
    retained = []
    for rank, (index, distance) in enumerate(zip(indices, distances), 1):
        chunk = chunks[int(index)]
        digest = hashlib.md5(chunk["text"].encode("utf-8", "ignore")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        retained.append({
            "rank": rank,
            "index": int(index),
            "distance": float(distance),
            "doc_id": chunk["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
        })
        if len(retained) >= keep:
            break
    return retained


def build_context(documents):
    return "\n\n".join(
        f"[Passage {number} | {document['doc_id']}]\n{document['text']}"
        for number, document in enumerate(documents, 1)
    )


def call_chat_completion(prompt, api_key, base_url):
    endpoint = base_url.rstrip("/") if base_url else "https://api.openai.com/v1"
    endpoint += "/chat/completions"
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODEL, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    answer = payload["choices"][0]["message"]["content"].strip()
    usage = payload.get("usage", {})
    return answer, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def completed_ids(path):
    done = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record.get("answer") and not record.get("error"):
                    done[int(record["qid"])] = record
            except Exception:
                continue
    return done


def write_summary(path, records, started_at):
    successes = [record for record in records if not record.get("error")]
    summary = {
        "n_questions": len(records),
        "n_success": len(successes),
        "n_error": len(records) - len(successes),
        "total_calls": sum(record["n_llm_calls"] for record in records),
        "total_tokens_in": sum(record["tokens_in"] for record in records),
        "total_tokens_out": sum(record["tokens_out"] for record in records),
        "mean_tokens_in": round(sum(record["tokens_in"] for record in records) / max(len(records), 1), 1),
        "mean_tokens_out": round(sum(record["tokens_out"] for record in records) / max(len(records), 1), 1),
        "mean_total_tokens": round(sum(record["tokens_in"] + record["tokens_out"] for record in records) / max(len(records), 1), 1),
        "mean_latency_s": round(sum(record["latency_s"] for record in records) / max(len(records), 1), 2),
        "mean_passages": round(sum(record["n_passages"] for record in records) / max(len(records), 1), 2),
        "wall_clock_s": round(time.time() - started_at, 1),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def dry_run(questions, top_k, keep, output_path):
    import tiktoken

    chunks = load_chunks()
    index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
    if len(chunks) != index.ntotal:
        raise ValueError(f"Chunk count {len(chunks)} does not match index size {index.ntotal}")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    query_vectors = model.encode(
        [QUERY_PREFIX + question for question in questions],
        batch_size=16,
        normalize_embeddings=True,
    ).astype("float32")
    distances, indices = index.search(query_vectors, top_k)
    encoder = tiktoken.get_encoding("o200k_base")
    rows = []
    for question_number, question in enumerate(questions, 1):
        documents = deduplicate(indices[question_number - 1], distances[question_number - 1], chunks, keep)
        prompt = QA_TEMPLATE.replace("{context}", build_context(documents)).replace("{question}", question)
        rows.append({
            "qid": question_number,
            "question": question,
            "estimated_input_tokens": len(encoder.encode(prompt)),
            "n_passages": len(documents),
            "sources": [document["doc_id"] for document in documents],
        })
    mean_input = float(np.mean([row["estimated_input_tokens"] for row in rows]))
    estimated_total = mean_input + B1_MEAN_OUTPUT_TOKENS
    report = {
        "n_questions": len(rows),
        "top_k": top_k,
        "keep": keep,
        "query_prefix": QUERY_PREFIX,
        "estimated_mean_input_tokens": round(mean_input, 1),
        "historical_B1_mean_output_tokens": B1_MEAN_OUTPUT_TOKENS,
        "estimated_mean_total_tokens": round(estimated_total, 1),
        "C1_mean_total_tokens": C1_MEAN_TOTAL_TOKENS,
        "relative_difference_from_C1": round((estimated_total / C1_MEAN_TOTAL_TOKENS - 1) * 100, 3),
        "rows": rows,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--keep", type=int, default=15)
    parser.add_argument("--out", default=str(HERE / "vector_rag_cost_matched_100.jsonl"))
    parser.add_argument("--log", default=str(HERE / "vector_rag_cost_matched_100.log"))
    parser.add_argument("--summary", default=str(HERE / "vector_rag_cost_matched_100_summary.json"))
    parser.add_argument("--dry-run-report", default=str(HERE / "vector_rag_cost_matched_preflight.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    questions = load_questions(args.limit)
    if args.dry_run:
        report = dry_run(questions, args.top_k, args.keep, Path(args.dry_run_report))
        printable = {key: value for key, value in report.items() if key != "rows"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
        return

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running the cost-matched baseline.")

    out_path = Path(args.out)
    log_path = Path(args.log)
    summary_path = Path(args.summary)
    done = completed_ids(out_path)
    log_handle = log_path.open("a", encoding="utf-8")
    log(log_handle, "B1 cost-matched vector RAG start")
    log(log_handle, f"questions={len(questions)} top_k={args.top_k} keep={args.keep} model={MODEL} temperature=0")
    if done:
        log(log_handle, f"resume completed={len(done)}")

    chunks = load_chunks()
    index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
    if len(chunks) != index.ntotal:
        raise ValueError(f"Chunk count {len(chunks)} does not match index size {index.ntotal}")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    started_at = time.time()
    output_handle = out_path.open("a", encoding="utf-8")
    for question_number, question in enumerate(questions, 1):
        if question_number in done:
            continue
        question_started = time.time()
        retrieval_started = time.time()
        query_vector = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).astype("float32")
        distances, indices = index.search(query_vector, args.top_k)
        documents = deduplicate(indices[0], distances[0], chunks, args.keep)
        retrieval_seconds = time.time() - retrieval_started
        prompt = QA_TEMPLATE.replace("{context}", build_context(documents)).replace("{question}", question)
        answer, tokens_in, tokens_out, error = "", 0, 0, ""
        llm_started = time.time()
        try:
            answer, tokens_in, tokens_out = call_chat_completion(prompt, api_key, base_url)
        except Exception as exc:
            error = str(exc)
        llm_seconds = time.time() - llm_started
        record = {
            "qid": question_number,
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "question": question,
            "answer": answer,
            "error": error,
            "model": MODEL,
            "temperature": 0,
            "top_k": args.top_k,
            "keep": args.keep,
            "n_llm_calls": 1,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_s": round(time.time() - question_started, 2),
            "retrieval_s": round(retrieval_seconds, 2),
            "llm_s": round(llm_seconds, 2),
            "n_passages": len(documents),
            "sources": [document["doc_id"] for document in documents],
            "source_chunk_ids": [document["chunk_id"] for document in documents],
        }
        output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        output_handle.flush()
        log(log_handle, f"[{question_number:3d}/{len(questions)}] tokens={tokens_in + tokens_out} pass={len(documents)} error={bool(error)}")
    output_handle.close()
    with out_path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    summary = write_summary(summary_path, records, started_at)
    log(log_handle, "SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log_handle.close()


if __name__ == "__main__":
    main()
