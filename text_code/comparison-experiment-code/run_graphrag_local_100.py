# -*- coding: utf-8 -*-
"""Run Microsoft GraphRAG local search on the fixed 100-question benchmark."""

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from graphrag.cli.query import _resolve_output_files
from graphrag.config.load_config import load_config
from graphrag.query.factory import get_local_search_engine
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.utils.api import get_embedding_store, load_search_prompt
from graphrag.config.embeddings import entity_description_embedding


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ROOT = HERE / "workspace"
QUESTIONS_FILE = REPO_ROOT / "test_data" / "evaluation_results_LLM.csv"
DEFAULT_OUT = HERE / "graphrag_local_100.jsonl"
RESPONSE_TYPE = "Multiple Paragraphs"


def error_record(record):
    return bool(str(record.get("error", "")).strip()) or record.get("route") == "error"


def read_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name="Sheet1")


def compact_records(path):
    latest = {}
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                qid = int(record["qid"])
            except Exception:
                continue
            previous = latest.get(qid)
            if previous is None:
                latest[qid] = record
            elif error_record(previous) and not error_record(record):
                latest[qid] = record
            elif error_record(previous) == error_record(record):
                latest[qid] = record
    records = [latest[qid] for qid in sorted(latest)]
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp, path)
    return records


def context_summary(context_data):
    summary = {}
    for key, value in (context_data or {}).items():
        if isinstance(value, pd.DataFrame):
            summary[key] = len(value)
        elif isinstance(value, list):
            summary[key] = len(value)
        elif isinstance(value, dict):
            summary[key] = len(value)
    return summary


def source_ids(context_data):
    sources = (context_data or {}).get("sources")
    if not isinstance(sources, pd.DataFrame) or sources.empty:
        return []
    for column in ("id", "title", "text_unit_ids"):
        if column in sources.columns:
            return [str(value) for value in sources[column].tolist()]
    return []


def build_engine(config):
    frames = _resolve_output_files(
        config=config,
        output_list=[
            "communities",
            "community_reports",
            "text_units",
            "relationships",
            "entities",
        ],
        optional_list=["covariates"],
    )
    if frames["multi-index"]:
        raise SystemExit("GraphRAG runner expects one single index.")

    vectors = {}
    for index, store in config.vector_store.items():
        vectors[index] = store.model_dump()
    embedding_store = get_embedding_store(
        config_args=vectors,
        embedding_name=entity_description_embedding,
    )
    prompt = load_search_prompt(config.root_dir, config.local_search.prompt)
    covariates_frame = frames["covariates"]
    covariates = (
        read_indexer_covariates(covariates_frame)
        if covariates_frame is not None
        else []
    )
    return get_local_search_engine(
        config=config,
        reports=read_indexer_reports(
            frames["community_reports"],
            frames["communities"],
            community_level=2,
        ),
        text_units=read_indexer_text_units(frames["text_units"]),
        entities=read_indexer_entities(
            frames["entities"],
            frames["communities"],
            community_level=2,
        ),
        relationships=read_indexer_relationships(frames["relationships"]),
        covariates={"claims": covariates},
        response_type=RESPONSE_TYPE,
        description_embedding_store=embedding_store,
        system_prompt=prompt,
    )


async def run_all(engine, questions, completed, out_path, retries):
    records = compact_records(out_path)
    out_handle = out_path.open("a", encoding="utf-8")
    wall_start = time.time()
    try:
        for qid, question in enumerate(questions, 1):
            if qid in completed:
                continue
            answer = ""
            error = ""
            result = None
            attempts = 0
            attempt_errors = []
            started = time.time()
            for attempt in range(1, retries + 1):
                attempts = attempt
                try:
                    result = await engine.search(question)
                    answer = str(result.response or "").strip()
                    if not answer:
                        raise RuntimeError("GraphRAG local search returned an empty answer")
                    error = ""
                    break
                except Exception as exc:
                    error = str(exc)
                    attempt_errors.append(error)
                    if attempt < retries:
                        await asyncio.sleep(min(2 ** attempt, 10))
            elapsed = round(time.time() - started, 2)
            if error:
                answer = ""
            context_data = result.context_data if result is not None else {}
            record = {
                "qid": qid,
                "question": question,
                "answer": answer,
                "error": error,
                "attempt_errors": attempt_errors,
                "attempts": attempts,
                "route": "error" if error else "graphrag_local",
                "latency_s": elapsed,
                "completion_time_s": round(float(result.completion_time), 2) if result is not None else 0,
                "n_llm_calls": int(result.llm_calls) if result is not None else 0,
                "tokens_in": int(result.prompt_tokens) if result is not None else 0,
                "tokens_out": int(result.output_tokens) if result is not None else 0,
                "context_counts": context_summary(context_data),
                "sources": source_ids(context_data),
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_handle.flush()
            print(
                "[%3d/%3d] route=%-14s %6.1fs attempts=%d calls=%d in=%6d out=%4d %s"
                % (
                    qid,
                    len(questions),
                    record["route"],
                    record["latency_s"],
                    record["attempts"],
                    record["n_llm_calls"],
                    record["tokens_in"],
                    record["tokens_out"],
                    (answer if answer else error)[:70].replace("\n", " "),
                ),
                flush=True,
            )
    finally:
        out_handle.close()

    records = compact_records(out_path)
    successful = [record for record in records if not error_record(record)]
    routes = Counter(record["route"] for record in successful)
    summary = {
        "experiment": "Microsoft GraphRAG 2.7.2 local search",
        "n": len(successful),
        "attempted_records": len(records),
        "errors": len(records) - len(successful),
        "complete": len(successful) == len(questions),
        "route_counts": dict(sorted(routes.items())),
        "total_calls": sum(record["n_llm_calls"] for record in successful),
        "tokens_in": sum(record["tokens_in"] for record in successful),
        "tokens_out": sum(record["tokens_out"] for record in successful),
        "total_tokens": sum(record["tokens_in"] + record["tokens_out"] for record in successful),
        "mean_latency_s": round(
            sum(record["latency_s"] for record in successful) / len(successful), 2
        ) if successful else 0,
        "wall_clock_s": round(time.time() - wall_start, 1),
        "graphrag_version": "2.7.2",
        "search_method": "local",
        "response_type": RESPONSE_TYPE,
        "community_level": 2,
        "model": "gpt-4o-mini",
        "embedding_model": "BAAI/bge-small-en-v1.5",
    }
    (out_path.parent / (out_path.stem + "_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    score = pd.DataFrame(
        {
            "ID": [record["qid"] for record in successful],
            "Test Question": [record["question"] for record in successful],
            "GraphRAG Answer": [record["answer"] for record in successful],
            "ExpertA": "",
            "ExpertB": "",
            "ExpertC": "",
            "ExpertD": "",
            "Notes": "",
        }
    )
    score.to_csv(
        out_path.parent / "GraphRAG_expert_scoring_template.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


def main_run(args):
    if not os.environ.get("GRAPHRAG_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        os.environ["GRAPHRAG_API_KEY"] = os.environ["OPENAI_API_KEY"]
    config = load_config(ROOT)
    questions = [
        str(value).strip()
        for value in read_questions(args.questions)["Test Question"].tolist()
        if str(value).strip()
    ][: args.limit]
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    if args.fresh and out_path.exists():
        out_path.write_text("", encoding="utf-8")
    if not out_path.exists():
        out_path.write_text("", encoding="utf-8")
    compact_records(out_path)
    with out_path.open(encoding="utf-8") as handle:
        completed = {
            int(record["qid"])
            for record in (json.loads(line) for line in handle if line.strip())
            if not error_record(record)
        }
    engine = build_engine(config)
    asyncio.run(run_all(engine, questions, completed, out_path, args.retries))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--questions", default=str(QUESTIONS_FILE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    main_run(args)


if __name__ == "__main__":
    main()
