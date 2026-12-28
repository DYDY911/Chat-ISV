# -*- coding: utf-8 -*-
"""Run one controlled component ablation on the same 100-question suite."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter
from urllib.parse import urlparse

import pandas as pd


HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(
    os.environ.get("COMPONENT_OUTPUT_ROOT", str(HERE / "outputs"))
).resolve()
REPO_ROOT = HERE.parents[1]
APP_PATH = HERE / "app_c1_component_ablation.py"
QUESTIONS_FILE = REPO_ROOT / "test_data" / "evaluation_results_LLM.csv"
MANIFEST_DIR = OUTPUT_ROOT / "manifests"
VECTOR_INDEX = Path(
    os.environ.get("FAISS_DIR", str(REPO_ROOT / "test_data" / "env_faiss_index"))
)

CONFIG_NAMES = {
    "G1": "G1_Explicit_only",
    "G2": "G2_No_Chunk_MENTIONS",
    "G3": "G3_Exact_name",
    "G4": "G4_No_provenance_context",
}
LOCAL_PREFIX = (
    "**📚 [Local DB] Answer formulated based on domain-specific literature:**"
)
WIKI_PREFIX = "**🌐 [Web API] Global knowledge fallback:**"


def now_text() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_app(module_name: str):
    loader = importlib.machinery.SourceFileLoader(module_name, str(APP_PATH))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise RuntimeError("Unable to import the component-ablation app.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader.exec_module(module)
    return module


def load_latest(path: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                qid = int(record["qid"])
            except Exception:
                continue
            records[qid] = record
    return records


def strip_prefix(answer: str) -> str:
    text = str(answer or "").strip()
    for prefix in (LOCAL_PREFIX, WIKI_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def classify_route(answer: str) -> str:
    text = str(answer or "").strip()
    if WIKI_PREFIX in text[:180]:
        return "Wiki"
    if LOCAL_PREFIX in text[:180]:
        return "Vector"
    if text.startswith(("System Error", "ERROR")):
        return "Error"
    normalized = text.strip('"').strip("'").rstrip(".").strip().lower()
    if normalized == "not found" or "Sorry, no relevant information" in text:
        return "Not found"
    return "Graph"


def graph_state(app) -> dict:
    if app.graph is None or app.neo4j_driver is None:
        raise RuntimeError("Neo4j graph is unavailable.")
    database = os.environ.get("NEO4J_DATABASE", "neo4j")
    with app.neo4j_driver.session(database=database) as session:
        record = session.run(
            """
            MATCH (n)
            WITH count(n) AS nodes
            MATCH ()-[r]->()
            RETURN nodes, count(r) AS relationships
            """
        ).single()
        inferred = session.run(
            """
            MATCH ()-[r]->()
            WHERE coalesce(r.relation_source, '') IN
                  ['inferred_by_model', 'inferred_by_heuristic']
               OR coalesce(r.inferred_reason, '') <> ''
               OR type(r) = 'INFERRED_CONTROLLED_BY'
            RETURN count(r) AS count
            """
        ).single()["count"]
        chunks = session.run(
            "MATCH (n:Chunk) RETURN count(n) AS count"
        ).single()["count"]
        mentions = session.run(
            "MATCH ()-[r:MENTIONS]->() RETURN count(r) AS count"
        ).single()["count"]
    return {
        "database": database,
        "nodes": int(record["nodes"]),
        "relationships": int(record["relationships"]),
        "inferred_edges": int(inferred),
        "chunk_nodes": int(chunks),
        "mentions_edges": int(mentions),
    }


def validate_configuration(config: str, state: dict, base_state: dict) -> None:
    if config == "G1":
        if state["inferred_edges"] != 0:
            raise RuntimeError(
                f"G1 graph still has {state['inferred_edges']} inferred edges."
            )
    elif config == "G2":
        if state["chunk_nodes"] != 0 or state["mentions_edges"] != 0:
            raise RuntimeError("G2 graph still contains Chunk nodes or MENTIONS.")
    elif config == "G4":
        if (
            state["nodes"] != base_state["nodes"]
            or state["relationships"] != base_state["relationships"]
        ):
            raise RuntimeError("G4 must use the unmodified base graph.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIG_NAMES), required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--qids", help="Comma-separated one-based question IDs")
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def read_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name="Sheet1")


def main() -> None:
    args = parse_args()
    config_name = CONFIG_NAMES[args.config]
    out_dir = OUTPUT_ROOT / config_name
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run_log.jsonl"
    console_path = out_dir / "run_console.log"
    summary_path = out_dir / "run_summary.md"
    meta_path = out_dir / "run_meta.json"
    started_at = now_text()

    def console(message: str) -> None:
        line = (
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"{message}"
        )
        print(line, flush=True)
        with console_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    os.environ["TIER_MODE"] = "full"
    os.environ["PROVENANCE_CONTEXT"] = "off" if args.config == "G4" else "full"
    if urlparse(os.environ.get("NEO4J_URI", "")).hostname in {
        "127.0.0.1",
        "localhost",
    }:
        os.environ["NEO4J_LOCAL_SCHEMA_FALLBACK"] = "1"
    console(
        f"START config={config_name} provenance={os.environ['PROVENANCE_CONTEXT']} "
        f"limit={args.limit}"
    )
    try:
        app = load_app(f"component_ablation_{args.config.lower()}")
        state = graph_state(app)
        base_manifest = MANIFEST_DIR / "base_graph.json"
        if not base_manifest.exists():
            raise RuntimeError(f"Base graph manifest is missing: {base_manifest}")
        base_payload = json.loads(base_manifest.read_text(encoding="utf-8"))
        base_state = base_payload.get("after", base_payload)
        validate_configuration(args.config, state, base_state)
        if app.vectorstore is None:
            raise RuntimeError("FAISS vector store is unavailable.")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        console("PREFLIGHT_FAILED " + error)
        summary_path.write_text(
            f"# {config_name} run failed\n\n- Error: `{error}`\n",
            encoding="utf-8",
        )
        meta_path.write_text(
            json.dumps(
                {
                    "config": config_name,
                    "status": "failed",
                    "started_at": started_at,
                    "finished_at": now_text(),
                    "error": error,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise SystemExit(2)

    frame = read_questions(QUESTIONS_FILE)
    questions = [
        str(value).strip()
        for value in frame["Test Question"].tolist()
        if str(value).strip()
    ][: args.limit]
    if args.qids:
        requested = [
            int(value.strip()) for value in args.qids.split(",") if value.strip()
        ]
        selected = [(qid, questions[qid - 1]) for qid in requested]
    else:
        selected = list(enumerate(questions, 1))

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required.")
    existing = load_latest(run_path)
    successful_done = {
        qid
        for qid, record in existing.items()
        if not (record.get("Error") or record.get("error"))
    }
    console(
        f"graph_state={json.dumps(state, ensure_ascii=False)} "
        f"resume_done={len(successful_done)}"
    )
    with run_path.open("a", encoding="utf-8") as out_handle:
        for qid, question in selected:
            if qid in successful_done:
                continue
            question_started = time.perf_counter()
            answer = ""
            error = ""
            calls = 0
            tokens_in = 0
            tokens_out = 0
            attempts = 0
            attempt_errors = []
            stage_timing = {}
            for attempt in range(1, args.retries + 1):
                attempts = attempt
                try:
                    app.reset_llm_usage()
                    history = []
                    for _ in app.answer_question(
                        question, history, api_key, base_url
                    ):
                        pass
                    answer = history[-1].get("content", "") if history else ""
                    stage_timing = dict(
                        getattr(app, "LAST_STAGE_TIMING", {}) or {}
                    )
                    usage = app.snapshot_llm_usage()
                    calls += int(usage["successful_requests"])
                    tokens_in += int(usage["prompt_tokens"])
                    tokens_out += int(usage["completion_tokens"])
                    if not str(answer).strip():
                        raise RuntimeError("empty final answer")
                    if str(answer).strip().startswith(("System Error", "ERROR")):
                        raise RuntimeError(str(answer))
                    error = ""
                    break
                except Exception as exc:
                    error = str(exc)
                    attempt_errors.append(error)
                    console(
                        f"retry config={config_name} qid={qid} "
                        f"attempt={attempt}/{args.retries} "
                        f"error={error[:240].replace(chr(10), ' ')}"
                    )
                    if attempt < args.retries:
                        time.sleep(min(2 * attempt, 6))
            runtime_s = round(time.perf_counter() - question_started, 3)
            route = "Error" if error else classify_route(answer)
            display_answer = "Not found" if error else strip_prefix(answer)
            record = {
                "qid": qid,
                "ts": now_text(),
                "question": question,
                "answer": display_answer,
                "route": route,
                "Error": error,
                "Runtime_sec": runtime_s,
                "n_llm_calls": calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "attempts": attempts,
                "attempt_errors": attempt_errors,
                "stage_timing_ms": stage_timing,
                "config": config_name,
                "component_switch": {
                    "G1": "remove inferred semantic edges",
                    "G2": "remove Chunk nodes and MENTIONS",
                    "G3": "exact-name relation endpoint matching",
                    "G4": "remove graph provenance fields from QA context",
                }[args.config],
                "graph_state": state,
                "run_started_at": started_at,
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_handle.flush()
            console(
                f"qid={qid} route={route} runtime={runtime_s:.3f}s "
                f"calls={calls} tokens={tokens_in + tokens_out} "
                f"error={error[:120].replace(chr(10), ' ')}"
            )

    records_by_qid = load_latest(run_path)
    records = [records_by_qid[qid] for qid in sorted(records_by_qid)]
    with run_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    errors = [record for record in records if record.get("route") == "Error"]
    route_counts = Counter(record["route"] for record in records)
    total_tokens = sum(
        int(record.get("tokens_in", 0)) + int(record.get("tokens_out", 0))
        for record in records
    )
    mean_runtime = (
        sum(float(record.get("Runtime_sec", 0.0)) for record in records)
        / len(records)
        if records
        else 0.0
    )
    anomaly = (
        not records
        or len(records) != len(selected)
        or all(record["answer"].strip().lower() == "not found" for record in records)
    )
    meta = {
        "config": config_name,
        "status": "completed_with_errors" if errors else "completed",
        "started_at": started_at,
        "finished_at": now_text(),
        "n": len(records),
        "errors": len(errors),
        "route_counts": dict(route_counts),
        "total_tokens": total_tokens,
        "mean_runtime_sec": round(mean_runtime, 3),
        "anomalous": anomaly,
        "graph_state": state,
        "app_sha256": sha256(APP_PATH),
        "questions_file": str(QUESTIONS_FILE),
        "vector_index": str(VECTOR_INDEX),
        "model": "gpt-4o-mini",
        "temperature": 0,
        "provenance_context": os.environ["PROVENANCE_CONTEXT"],
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_path.write_text(
        "\n".join(
            [
                f"# {config_name} run summary",
                "",
                f"- Controlled change: {meta['graph_state']}",
                f"- Start: {started_at}",
                f"- End: {meta['finished_at']}",
                f"- Records: {len(records)}",
                f"- Errors: {len(errors)}",
                f"- Routes: `{json.dumps(dict(route_counts), ensure_ascii=False)}`",
                f"- Mean runtime: {mean_runtime:.3f} seconds",
                f"- Total tokens: {total_tokens}",
                f"- Anomalous: {'yes' if anomaly else 'no'}",
                "",
                "See `run_log.jsonl` and `run_console.log` for per-question details.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    console("END " + json.dumps(meta, ensure_ascii=False))
    if anomaly:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
