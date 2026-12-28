# -*- coding: utf-8 -*-
"""Run one C2/C3/C4/C1_VF hierarchy configuration on all 100 questions."""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

import pandas as pd


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("HIERARCHY_OUTPUT_ROOT", str(HERE / "outputs"))
)
APP_PATH = HERE / "app_c1_original_hierarchy_optimized_v2.py"
QUESTIONS_FILE = REPO_ROOT / "test_data" / "evaluation_results_LLM.csv"
EXPECTED_GRAPH = (27180, 81779)
CONFIG_MODES = {
    "C2": "graph_only",
    "C3": "graph_vector",
    "C4": "vector_only",
    "C1_VF": "vector_first",
}

LOCAL_PREFIX = (
    "**📚 [Local DB] Answer formulated based on domain-specific literature:**"
)
WIKI_PREFIX = "**🌐 [Web API] Global knowledge fallback:**"


def now_text() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name="Sheet1")


def load_app(module_name: str):
    loader = importlib.machinery.SourceFileLoader(module_name, str(APP_PATH))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise RuntimeError("Unable to import hierarchy app.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader.exec_module(module)
    return module


def strip_prefix(answer: str) -> str:
    text = str(answer or "").strip()
    for prefix in (LOCAL_PREFIX, WIKI_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def classify_route(answer: str, explicit_route: str | None = None) -> str:
    if explicit_route:
        route = explicit_route.lower()
        if route in {"wiki", "wikipedia"}:
            return "Wiki"
        if route == "vector":
            return "Vector"
        if route == "graph":
            return "Graph"
        if route == "not_found":
            return "Not found"
        if route == "error":
            return "Error"

    text = str(answer or "").strip()
    if WIKI_PREFIX in text[:180]:
        return "Wiki"
    if LOCAL_PREFIX in text[:180]:
        return "Vector"
    if text.startswith("System Error") or text.startswith("ERROR"):
        return "Error"
    normalized = text.strip('"').strip("'").rstrip(".").strip().lower()
    if (
        normalized == "not found"
        or "Sorry, no relevant information" in text
    ):
        return "Not found"
    return "Graph"


def is_error_text(text: str) -> bool:
    return str(text or "").strip().startswith(("System Error", "ERROR"))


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
            previous = records.get(qid)
            if previous is None:
                records[qid] = record
            elif (
                (previous.get("Error") or previous.get("error"))
                and not (record.get("Error") or record.get("error"))
            ):
                records[qid] = record
            else:
                records[qid] = record
    return records


def verify_graph(app) -> dict:
    if app.graph is None or app.neo4j_driver is None:
        raise RuntimeError("Neo4j graph is unavailable.")
    database = os.environ.get("NEO4J_DATABASE", "186a3125")
    query = (
        "MATCH (n) WITH count(n) AS nodes "
        "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships"
    )
    with app.neo4j_driver.session(database=database) as session:
        record = session.run(query).single()
    signature = {
        "database": database,
        "nodes": int(record["nodes"]),
        "relationships": int(record["relationships"]),
    }
    if (signature["nodes"], signature["relationships"]) != EXPECTED_GRAPH:
        raise RuntimeError(
            "Unexpected graph signature: %s" % json.dumps(signature, ensure_ascii=False)
        )
    return signature


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIG_MODES), required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--qids", help="Comma-separated 1-based question IDs")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    mode = CONFIG_MODES[args.config]
    out_dir = args.out_dir or (OUTPUT_ROOT / args.config)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run_log.jsonl"
    console_path = out_dir / "run_console.log"
    summary_path = out_dir / "run_summary.md"
    meta_path = out_dir / "run_meta.json"
    started_at = now_text()
    wall_start = time.time()

    def console(message: str) -> None:
        line = "[%s] %s" % (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            message,
        )
        print(line, flush=True)
        with console_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    os.environ["TIER_MODE"] = mode
    console("START config=%s mode=%s limit=%d" % (args.config, mode, args.limit))
    try:
        app = load_app("night_hierarchy_%s" % args.config.lower())
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
        console("APP_IMPORT_FAILED " + error)
        summary_path.write_text(
            "# %s run failed\n\n- Started: %s\n- Finished: %s\n- Error: `%s`\n"
            % (args.config, started_at, now_text(), error),
            encoding="utf-8",
        )
        meta_path.write_text(
            json.dumps(
                {
                    "config": args.config,
                    "mode": mode,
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

    signature = None
    try:
        if mode != "vector_only":
            signature = verify_graph(app)
        if mode != "graph_only" and app.vectorstore is None:
            raise RuntimeError("FAISS vector store is unavailable.")
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
        console("PREFLIGHT_FAILED " + error)
        summary_path.write_text(
            "# %s run failed\n\n- Started: %s\n- Finished: %s\n- Error: `%s`\n"
            % (args.config, started_at, now_text(), error),
            encoding="utf-8",
        )
        meta_path.write_text(
            json.dumps(
                {
                    "config": args.config,
                    "mode": mode,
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

    existing = load_latest(run_path)
    successful_done = {
        qid
        for qid, record in existing.items()
        if not (record.get("Error") or record.get("error"))
    }
    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required.")
    from langchain_community.callbacks import get_openai_callback

    console("graph_signature=" + json.dumps(signature, ensure_ascii=False))
    console(
        "resume_done=%d vector_store=%s"
        % (len(successful_done), getattr(app, "vectorstore", None) is not None)
    )
    out_handle = run_path.open("a", encoding="utf-8")
    for position, (qid, question) in enumerate(selected, 1):
        if qid in successful_done:
            continue
        q_started = time.perf_counter()
        answer = ""
        error = ""
        calls = 0
        tokens_in = 0
        tokens_out = 0
        attempts = 0
        attempt_errors = []
        explicit_route = None
        details = {}
        stage_timing = {}

        for attempt in range(1, args.retries + 1):
            attempts = attempt
            try:
                with get_openai_callback() as callback:
                    if mode == "vector_first":
                        answer, explicit_route, details = app.answer_question_vector_first(
                            question, api_key, base_url
                        )
                        stage_timing = details.get("stage_timing", {})
                    else:
                        history = []
                        for _ in app.answer_question(
                            question, history, api_key, base_url
                        ):
                            pass
                        answer = history[-1].get("content", "") if history else ""
                        stage_timing = dict(
                            getattr(app, "LAST_STAGE_TIMING", {}) or {}
                        )
                calls += callback.successful_requests
                tokens_in += callback.prompt_tokens
                tokens_out += callback.completion_tokens
                if not str(answer).strip():
                    raise RuntimeError("empty final answer")
                if is_error_text(answer):
                    raise RuntimeError(str(answer))
                error = ""
                break
            except Exception as exc:
                error = str(exc)
                attempt_errors.append(error)
                console(
                    "retry config=%s qid=%d attempt=%d/%d error=%s"
                    % (
                        args.config,
                        qid,
                        attempt,
                        args.retries,
                        error[:240].replace("\n", " "),
                    )
                )
                if attempt < args.retries:
                    time.sleep(min(2 * attempt, 6))

        runtime_s = round(time.perf_counter() - q_started, 3)
        if error:
            display_answer = "Not found"
            route = "Error"
        else:
            display_answer = strip_prefix(answer)
            route = classify_route(answer, explicit_route)

        record = {
            "qid": qid,
            "ts": now_text(),
            "question": question,
            "answer": display_answer,
            "route": route,
            "route_raw": explicit_route or classify_route(answer),
            "Error": error,
            "Runtime_sec": runtime_s,
            "n_llm_calls": calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "attempts": attempts,
            "attempt_errors": attempt_errors,
            "stage_timing_ms": stage_timing,
            "config": args.config,
            "tier_mode": mode,
            "graph_signature": signature,
            "run_started_at": started_at,
            "details": details,
        }
        out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_handle.flush()
        console(
            "qid=%d route=%s runtime=%.3fs calls=%d tokens=%d error=%s"
            % (
                qid,
                route,
                runtime_s,
                calls,
                tokens_in + tokens_out,
                error[:120].replace("\n", " "),
            )
        )
    out_handle.close()

    records_by_qid = load_latest(run_path)
    records = [records_by_qid[qid] for qid in sorted(records_by_qid)]
    with run_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    finished_at = now_text()
    route_counts = Counter(record["route"] for record in records)
    errors = [
        record
        for record in records
        if record.get("Error") or record.get("route") == "Error"
    ]
    total_tokens = sum(
        int(record.get("tokens_in", 0)) + int(record.get("tokens_out", 0))
        for record in records
    )
    mean_runtime = (
        sum(float(record.get("Runtime_sec", 0.0)) for record in records) / len(records)
        if records
        else 0.0
    )
    anomaly = (
        len(records) != len(selected)
        or not records
        or sum(record["answer"].strip().lower() == "not found" for record in records) == len(records)
    )
    meta = {
        "config": args.config,
        "mode": mode,
        "status": "completed_with_errors" if errors else "completed",
        "started_at": started_at,
        "finished_at": finished_at,
        "n": len(records),
        "errors": len(errors),
        "route_counts": dict(route_counts),
        "total_tokens": total_tokens,
        "mean_runtime_sec": round(mean_runtime, 3),
        "anomalous": anomaly,
        "graph_signature": signature,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(
        "\n".join(
            [
                "# %s run summary" % args.config,
                "",
                "- Mode: `%s`" % mode,
                "- Started: %s" % started_at,
                "- Finished: %s" % finished_at,
                "- Completed records: %d" % len(records),
                "- Failed records: %d" % len(errors),
                "- Routes: `%s`" % json.dumps(dict(route_counts), ensure_ascii=False),
                "- Mean runtime: %.3f seconds" % mean_runtime,
                "- Total tokens: %d" % total_tokens,
                "- Anomaly flag: %s" % ("yes" if anomaly else "no"),
                "",
                "See `run_log.jsonl` for per-question logs and "
                "`run_console.log` for progress and retries.",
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
