# -*- coding: utf-8 -*-
"""Run one controlled C1-C4 hierarchy configuration on the S1 questions."""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

import pandas as pd


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
QA_DIR = HERE.parent / "qa_benchmark"
sys.path.insert(0, str(QA_DIR))
sys.path.insert(0, str(HERE))

QUESTIONS_FILE = REPO_ROOT / "test_data" / "evaluation_results_LLM.csv"
DEFAULT_FAISS = Path(
    os.environ.get("FAISS_DIR", str(REPO_ROOT / "test_data" / "env_faiss_index"))
)
SUPPORTED_GRAPH_SIGNATURES = {
    "c1_aura_186a3125": (27180, 80112),
    "frozen_dump_optimized": (27180, 81779),
}

VECTOR_PREFIX = (
    "**📚 [Local DB] Answer formulated based on domain-specific literature:**"
)
WIKI_PREFIX = "**🌐 [Web API] Global knowledge fallback:**"


def read_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name="Sheet1")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def prompt_metadata(path: Path) -> dict[str, str]:
    """Read the graph prompts without importing the UI application."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id not in {"cypher_template", "qa_template"}:
            continue
        try:
            found[target.id] = ast.literal_eval(node.value)
        except Exception:
            continue

    result: dict[str, str] = {}
    for name in ("cypher_template", "qa_template"):
        text = found.get(name, "")
        result[f"{name}_sha256"] = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest().upper()
    return result


def now_text() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def load_done(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if not str(record.get("error", "")).strip():
                    done.add(int(record["qid"]))
            except Exception:
                continue
    return done


def classify_answer(answer: str) -> str:
    text = (answer or "").strip()
    if WIKI_PREFIX in text[:160]:
        return "wikipedia"
    if VECTOR_PREFIX in text[:160]:
        return "vector"
    if text.startswith("System Error") or text.startswith("ERROR"):
        return "error"
    if "Sorry, no relevant information" in text:
        return "not_found"
    normalized = text.strip('"').strip("'").rstrip(".").strip().lower()
    if normalized == "not found":
        return "not_found"
    return "graph"


def strip_display_prefix(answer: str) -> str:
    text = (answer or "").strip()
    for prefix in (VECTOR_PREFIX, WIKI_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def verify_graph(app, allow_mismatch: bool, log) -> dict:
    if app.graph is None or app.neo4j_driver is None:
        raise SystemExit(
            "Neo4j is not connected. Set NEO4J_URI, NEO4J_USERNAME, and "
            "NEO4J_PASSWORD."
        )
    database = os.environ.get("NEO4J_DATABASE", "neo4j")
    query = (
        "MATCH (n) WITH count(n) AS nodes "
        "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships"
    )
    with app.neo4j_driver.session(database=database) as session:
        record = session.run(query).single()
    nodes = int(record["nodes"])
    relationships = int(record["relationships"])
    profile = next(
        (
            name
            for name, expected in SUPPORTED_GRAPH_SIGNATURES.items()
            if (nodes, relationships) == expected
        ),
        "unknown",
    )
    signature = {
        "profile": profile,
        "nodes": nodes,
        "relationships": relationships,
        "database": database,
    }
    log("graph signature: " + json.dumps(signature, ensure_ascii=False))
    if profile == "unknown":
        message = (
            "Graph signature (%d nodes, %d relationships) matches neither "
            "supported C1 graph nor frozen dump."
            % (nodes, relationships)
        )
        if not allow_mismatch:
            raise SystemExit(message + " Refusing to mix graph versions.")
        log("WARNING: " + message)
    return signature


def default_output(mode: str) -> Path:
    names = {
        "full": "c1_full_hierarchy_v1_100.jsonl",
        "graph_only": "c2_graph_only_hierarchy_v1_100.jsonl",
        "graph_vector": "c3_graph_vector_hierarchy_v1_100.jsonl",
        "vector_only": "c4_vector_only_hierarchy_v1_100.jsonl",
    }
    return HERE / names[mode]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=("full", "graph_only", "graph_vector", "vector_only"),
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-count-mismatch", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-score-template", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        args.limit = min(args.limit, 3)
        args.out = args.out or (HERE / ("_dry_run_%s.jsonl" % args.mode))
    else:
        args.out = (args.out or default_output(args.mode)).resolve()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running.")
    if args.mode != "vector_only" and not os.environ.get("NEO4J_URI"):
        raise SystemExit("Set NEO4J_URI before running a graph-enabled mode.")

    os.environ["TIER_MODE"] = args.mode
    os.environ.setdefault("FAISS_DIR", str(DEFAULT_FAISS))
    os.environ.setdefault("LLM_TEMPERATURE", "0")
    os.environ.setdefault("DEMO_DELAY", "0")
    os.environ.setdefault("NEO4J_DATABASE", "neo4j")

    import app_bench
    import app_hierarchy_v1 as hierarchy
    from langchain_community.callbacks import get_openai_callback

    if os.environ["LLM_TEMPERATURE"] != "0":
        raise SystemExit("Controlled hierarchy requires LLM_TEMPERATURE=0.")
    if args.mode != "vector_only" and app_bench.vectorstore is None:
        raise SystemExit("This mode requires the fixed wiki_faiss vector store.")

    stem = args.out.with_suffix("")
    log_path = Path(str(stem) + ".log")
    summary_path = Path(str(stem) + "_summary.json")
    log_handle = log_path.open("a" if args.out.exists() else "w", encoding="utf-8")

    def log(message: str) -> None:
        line = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), message)
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    signature = None
    if args.mode != "vector_only":
        signature = verify_graph(app_bench, args.allow_count_mismatch, log)

    frame = read_questions(args.questions)
    questions = [
        str(value).strip()
        for value in frame["Test Question"].tolist()
        if str(value).strip()
    ]
    selected = questions[args.offset:args.offset + args.limit]
    done = load_done(args.out)
    core_path = Path(app_bench.__file__).resolve()
    runner_path = Path(__file__).resolve()
    router_path = Path(hierarchy.__file__).resolve()
    metadata = {
        "router": hierarchy.source_metadata(),
        "core_sha256": file_sha256(core_path),
        "runner_sha256": file_sha256(runner_path),
        "router_sha256": file_sha256(router_path),
        "prompts": prompt_metadata(core_path),
    }

    log("=" * 72)
    log("controlled hierarchy start mode=%s" % args.mode)
    log(
        "model=gpt-4o-mini temperature=%s questions=%d offset=%d retries=%d"
        % (os.environ["LLM_TEMPERATURE"], len(selected), args.offset, args.retries)
    )
    log("vector_store=%s retrieval_k=8" % os.environ["FAISS_DIR"])
    log("metadata=" + json.dumps(metadata, ensure_ascii=False))
    log("resume_done=%d output=%s" % (len(done), args.out))

    out_handle = args.out.open("a" if done else "w", encoding="utf-8")
    wall_start = time.time()

    for qid, question in enumerate(selected, args.offset + 1):
        if qid in done:
            continue
        started = time.time()
        final_answer = ""
        error = ""
        attempt_errors: list[str] = []
        attempts = 0
        calls = 0
        tokens_in = 0
        tokens_out = 0

        for attempt in range(1, args.retries + 1):
            attempts = attempt
            history: list[dict] = []
            final = ""
            try:
                with get_openai_callback() as callback:
                    for _ in hierarchy.answer_question(
                        question,
                        history,
                        api_key,
                        base_url,
                        mode=args.mode,
                    ):
                        if history:
                            final = history[-1].get("content", "")
                calls += callback.successful_requests
                tokens_in += callback.prompt_tokens
                tokens_out += callback.completion_tokens
                final_answer = strip_display_prefix(final)
                if not final_answer:
                    raise RuntimeError("empty final answer")
                error = ""
                break
            except Exception as exc:
                error = str(exc)
                attempt_errors.append(error)
                if attempt < args.retries:
                    log(
                        "retry qid=%d attempt=%d/%d: %s"
                        % (qid, attempt, args.retries, error[:240].replace("\n", " "))
                    )
                    time.sleep(min(2 ** attempt, 10))

        if error:
            route = "error"
        else:
            route = classify_answer(final_answer)
            if route == "wikipedia" and args.mode != "full":
                raise SystemExit(
                    "Wikipedia fallback was reached in %s; inspect routing."
                    % args.mode
                )
            if route == "vector" and args.mode == "graph_only":
                raise SystemExit("Vector tier was reached in graph_only mode.")

        latency = round(time.time() - started, 2)
        record = {
            "qid": qid,
            "ts": now_text(),
            "question": question,
            "answer": final_answer,
            "error": error,
            "attempt_errors": attempt_errors,
            "attempts": attempts,
            "route": route,
            "tier": {
                "graph": 1,
                "vector": 2,
                "wikipedia": 3,
                "not_found": 0,
                "error": -1,
            }[route],
            "hierarchy_mode": args.mode,
            "n_llm_calls": calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_s": latency,
            "graph_signature": signature,
            "vector_store": (
                os.environ["FAISS_DIR"]
                if args.mode in {"full", "graph_vector", "vector_only"}
                else None
            ),
            "retrieval_k": (
                8 if args.mode in {"full", "graph_vector", "vector_only"} else None
            ),
            "model": "gpt-4o-mini",
            "temperature": 0,
            "run_metadata": metadata,
        }
        out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_handle.flush()
        log(
            "[%3d/%3d] route=%-9s %6.1fs attempts=%d calls=%d in=%5d out=%4d %s"
            % (
                qid,
                args.offset + len(selected),
                route,
                latency,
                attempts,
                calls,
                tokens_in,
                tokens_out,
                (final_answer if final_answer else error)[:65].replace("\n", " "),
            )
        )

    out_handle.close()
    records_by_id: dict[int, dict] = {}
    with args.out.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            qid = int(record["qid"])
            previous = records_by_id.get(qid)
            if previous is None or (
                str(previous.get("error", "")).strip()
                and not str(record.get("error", "")).strip()
            ):
                records_by_id[qid] = record
    records = [records_by_id[qid] for qid in sorted(records_by_id)]
    with args.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    successful = [record for record in records if record["route"] != "error"]
    counts = Counter(record["route"] for record in successful)
    latencies = sorted(record["latency_s"] for record in successful)
    summary = {
        "experiment": "controlled_hierarchy_v1_%s" % args.mode,
        "mode": args.mode,
        "n": len(successful),
        "attempted_records": len(records),
        "errors": len(records) - len(successful),
        "complete": len(successful) == len(selected),
        "route_counts": dict(sorted(counts.items())),
        "graph_signature": signature,
        "vector_store": (
            os.environ["FAISS_DIR"]
            if args.mode in {"full", "graph_vector", "vector_only"}
            else None
        ),
        "retrieval_k": (
            8 if args.mode in {"full", "graph_vector", "vector_only"} else None
        ),
        "model": "gpt-4o-mini",
        "temperature": 0,
        "metadata": metadata,
        "total_calls": sum(record["n_llm_calls"] for record in successful),
        "tokens_in": sum(record["tokens_in"] for record in successful),
        "tokens_out": sum(record["tokens_out"] for record in successful),
        "total_tokens": sum(
            record["tokens_in"] + record["tokens_out"] for record in successful
        ),
        "mean_latency_s": (
            round(sum(record["latency_s"] for record in successful) / len(successful), 2)
            if successful
            else 0
        ),
        "p90_latency_s": (
            latencies[max(int(0.9 * len(latencies)) - 1, 0)]
            if latencies
            else 0
        ),
        "wall_clock_s": round(time.time() - wall_start, 1),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log_handle.close()

    if not args.skip_score_template:
        labels = {
            "full": "C1_full_cascade",
            "graph_only": "C2_graph_only",
            "graph_vector": "C3_graph_plus_vector",
            "vector_only": "C4_vector_only",
        }
        score_path = HERE / ("%s_expert_scoring_template.csv" % labels[args.mode])
        score = pd.DataFrame(
            {
                "ID": [record["qid"] for record in records],
                "Test Question": [record["question"] for record in records],
                "%s Answer" % labels[args.mode]: [record["answer"] for record in records],
                "Expert A": "",
                "Expert B": "",
                "Expert C": "",
                "Expert D": "",
                "Notes": "",
            }
        )
        score.to_csv(score_path, index=False, encoding="utf-8-sig")
        print("Scoring template: %s" % score_path)


if __name__ == "__main__":
    main()
