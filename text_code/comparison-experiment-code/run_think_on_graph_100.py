# -*- coding: utf-8 -*-
r"""Run a bounded Think-on-Graph baseline on the frozen VOCs graph.

The implementation follows the established Think-on-Graph pattern: seed entity
linking, bounded graph exploration, LLM-guided beam pruning, evidence assembly,
and answer generation. It uses no vector corpus, web search, or Chat-ISV routing.

Default budget:
  max depth: 2 hops
  beam width: 8 paths
  candidate retention: 12 per selected path
  answer evidence: 8 selected paths

Example:
  python run_think_on_graph_100.py --dry-run
  python run_think_on_graph_100.py --limit 100
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

try:
    from langchain_openai import ChatOpenAI
except ImportError as exc:
    raise SystemExit("Install langchain-openai before running Think-on-Graph.") from exc


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = Path(HERE).resolve().parents[1]
QUESTIONS_FILE = str(REPO_ROOT / "test_data" / "evaluation_results_LLM.csv")
DEFAULT_OUT = os.path.join(HERE, "think_on_graph_100.jsonl")
SUPPORTED_GRAPH_SIGNATURES = {
    "c1_aura_186a3125": (27180, 80112),
    "frozen_dump_optimized": (27180, 81779),
}
MODEL = "gpt-4o-mini"

DOMAIN_LABELS = [
    "Process", "EmissionSource", "VOCSpecies", "ControlTech", "Method",
    "Regulation", "Factor", "Mechanism", "Scenario", "Observation",
]
STOP_TERMS = {
    "what", "which", "where", "when", "why", "how", "does", "do", "did", "the",
    "and", "for", "with", "from", "into", "during", "process", "industry",
    "according", "context", "mention", "mentioned", "identify", "specific",
}


def timestamp():
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name="Sheet1")


def log_line(handle, message):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), message)
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


def is_error_record(record):
    return bool(str(record.get("error", "")).strip()) or record.get("route") == "error"


def compact_records(path):
    """Keep the latest attempt per question, preferring a successful attempt."""
    latest = {}
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                qid = int(record["qid"])
            except Exception:
                continue
            previous = latest.get(qid)
            if previous is None:
                latest[qid] = record
            elif is_error_record(previous) and not is_error_record(record):
                latest[qid] = record
            elif is_error_record(previous) == is_error_record(record):
                latest[qid] = record
    records = [latest[qid] for qid in sorted(latest)]
    temp_path = path + ".compact.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp_path, path)
    return records


def is_transient_error(error):
    message = str(error).lower()
    markers = (
        "connection",
        "defunct",
        "serviceunavailable",
        "sessionexpired",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "temporarily blocked",
        "rate limit",
        "too many requests",
        "internal server error",
    )
    return any(marker in message for marker in markers)


def create_driver(uri, username, password):
    return GraphDatabase.driver(
        uri,
        auth=(username, password),
        keep_alive=True,
        connection_timeout=20,
        connection_acquisition_timeout=60,
        max_connection_lifetime=300,
        max_transaction_retry_time=60,
    )


def invoke_text(llm, prompt):
    content = llm.invoke(prompt).content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in content).strip()
    return str(content).strip()


def parse_json_list(text):
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, list) else []
    except Exception:
        return []


def fallback_terms(question):
    words = re.findall(r"[A-Za-z][A-Za-z0-9+./-]{2,}", question)
    terms = []
    for word in words:
        if word.lower() not in STOP_TERMS and word not in terms:
            terms.append(word)
    return terms[:8]


def seed_entities(llm, driver, database, question, per_term_limit):
    prompt = """Extract one to eight specific entities from the question for linking to a VOC knowledge graph.
Prefer chemical species, processes, emission sources, control technologies, methods, standards, and measured factors.
Do not include generic words such as industry, process, emissions, VOC, or context.
Return only a JSON array of strings.

Question: %s""" % question
    terms = [str(item).strip() for item in parse_json_list(invoke_text(llm, prompt)) if str(item).strip()]
    if not terms:
        terms = fallback_terms(question)

    query = """
    MATCH (n)
    WHERE any(label IN labels(n) WHERE label IN $labels)
      AND (
        toLower(toString(coalesce(n.name, ''))) CONTAINS $term
        OR toLower(toString(coalesce(n.canonical_name, ''))) CONTAINS $term
      )
    RETURN elementId(n) AS id,
           labels(n) AS labels,
           coalesce(n.name, n.canonical_name, n.id, 'Unnamed') AS name,
           properties(n) AS properties
    LIMIT $limit
    """
    seeds = []
    seen = set()
    with driver.session(database=database) as session:
        for term in terms:
            normalized = term.lower().strip()
            if not normalized:
                continue
            records = session.run(query, labels=DOMAIN_LABELS, term=normalized, limit=per_term_limit)
            for record in records:
                node_id = str(record["id"])
                if node_id in seen:
                    continue
                seen.add(node_id)
                seeds.append({
                    "id": node_id,
                    "labels": list(record["labels"]),
                    "name": str(record["name"]),
                    "properties": dict(record["properties"] or {}),
                })
    return terms, seeds[:8]


def expand_frontier(driver, database, path, per_path_limit):
    current = path["nodes"][-1]
    visited = {node["id"] for node in path["nodes"]}
    query = """
    MATCH (a)-[r]-(b)
    WHERE elementId(a) = $node_id
      AND NOT b:Chunk
      AND elementId(b) <> $node_id
    RETURN elementId(b) AS id,
           labels(b) AS labels,
           coalesce(b.name, b.canonical_name, b.id, 'Unnamed') AS name,
           properties(b) AS properties,
           type(r) AS relation,
           properties(r) AS relation_properties,
           elementId(startNode(r)) AS start_id,
           elementId(endNode(r)) AS end_id,
           coalesce(startNode(r).name, startNode(r).canonical_name, startNode(r).id, 'Unnamed') AS start_name,
           coalesce(endNode(r).name, endNode(r).canonical_name, endNode(r).id, 'Unnamed') AS end_name
    ORDER BY coalesce(r.confidence, 0.0) DESC
    LIMIT $limit
    """
    candidates = []
    with driver.session(database=database) as session:
        for record in session.run(query, node_id=current["id"], limit=per_path_limit):
            neighbor_id = str(record["id"])
            if neighbor_id in visited:
                continue
            neighbor = {
                "id": neighbor_id,
                "labels": list(record["labels"]),
                "name": str(record["name"]),
                "properties": dict(record["properties"] or {}),
            }
            edge = {
                "type": str(record["relation"]),
                "properties": dict(record["relation_properties"] or {}),
                "start_id": str(record["start_id"]),
                "end_id": str(record["end_id"]),
                "start_name": str(record["start_name"]),
                "end_name": str(record["end_name"]),
            }
            candidates.append({"path": path, "neighbor": neighbor, "edge": edge})
    return candidates


def path_text(path):
    if not path["nodes"]:
        return ""
    value = path["nodes"][0]["name"]
    for index, (edge, node) in enumerate(zip(path["edges"], path["nodes"][1:])):
        previous = path["nodes"][index]
        if edge["start_id"] == previous["id"]:
            connector = " --%s--> " % edge["type"]
        elif edge["end_id"] == previous["id"]:
            connector = " <--%s-- " % edge["type"]
        else:
            connector = " --%s-- " % edge["type"]
        value += connector + node["name"]
    return value


def llm_prune(llm, question, candidates, keep):
    if len(candidates) <= keep:
        return list(range(len(candidates)))
    lines = []
    for index, candidate in enumerate(candidates):
        edge = candidate["edge"]
        lines.append("[%d] current=%s | relation=%s | neighbor=%s | direction=%s -> %s" % (
            index, path_text(candidate["path"]), edge["type"], candidate["neighbor"]["name"],
            edge["start_name"], edge["end_name"]))
    prompt = """You are ranking evidence extensions in an environmental knowledge graph.
Select the %d extensions most useful for answering the question.
Use relation semantics, entity type, and the existing path. Do not use outside knowledge.
Return only a JSON array of integer candidate identifiers.

Question: %s

Candidates:
%s""" % (keep, question, "\n".join(lines))
    ranked = []
    for value in parse_json_list(invoke_text(llm, prompt)):
        try:
            index = int(value)
        except Exception:
            continue
        if 0 <= index < len(candidates) and index not in ranked:
            ranked.append(index)
    if ranked:
        return ranked[:keep]
    return list(range(min(keep, len(candidates))))


def collect_chunks(driver, database, paths, chunk_limit):
    node_ids = []
    seen_nodes = set()
    for path in paths:
        for node in path["nodes"]:
            if node["id"] not in seen_nodes:
                seen_nodes.add(node["id"])
                node_ids.append(node["id"])
    query = """
    UNWIND $ids AS node_id
    MATCH (n)-[:MENTIONS]-(c:Chunk)
    WHERE elementId(n) = node_id
    RETURN DISTINCT elementId(c) AS id,
           coalesce(c.text, '') AS text,
           coalesce(n.name, n.canonical_name, n.id, 'Unnamed') AS entity_name
    LIMIT $limit
    """
    chunks = []
    with driver.session(database=database) as session:
        for record in session.run(query, ids=node_ids, limit=chunk_limit):
            text = re.sub(r"\s+", " ", str(record["text"] or "")).strip()
            if not text:
                continue
            chunks.append({
                "id": str(record["id"]),
                "entity": str(record["entity_name"]),
                "text": text[:1200],
            })
    return chunks


def assemble_context(paths, chunks):
    lines = ["Selected graph paths:"]
    for path in paths:
        lines.append("- " + path_text(path))
        for edge in path["edges"]:
            evidence = edge["properties"].get("evidence_text") or edge["properties"].get("evidence_span")
            confidence = edge["properties"].get("confidence")
            extras = []
            if evidence:
                extras.append("evidence=" + re.sub(r"\s+", " ", str(evidence))[:500])
            if confidence is not None:
                extras.append("confidence=" + str(confidence))
            if extras:
                lines.append("  relation_metadata: " + "; ".join(extras))
    if chunks:
        lines.append("Source passages:")
        for index, chunk in enumerate(chunks, 1):
            lines.append("[%d | %s] %s" % (index, chunk["entity"], chunk["text"]))
    return "\n".join(lines)


def answer_from_context(llm, question, context):
    prompt = """You are an environmental engineering expert.
Answer the question using only the supplied graph paths and source passages.
Separate explicit facts from inferred relations.
Preserve chemical names, units, concentrations, and process scope.
Do not add outside knowledge.
If the supplied evidence is empty, output exactly: Not found

Question: %s

Evidence:
%s

Answer:""" % (question, context)
    return invoke_text(llm, prompt)


def run_question(llm, driver, database, question, args):
    terms, seeds = seed_entities(llm, driver, database, question, args.seed_limit)
    trace = {
        "seed_terms": terms,
        "seed_nodes": [node["name"] for node in seeds],
        "hops": [],
    }
    if not seeds:
        return "Not found", trace, [], 0

    beam = [{"nodes": [seed], "edges": []} for seed in seeds]
    all_selected = list(beam)
    candidate_count = 0
    for depth in range(1, args.max_depth + 1):
        candidates = []
        for path in beam:
            candidates.extend(expand_frontier(driver, database, path, args.per_path_limit))
        # Keep the ranking prompt bounded even for highly connected graph nodes.
        candidates = candidates[:args.max_candidates]
        candidate_count += len(candidates)
        if not candidates:
            trace["hops"].append({"depth": depth, "candidates": 0, "selected": 0, "path_ids": []})
            break
        selected_indices = llm_prune(llm, question, candidates, args.beam_width)
        beam = []
        for index in selected_indices:
            candidate = candidates[index]
            path = {
                "nodes": candidate["path"]["nodes"] + [candidate["neighbor"]],
                "edges": candidate["path"]["edges"] + [candidate["edge"]],
            }
            if path_text(path) not in {path_text(item) for item in beam}:
                beam.append(path)
        all_selected.extend(beam)
        trace["hops"].append({
            "depth": depth,
            "candidates": len(candidates),
            "selected": len(beam),
            "paths": [path_text(path) for path in beam],
        })
        if not beam:
            break

    final_paths = sorted(all_selected, key=lambda item: len(item["edges"]), reverse=True)[:args.evidence_paths]
    chunks = collect_chunks(driver, database, final_paths, args.chunk_limit)
    context = assemble_context(final_paths, chunks)
    if not final_paths:
        answer = "Not found"
    else:
        answer = answer_from_context(llm, question, context)
    trace["evidence_paths"] = [path_text(path) for path in final_paths]
    trace["chunks"] = len(chunks)
    trace["candidate_count"] = candidate_count
    return answer, trace, final_paths, len(chunks)


def verify_graph(driver, database, allow_mismatch, log):
    query = "MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS relationships"
    with driver.session(database=database) as session:
        record = session.run(query).single()
    nodes = int(record["nodes"])
    relationships = int(record["relationships"])
    profile = "unknown"
    for name, expected in SUPPORTED_GRAPH_SIGNATURES.items():
        if (nodes, relationships) == expected:
            profile = name
            break
    signature = {"profile": profile, "nodes": nodes, "relationships": relationships, "database": database}
    log("graph signature: %s" % json.dumps(signature, ensure_ascii=False))
    if profile == "unknown":
        message = "Graph signature (%d nodes, %d relationships) matches neither supported C1 graph nor frozen dump." % (
            nodes, relationships)
        if not allow_mismatch:
            raise SystemExit(message + " Refusing to mix graph versions.")
        log("WARNING: " + message)
    return signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--per-path-limit", type=int, default=12)
    parser.add_argument("--max-candidates", type=int, default=64)
    parser.add_argument("--seed-limit", type=int, default=8)
    parser.add_argument("--evidence-paths", type=int, default=8)
    parser.add_argument("--chunk-limit", type=int, default=24)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--questions", default=QUESTIONS_FILE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-count-mismatch", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    if args.dry_run:
        args.limit = min(args.limit, 3)
        if args.out == DEFAULT_OUT:
            args.out = os.path.join(HERE, "_think_on_graph_dry_run.jsonl")
    if args.fresh and os.path.exists(args.out):
        with open(args.out, "w", encoding="utf-8"):
            pass

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running Think-on-Graph.")
    uri = os.environ.get("NEO4J_URI", "")
    username = os.environ.get("NEO4J_USERNAME", "")
    password = os.environ.get("NEO4J_PASSWORD", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    database = os.environ.get("NEO4J_DATABASE", "neo4j")
    if not uri or not username or not password:
        raise SystemExit("Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD.")

    stem = os.path.splitext(args.out)[0]
    log_path = stem + ".log"
    summary_path = stem + "_summary.json"
    log_handle = open(log_path, "a", encoding="utf-8")

    driver = create_driver(uri, username, password)
    signature = verify_graph(driver, database, args.allow_count_mismatch, lambda msg: log_line(log_handle, msg))

    llm_kwargs = {"model": MODEL, "temperature": 0, "openai_api_key": api_key}
    if base_url.strip():
        llm_kwargs["base_url"] = base_url.strip()
    llm = ChatOpenAI(**llm_kwargs)

    frame = read_questions(args.questions)
    questions = [str(value).strip() for value in frame["Test Question"].tolist() if str(value).strip()]
    selected = questions[args.offset: args.offset + args.limit]
    if not os.path.exists(args.out):
        with open(args.out, "w", encoding="utf-8"):
            pass
    compact_records(args.out)
    with open(args.out, encoding="utf-8") as handle:
        done = {
            int(record["qid"])
            for record in (json.loads(line) for line in handle if line.strip())
            if not is_error_record(record)
        }

    log_line(log_handle, "=" * 64)
    log_line(log_handle, "Think-on-Graph baseline start")
    log_line(log_handle, "model=%s temperature=0 questions=%d offset=%d" % (MODEL, len(selected), args.offset))
    log_line(log_handle, "max_depth=%d beam_width=%d per_path_limit=%d max_candidates=%d" % (
        args.max_depth, args.beam_width, args.per_path_limit, args.max_candidates))
    log_line(log_handle, "retrieval=neo4j only vector=disabled web=disabled")

    from langchain_community.callbacks import get_openai_callback

    out_handle = open(args.out, "a", encoding="utf-8")
    wall_start = time.time()
    for qid, question in enumerate(selected, args.offset + 1):
        if qid in done:
            continue
        started = time.time()
        answer = ""
        error = ""
        trace = {}
        calls = 0
        tokens_in = 0
        tokens_out = 0
        attempt_errors = []
        attempts = 0
        for attempt in range(1, args.retries + 1):
            attempts = attempt
            try:
                with get_openai_callback() as callback:
                    answer, trace, _, _ = run_question(llm, driver, database, question, args)
                calls += callback.successful_requests
                tokens_in += callback.prompt_tokens
                tokens_out += callback.completion_tokens
                if not answer.strip():
                    raise RuntimeError("model returned an empty answer")
                error = ""
                break
            except Exception as exc:
                error = str(exc)
                attempt_errors.append(error)
                if attempt >= args.retries or not is_transient_error(error):
                    break
                log_line(
                    log_handle,
                    "retry qid=%d attempt=%d/%d after error: %s" % (
                        qid, attempt, args.retries, error[:240].replace("\n", " ")),
                )
                if any(token in error.lower() for token in (
                    "connection", "defunct", "serviceunavailable", "sessionexpired"
                )):
                    try:
                        driver.close()
                    except Exception:
                        pass
                    driver = create_driver(uri, username, password)
                time.sleep(min(2 ** attempt, 10))
        if error:
            answer = ""
        latency = time.time() - started
        if error:
            route = "error"
        else:
            route = "not_found" if answer.strip().rstrip(".").lower() == "not found" else "graph"
        record = {
            "qid": qid,
            "ts": timestamp(),
            "question": question,
            "answer": answer,
            "error": error,
            "attempt_errors": attempt_errors,
            "attempts": attempts,
            "route": route,
            "n_llm_calls": calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_s": round(latency, 2),
            "graph_signature": signature,
            "tog_trace": trace,
        }
        out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_handle.flush()
        log_line(log_handle, "[%3d/%3d] route=%-9s %5.1fs attempts=%d calls=%d in=%5d out=%4d %s" % (
            qid, args.offset + len(selected), record["route"], latency, attempts,
            calls, tokens_in, tokens_out, (answer if answer else error)[:55].replace("\n", " ")))
    out_handle.close()
    driver.close()

    records = compact_records(args.out)
    successful = [record for record in records if not is_error_record(record)]
    route_counts = Counter(record["route"] for record in successful)
    summary = {
        "experiment": "Think-on-Graph bounded beam search",
        "n": len(successful),
        "attempted_records": len(records),
        "errors": len(records) - len(successful),
        "complete": len(successful) == len(selected),
        "route_counts": dict(sorted(route_counts.items())),
        "graph_signature": signature,
        "model": MODEL,
        "temperature": 0,
        "budget": {
            "max_depth": args.max_depth,
            "beam_width": args.beam_width,
            "per_path_limit": args.per_path_limit,
            "max_candidates": args.max_candidates,
            "seed_limit": args.seed_limit,
            "evidence_paths": args.evidence_paths,
            "chunk_limit": args.chunk_limit,
        },
        "total_calls": sum(record["n_llm_calls"] for record in successful),
        "tokens_in": sum(record["tokens_in"] for record in successful),
        "tokens_out": sum(record["tokens_out"] for record in successful),
        "total_tokens": sum(record["tokens_in"] + record["tokens_out"] for record in successful),
        "mean_latency_s": round(sum(record["latency_s"] for record in successful) / len(successful), 2) if successful else 0,
        "p90_latency_s": sorted(record["latency_s"] for record in successful)[max(int(0.9 * len(successful)) - 1, 0)] if successful else 0,
        "sum_request_latency_s": round(sum(record["latency_s"] for record in successful), 2),
        "session_wall_clock_s": round(time.time() - wall_start, 1),
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    log_line(log_handle, "SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log_handle.close()

    score_path = os.path.join(HERE, "ThinkOnGraph_expert_scoring_template.csv")
    score_frame = pd.DataFrame({
        "ID": [record["qid"] for record in successful],
        "Test Question": [record["question"] for record in successful],
        "ThinkOnGraph Answer": [record["answer"] for record in successful],
        "ExpertA": "",
        "ExpertB": "",
        "ExpertC": "",
        "ExpertD": "",
        "Notes": "",
    })
    score_frame.to_csv(score_path, index=False, encoding="utf-8-sig")
    print("Scoring template: %s" % score_path)


if __name__ == "__main__":
    main()
