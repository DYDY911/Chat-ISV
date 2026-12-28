# -*- coding: utf-8 -*-
"""Run two zero-training graph baselines on the frozen 100-question suite.

The first method is a G-Retriever-style zero-shot query-conditioned subgraph
retriever. It does not train the task-specific GNN used by the original
G-Retriever paper and must therefore be reported as a proxy, not an exact
reproduction.

The second method is a KG-prompting-style triple retriever. It retrieves
question-relevant entity neighbourhoods and serializes triples for the same
answer generator and answer prompt.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from openai import OpenAI
from sentence_transformers import SentenceTransformer


HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\VOCs钢铁\数据产出\kgdemoup")
CREDENTIAL_FILE = Path(
    r"D:\VOCs钢铁\数据产出\Neo4j-186a3125-Created-2026-10-07.txt"
)
QUESTIONS_CSV = ROOT / r"评价指标\evaluation_results.csv"
MODEL = "gpt-4o-mini"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this question for searching relevant passages: "
EXPECTED_GRAPH = (27180, 81779)
GRAPH_CACHE = (
    HERE / "_cache" / f"aura_graph_{EXPECTED_GRAPH[0]}_{EXPECTED_GRAPH[1]}.json.gz"
)

GRAPH_QA_TEMPLATE = """You are an authoritative environmental engineering and materials science expert.
Please synthesize a highly professional, fluent English answer strictly based on the provided [Context] retrieved from the domain knowledge graph.

[CRITICAL RULES - READ CAREFULLY]:
1. EXTREME GREEDY EXTRACTION: Extract everything relevant from the provided graph context. Preserve chemical names, emission factors and concentrations.
2. STRICT UNIT PRESERVATION: Preserve numerical values and units.
3. ADAPTIVE SCOPE FOCUS: Filter context according to the industry or process named in the question; for a general question, synthesize the relevant retrieved categories.
4. EXHAUSTIVE ENUMERATION: When asked for entities or components, list all valid retrieved entities and group them logically.
5. ENTITY TYPE ISOLATION: Match the requested entity type and do not substitute pollutants for technologies or vice versa.
6. ESCAPE HATCH: Output exactly "Not found" only when no relevant graph evidence is supplied.
7. IGNORE METADATA: Ignore source ids, confidence values and other technical properties in the answer.
8. PRESERVE PROCESS SEPARATION: Keep evidence for different industrial processes distinct.

Context:
{context}

Question: {question}

Professional Answer:"""

RELATION_BONUS = {
    "EMITS": 0.18,
    "CONTROLLED_BY": 0.17,
    "INFERRED_CONTROLLED_BY": 0.16,
    "PARTICIPATES_IN": 0.14,
    "CONTRIBUTES_TO": 0.14,
    "INFLUENCED_BY": 0.12,
    "MEASURED_BY": 0.12,
    "REGULATED_BY": 0.10,
    "OCCURS_UNDER": 0.10,
    "CORRELATES_WITH": 0.08,
    "BELONGS_TO": 0.06,
    "CO_OCCURS_IN_SENTENCE": 0.04,
    "CO_OCCURS_IN_PARAGRAPH": 0.03,
    "COMPARED_TO": 0.05,
}
_EMBEDDER = None


def now_text() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_config() -> dict[str, str]:
    config = {}
    for line in CREDENTIAL_FILE.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip()
    required = {"NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"}
    missing = required - set(config)
    if missing:
        raise RuntimeError(f"Missing Neo4j credentials: {sorted(missing)}")
    return config


def load_questions(limit: int | None) -> list[dict]:
    frame = pd.read_csv(QUESTIONS_CSV, encoding="utf-8-sig")
    frame = frame.rename(columns={frame.columns[0]: "qid"})
    questions = []
    for _, row in frame.iterrows():
        questions.append(
            {
                "qid": int(row["qid"]),
                "question": str(row["Test Question"]).strip(),
                "ground_truth": str(row["Ground Truth"]).strip(),
            }
        )
    questions.sort(key=lambda row: row["qid"])
    if [row["qid"] for row in questions] != list(range(1, 101)):
        raise RuntimeError("Question file does not contain exactly qid 1-100.")
    return questions[:limit] if limit else questions


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _EMBEDDER


def read_graph(session) -> tuple[list[dict], list[dict]]:
    signature = session.run(
        "MATCH (n) WITH count(n) AS nodes "
        "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships"
    ).single()
    actual = (int(signature["nodes"]), int(signature["relationships"]))
    if actual != EXPECTED_GRAPH:
        raise RuntimeError(
            f"Unexpected Aura graph: {actual}; expected {EXPECTED_GRAPH}"
        )

    node_rows = session.run(
        """
        MATCH (n)
        WHERE NOT n:Chunk AND coalesce(toString(n.name), '') <> ''
        RETURN elementId(n) AS id,
               labels(n) AS labels,
               toString(n.name) AS name,
               n.aliases AS aliases,
               coalesce(toString(n.evidence_span), '') AS evidence
        """
    )
    nodes = []
    for row in node_rows:
        aliases = row["aliases"] or []
        if isinstance(aliases, str):
            aliases = [aliases]
        label = row["labels"][0] if row["labels"] else "Entity"
        nodes.append(
            {
                "id": row["id"],
                "label": label,
                "name": row["name"].strip(),
                "aliases": [str(item).strip() for item in aliases if str(item).strip()],
                "evidence": row["evidence"].strip(),
            }
        )

    edge_rows = session.run(
        """
        MATCH (a)-[r]->(b)
        WHERE type(r) <> 'MENTIONS'
          AND NOT a:Chunk AND NOT b:Chunk
          AND coalesce(toString(a.name), '') <> ''
          AND coalesce(toString(b.name), '') <> ''
        RETURN elementId(a) AS source_id,
               elementId(b) AS target_id,
               type(r) AS relation,
               coalesce(toString(r.evidence_span), '') AS evidence
        """
    )
    edges = [
        {
            "source_id": row["source_id"],
            "target_id": row["target_id"],
            "relation": row["relation"],
            "evidence": row["evidence"],
        }
        for row in edge_rows
    ]
    return nodes, edges


def read_graph_cached(session) -> tuple[list[dict], list[dict]]:
    if GRAPH_CACHE.exists():
        with gzip.open(GRAPH_CACHE, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        nodes = payload["nodes"]
        edges = payload["edges"]
        if len(nodes) == 17686 and len(edges) == 27524:
            print(
                f"Loaded cached graph nodes={len(nodes)} semantic_edges={len(edges)}",
                flush=True,
            )
            return nodes, edges
        raise RuntimeError("Cached graph has an unexpected size.")
    nodes, edges = read_graph(session)
    GRAPH_CACHE.parent.mkdir(exist_ok=True)
    with gzip.open(GRAPH_CACHE, "wt", encoding="utf-8") as handle:
        json.dump(
            {"nodes": nodes, "edges": edges},
            handle,
            ensure_ascii=False,
        )
    return nodes, edges


def prepare_index(nodes: list[dict], force_rebuild: bool):
    cache_dir = HERE / "_cache"
    cache_dir.mkdir(exist_ok=True)
    signature = {
        "nodes": len(nodes),
        "model": EMBED_MODEL,
        "schema": "name-aliases-evidence-v1",
    }
    digest = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    vectors_path = cache_dir / f"node_embeddings_{digest}.npy"
    texts_path = cache_dir / f"node_texts_{digest}.json"
    texts = []
    for node in nodes:
        alias_text = " ; ".join(node["aliases"][:8])
        text = (
            f"{node['label']} | {node['name']} | aliases: {alias_text} | "
            f"evidence: {node['evidence'][:700]}"
        ).strip()
        texts.append(text)

    if (
        not force_rebuild
        and vectors_path.exists()
        and texts_path.exists()
    ):
        vectors = np.load(vectors_path)
        cached_texts = json.loads(texts_path.read_text(encoding="utf-8"))
        if vectors.shape[0] == len(nodes) and cached_texts == texts:
            print(f"Loaded cached node embeddings: {vectors.shape}", flush=True)
            return vectors

    print(f"Encoding {len(texts)} entity nodes with {EMBED_MODEL}", flush=True)
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    np.save(vectors_path, vectors)
    texts_path.write_text(
        json.dumps(texts, ensure_ascii=False),
        encoding="utf-8",
    )
    return vectors


def question_vector(question: str) -> np.ndarray:
    model = get_embedder()
    vector = model.encode(
        [QUERY_PREFIX + question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return np.asarray(vector, dtype="float32")


def make_adjacency(nodes: list[dict], edges: list[dict]):
    index_by_id = {node["id"]: index for index, node in enumerate(nodes)}
    adjacency = defaultdict(list)
    for edge_index, edge in enumerate(edges):
        source_index = index_by_id.get(edge["source_id"])
        target_index = index_by_id.get(edge["target_id"])
        if source_index is None or target_index is None:
            continue
        adjacency[source_index].append((target_index, edge_index))
        adjacency[target_index].append((source_index, edge_index))
    return index_by_id, adjacency


def edge_score(edge: dict, scores: np.ndarray, index_by_id: dict) -> float:
    source_index = index_by_id[edge["source_id"]]
    target_index = index_by_id[edge["target_id"]]
    return (
        0.50 * float(scores[source_index])
        + 0.50 * float(scores[target_index])
        + RELATION_BONUS.get(edge["relation"], 0.0)
    )


def retrieve_triples(
    method: str,
    query_embedding: np.ndarray,
    node_vectors: np.ndarray,
    nodes: list[dict],
    edges: list[dict],
    index_by_id: dict,
    adjacency: dict,
) -> tuple[list[dict], list[dict]]:
    scores = np.clip(node_vectors @ query_embedding, -1.0, 1.0)
    if method == "kg_prompting":
        seed_count = 28
        max_triples = 65
        max_nodes = 90
    else:
        seed_count = 14
        max_triples = 90
        max_nodes = 140

    ranked_indices = np.argsort(scores)[::-1][:seed_count]
    selected_nodes = {int(index) for index in ranked_indices}
    selected_edges: set[int] = set()

    if method == "kg_prompting":
        candidate_edges = set()
        for node_index in selected_nodes:
            for _, edge_index in adjacency.get(node_index, []):
                candidate_edges.add(edge_index)
    else:
        frontier = list(selected_nodes)
        visited = set(selected_nodes)
        for _ in range(2):
            next_frontier = []
            for node_index in frontier:
                neighbours = sorted(
                    adjacency.get(node_index, []),
                    key=lambda pair: float(scores[pair[0]]),
                    reverse=True,
                )[:18]
                for neighbour_index, edge_index in neighbours:
                    selected_edges.add(edge_index)
                    if (
                        neighbour_index not in visited
                        and len(selected_nodes) < max_nodes
                    ):
                        selected_nodes.add(neighbour_index)
                        visited.add(neighbour_index)
                        next_frontier.append(neighbour_index)
            frontier = next_frontier
            if not frontier:
                break
        candidate_edges = selected_edges

    ranked_edges = sorted(
        candidate_edges,
        key=lambda edge_index: edge_score(
            edges[edge_index], scores, index_by_id
        ),
        reverse=True,
    )[:max_triples]
    endpoint_indices = set()
    for edge_index in ranked_edges:
        edge = edges[edge_index]
        endpoint_indices.add(index_by_id[edge["source_id"]])
        endpoint_indices.add(index_by_id[edge["target_id"]])
    selected_nodes.update(endpoint_indices)
    ranked_nodes = sorted(
        selected_nodes,
        key=lambda index: float(scores[index]),
        reverse=True,
    )[:max_nodes]
    return (
        [nodes[index] for index in ranked_nodes],
        [edges[index] for index in ranked_edges],
    )


def build_context(
    nodes: list[dict],
    edges: list[dict],
    max_chars: int = 24000,
) -> str:
    node_by_id = {node["id"]: node for node in nodes}
    lines = []
    for node in nodes:
        evidence = node["evidence"][:600]
        lines.append(
            f"ENTITY [{node['label']}] {node['name']}: {evidence}"
        )
    for edge in edges:
        source = node_by_id.get(edge["source_id"])
        target = node_by_id.get(edge["target_id"])
        if source is None or target is None:
            continue
        evidence = edge["evidence"][:500]
        lines.append(
            f"TRIPLE ({source['label']}: {source['name']}) "
            f"-[{edge['relation']}]-> ({target['label']}: {target['name']})"
            + (f" | evidence: {evidence}" if evidence else "")
        )
    context = "\n".join(lines)
    return context[:max_chars]


def load_done(path: Path) -> dict[int, dict]:
    done = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record.get("answer") and not record.get("error"):
                    done[int(record["qid"])] = record
            except Exception:
                continue
    return done


def call_answer(
    client: OpenAI,
    question: str,
    context: str,
) -> tuple[str, int, int, int, str]:
    if not context.strip():
        return "Not found", 0, 0, 0, ""
    prompt = GRAPH_QA_TEMPLATE.replace("{context}", context).replace(
        "{question}", question
    )
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = (response.choices[0].message.content or "").strip()
    usage = response.usage
    return (
        answer,
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
        1,
        "",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=("g_retriever_style", "kg_prompting"),
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force-rebuild-embeddings", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    config = load_config()
    questions = load_questions(args.limit)
    method_basename = (
        "G_Retriever_style_zero_shot"
        if args.method == "g_retriever_style"
        else "KG_prompting_style"
    )
    output_path = (
        args.output
        or HERE / f"{method_basename}_100.jsonl"
    ).resolve()
    log_path = output_path.with_suffix(".log")
    summary_path = output_path.with_name(output_path.stem + "_summary.json")

    log_handle = log_path.open("w", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{now_text()}] {message}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    log(
        f"start method={args.method} limit={args.limit} "
        f"questions={QUESTIONS_CSV} sha256={sha256_file(QUESTIONS_CSV)}"
    )

    driver = GraphDatabase.driver(
        config["NEO4J_URI"],
        auth=(config["NEO4J_USERNAME"], config["NEO4J_PASSWORD"]),
        max_connection_lifetime=180,
        connection_timeout=20,
    )
    with driver.session(database=config["NEO4J_DATABASE"]) as session:
        log("loading Aura graph")
        nodes, edges = read_graph_cached(session)
    driver.close()
    log(f"graph loaded nodes={len(nodes)} semantic_edges={len(edges)}")

    node_vectors = prepare_index(nodes, args.force_rebuild_embeddings)
    index_by_id, adjacency = make_adjacency(nodes, edges)
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=180.0,
        max_retries=3,
    )

    done = load_done(output_path)
    if done:
        log(f"resume from {len(done)} completed questions")
    started_at = time.time()
    records = list(done.values())
    with output_path.open("a" if done else "w", encoding="utf-8") as output:
        for index, item in enumerate(questions, 1):
            qid = item["qid"]
            if qid in done:
                continue
            question = item["question"]
            question_started = time.time()
            retrieval_started = time.time()
            query_embedding = question_vector(question)
            selected_nodes, selected_edges = retrieve_triples(
                args.method,
                query_embedding,
                node_vectors,
                nodes,
                edges,
                index_by_id,
                adjacency,
            )
            context = build_context(selected_nodes, selected_edges)
            retrieval_seconds = time.time() - retrieval_started
            answer = "Not found"
            tokens_in = tokens_out = calls = 0
            error = ""
            llm_seconds = 0.0
            llm_started = time.time()
            try:
                answer, tokens_in, tokens_out, calls, error = call_answer(
                    client, question, context
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            llm_seconds = time.time() - llm_started
            route = (
                "not_found"
                if answer.strip().strip('"').strip("'").rstrip(".").lower()
                in {"not found", "sorry, no relevant information was found"}
                or not selected_nodes
                else "graph_prompt"
            )
            record = {
                "qid": qid,
                "timestamp": now_text(),
                "method": args.method,
                "configuration": method_basename,
                "question": question,
                "answer": answer,
                "route": route,
                "error": error,
                "latency_s": round(time.time() - question_started, 3),
                "retrieval_s": round(retrieval_seconds, 3),
                "llm_s": round(llm_seconds, 3),
                "n_llm_calls": calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "n_nodes": len(selected_nodes),
                "n_triples": len(selected_edges),
                "context_chars": len(context),
                "retrieved_node_ids": [node["id"] for node in selected_nodes],
                "retrieved_relations": [
                    {
                        "source_id": edge["source_id"],
                        "target_id": edge["target_id"],
                        "relation": edge["relation"],
                    }
                    for edge in selected_edges
                ],
                "graph_signature": {
                    "database": config["NEO4J_DATABASE"],
                    "nodes": EXPECTED_GRAPH[0],
                    "relationships": EXPECTED_GRAPH[1],
                },
                "model": MODEL,
                "temperature": 0,
                "answer_prompt_sha256": hashlib.sha256(
                    GRAPH_QA_TEMPLATE.encode("utf-8")
                ).hexdigest().upper(),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            log(
                f"[{index:3d}/{len(questions)}] qid={qid:3d} "
                f"route={route:12s} nodes={len(selected_nodes):3d} "
                f"triples={len(selected_edges):3d} "
                f"tokens={tokens_in}+{tokens_out} "
                f"latency={record['latency_s']:.1f}s error={bool(error)}"
            )

    records = sorted(records, key=lambda row: int(row["qid"]))
    successful = [record for record in records if not record.get("error")]
    latencies = [float(record["latency_s"]) for record in records]
    summary = {
        "method": args.method,
        "configuration": method_basename,
        "status": "completed" if len(records) == len(questions) else "partial",
        "n_requested": len(questions),
        "n_records": len(records),
        "n_answered": len(successful),
        "n_errors": sum(bool(record.get("error")) for record in records),
        "route_counts": dict(
            sorted(
                pd.Series([record["route"] for record in records])
                .value_counts()
                .to_dict()
                .items()
            )
        ),
        "total_calls": sum(int(record.get("n_llm_calls", 0)) for record in records),
        "total_tokens_in": sum(int(record.get("tokens_in", 0)) for record in records),
        "total_tokens_out": sum(int(record.get("tokens_out", 0)) for record in records),
        "mean_nodes": round(
            sum(int(record.get("n_nodes", 0)) for record in records)
            / max(len(records), 1),
            2,
        ),
        "mean_triples": round(
            sum(int(record.get("n_triples", 0)) for record in records)
            / max(len(records), 1),
            2,
        ),
        "mean_latency_s": round(sum(latencies) / max(len(latencies), 1), 3),
        "wall_clock_s": round(time.time() - started_at, 3),
        "started_at": records[0]["timestamp"] if records else now_text(),
        "finished_at": now_text(),
        "question_sha256": sha256_file(QUESTIONS_CSV),
        "graph_signature": {
            "nodes": EXPECTED_GRAPH[0],
            "relationships": EXPECTED_GRAPH[1],
        },
        "reproduction_status": (
            "zero-shot proxy; not the task-trained original G-Retriever"
            if args.method == "g_retriever_style"
            else "KG-prompting-style triple retrieval implementation"
        ),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log_handle.close()

    template_path = output_path.with_name(
        output_path.stem + "_expert_scores_blank.csv"
    )
    answer_by_qid = {int(record["qid"]): record for record in records}
    template_rows = []
    for item in questions:
        record = answer_by_qid.get(item["qid"], {})
        template_rows.append(
            {
                "编号": item["qid"],
                "Test Question": item["question"],
                "Answer": record.get("answer", ""),
                "Ground Truth": item["ground_truth"],
                "Expert A": "",
                "Expert B": "",
                "Expert C": "",
                "Expert D": "",
                "备注": "",
            }
        )
    pd.DataFrame(template_rows).to_csv(
        template_path,
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
