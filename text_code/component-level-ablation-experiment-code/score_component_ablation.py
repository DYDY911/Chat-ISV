# -*- coding: utf-8 -*-
"""Score one completed component ablation with the established metrics."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("COMPONENT_OUTPUT_ROOT", str(HERE / "outputs"))
).resolve()
BASELINE = Path(
    os.environ.get(
        "C1_BASELINE",
        str(
            REPO_ROOT
            / "test_data"
            / "comparison-experiment-data"
            / "C1_original_evaluation_results.csv"
        ),
    )
)
GT_V2 = Path(
    os.environ.get("GT_V2_DIR", str(REPO_ROOT / "test_data" / "GT_v2_keyword_groups"))
)
CONFIG_NAMES = {
    "G1": "G1_Explicit_only",
    "G2": "G2_No_Chunk_MENTIONS",
    "G3": "G3_Exact_name",
    "G4": "G4_No_provenance_context",
}
TARGET_COLUMNS = [
    "ID",
    "Test Question",
    "Answer",
    "Ground Truth",
    "Expert A",
    "Expert B",
    "Expert C",
    "Expert D",
    "BGE_Cosine",
    "BERTScore_F1",
    "ROUGE-L",
    "Keyword_Recall",
    "Matched_Concept_Groups",
    "Total_Concept_Groups",
    "Matched_Concepts",
    "Missing_Concepts",
    "Route_Layer",
    "Runtime_sec",
    "LLM_Calls",
    "Tokens_In",
    "Tokens_Out",
]


def match_normalize(text: object) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = value.replace("−", "-").replace("–", "-").replace("—", "-")
    value = re.sub(r"[^a-z0-9.%]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def alias_present(alias: str, normalized_answer: str) -> bool:
    normalized_alias = match_normalize(alias)
    if not normalized_alias:
        return False
    pattern = re.escape(normalized_alias).replace(r"\ ", r"\s+")
    return (
        re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", normalized_answer)
        is not None
    )


def load_groups() -> dict[int, list[dict]]:
    frame = pd.read_csv(GT_V2 / "03_GT_v2_keyword_groups.csv")
    frame = frame[frame["required"].astype(bool)]
    groups: dict[int, list[dict]] = {}
    for qid, part in frame.groupby("ID"):
        rows = []
        for _, row in part.iterrows():
            aliases = json.loads(row["aliases"])
            concept = str(row["concept"]).strip()
            if concept not in aliases:
                aliases.insert(0, concept)
            rows.append({"concept": concept, "aliases": aliases})
        groups[int(qid)] = rows
    return groups


def ci95(differences: np.ndarray) -> tuple[float, float]:
    count = len(differences)
    half = float(
        stats.t.ppf(0.975, count - 1)
        * differences.std(ddof=1)
        / math.sqrt(count)
    )
    mean = float(differences.mean())
    return mean - half, mean + half


def holm(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    order = np.argsort(values)
    running = 0.0
    for position, index in enumerate(order, 1):
        value = min(1.0, (len(order) - position + 1) * values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIG_NAMES), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_name = CONFIG_NAMES[args.config]
    config_dir = OUTPUT_ROOT / config_name
    run_path = config_dir / "run_log.jsonl"
    if not run_path.exists():
        raise FileNotFoundError(run_path)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    baseline = pd.read_csv(BASELINE).sort_values("ID").reset_index(drop=True)
    run_records = [
        json.loads(line)
        for line in run_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    run_frame = pd.DataFrame(run_records).sort_values("qid").reset_index(drop=True)
    if len(baseline) != 100 or len(run_frame) != 100:
        raise ValueError(
            f"Expected 100 baseline and run rows, got {len(baseline)} and {len(run_frame)}"
        )
    if baseline["ID"].astype(int).tolist() != run_frame["qid"].astype(int).tolist():
        raise ValueError("Baseline and component-ablation question IDs are not aligned.")

    groups = load_groups()
    answers = run_frame["answer"].astype(str).tolist()
    ground_truth = baseline["Ground Truth"].astype(str).tolist()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
    answer_vectors = embedder.encode(
        answers, batch_size=16, normalize_embeddings=True
    )
    gt_vectors = embedder.encode(
        ground_truth, batch_size=16, normalize_embeddings=True
    )
    bge_scores = (answer_vectors * gt_vectors).sum(axis=1)

    from bert_score import score as bert_score
    from rouge_score import rouge_scorer

    _, _, bert_f1 = bert_score(
        answers,
        ground_truth,
        lang="en",
        model_type="roberta-large",
        batch_size=8,
        verbose=False,
        device="cpu",
    )
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        rouge.score(gt, answer)["rougeL"].fmeasure
        for answer, gt in zip(answers, ground_truth)
    ]

    rows = []
    for index, record in run_frame.iterrows():
        qid = int(record["qid"])
        normalized = match_normalize(record["answer"])
        matched = []
        missing = []
        for group in groups[qid]:
            if any(alias_present(alias, normalized) for alias in group["aliases"]):
                matched.append(group["concept"])
            else:
                missing.append(group["concept"])
        rows.append(
            {
                "ID": qid,
                "Test Question": record["question"],
                "Answer": record["answer"],
                "Ground Truth": baseline.iloc[index]["Ground Truth"],
                "Expert A": "",
                "Expert B": "",
                "Expert C": "",
                "Expert D": "",
                "BGE_Cosine": round(float(bge_scores[index]), 4),
                "BERTScore_F1": round(float(bert_f1[index].item()), 4),
                "ROUGE-L": round(float(rouge_scores[index]), 4),
                "Keyword_Recall": round(len(matched) / len(groups[qid]), 4),
                "Matched_Concept_Groups": len(matched),
                "Total_Concept_Groups": len(groups[qid]),
                "Matched_Concepts": " | ".join(matched),
                "Missing_Concepts": " | ".join(missing),
                "Route_Layer": record["route"],
                "Runtime_sec": record["Runtime_sec"],
                "LLM_Calls": record["n_llm_calls"],
                "Tokens_In": record["tokens_in"],
                "Tokens_Out": record["tokens_out"],
            }
        )
    result = pd.DataFrame(rows, columns=TARGET_COLUMNS)
    result_path = config_dir / f"{config_name}_evaluation_results.csv"
    blank_path = config_dir / f"{config_name}_expert_scores_blank.csv"
    result.to_csv(result_path, index=False, encoding="utf-8-sig")
    result.to_csv(blank_path, index=False, encoding="utf-8-sig")

    metric_rows = []
    for metric in ["BGE_Cosine", "BERTScore_F1", "ROUGE-L", "Keyword_Recall"]:
        test_values = result[metric].astype(float)
        base_values = baseline[metric].astype(float)
        difference = test_values - base_values
        t_result = stats.ttest_rel(test_values, base_values)
        wilcoxon_result = stats.wilcoxon(
            test_values,
            base_values,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )
        low, high = ci95(difference.to_numpy())
        metric_rows.append(
            {
                "Comparison": f"{config_name} - C1",
                "Metric": metric,
                "N": len(difference),
                "C1_Mean": float(base_values.mean()),
                "Ablation_Mean": float(test_values.mean()),
                "Mean_Difference": float(difference.mean()),
                "Difference_CI95_Low": low,
                "Difference_CI95_High": high,
                "Paired_t": float(t_result.statistic),
                "Paired_t_p": float(t_result.pvalue),
                "Wilcoxon_W": float(wilcoxon_result.statistic),
                "Wilcoxon_p": float(wilcoxon_result.pvalue),
            }
        )
    significance = pd.DataFrame(metric_rows)
    significance["Paired_t_p_Holm"] = holm(significance["Paired_t_p"].tolist())
    significance["Wilcoxon_p_Holm"] = holm(significance["Wilcoxon_p"].tolist())
    significance_path = config_dir / f"{config_name}_vs_C1_significance.csv"
    significance.to_csv(significance_path, index=False, encoding="utf-8-sig")

    summary = {
        "experiment": config_name,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n": len(result),
        "bge_mean": round(float(result["BGE_Cosine"].mean()), 4),
        "bertscore_mean": round(float(result["BERTScore_F1"].mean()), 4),
        "rouge_l_mean": round(float(result["ROUGE-L"].mean()), 4),
        "keyword_recall": round(float(result["Keyword_Recall"].mean()), 4),
        "keyword_recall_concept_merged": round(
            float(result["Matched_Concept_Groups"].sum())
            / float(result["Total_Concept_Groups"].sum()),
            4,
        ),
        "route_counts": result["Route_Layer"].value_counts().to_dict(),
        "errors": int((result["Route_Layer"] == "Error").sum()),
        "mean_runtime_sec": round(float(result["Runtime_sec"].mean()), 3),
        "total_tokens": int(result["Tokens_In"].sum() + result["Tokens_Out"].sum()),
        "expert_scores": "blank",
    }
    summary_path = config_dir / f"{config_name}_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(significance.to_string(index=False))


if __name__ == "__main__":
    main()
