# -*- coding: utf-8 -*-
# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
"""
Knowledge-graph construction and disease matching (manuscript Algorithms 3 and 4).

Two functions are provided:

1. `build_hpo_tables` derives the four retrieval tables used by the diagnosis agents
   from a property graph exported as `nodes.csv` + `relations.csv`:

   - `disease_to_symptom`  : disease id -> {symptom id: medical weight}
   - `symptom_to_disease`  : symptom id -> {disease id: medical weight}
   - `disease_hpo_name`    : disease id -> standardised disease name (and HPO code)
   - `symptom_idf`         : symptom id -> IDF weight, ln(N / (df + epsilon)), floor 0.1

   N is the number of diseases that carry at least one symptom relation, df is the
   number of diseases linked to that symptom and epsilon = 1, exactly as reported in
   the manuscript (N = 3,425; IDF floor 0.1).

2. `match_diseases` scores candidate diseases against a patient HPO set by accumulating
   IDF weight times the disease-symptom medical weight over matched symptoms, then
   ordering first by matched-symptom count and then by score (Algorithm 4).

Input schema (see `data/examples/`):

    nodes.csv      : id:ID, name, :LABEL, description, hpo_id
    relations.csv  : :TYPE, :START_ID, :END_ID, weight

Only relations of type `SYMPTOM` (disease -> symptom) and `CAUSE` (cause -> disease)
are used; symptom relations drive both the IDF table and disease matching.
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

DEFAULT_MEDICAL_WEIGHT = 1.0
DEFAULT_IDF_FLOOR = 0.1
DEFAULT_SMOOTHING = 1.0
DB_PATH_SEPARATOR = ","

# 关系类型集合同时收中英文：真实图谱导出使用中文 :TYPE（数据契约，保持中文值）
# Relation-type sets accept both Chinese and English; real exports use Chinese :TYPE values,
# which are part of the data contract and must not be translated.
SYMPTOM_RELATION_TYPES = {"症状", "SYMPTOM", "HAS_SYMPTOM", "symptom"}
CAUSE_RELATION_TYPES = {"病因", "CAUSE", "CAUSED_BY", "cause"}


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise SystemExit(f"file not found: {path}")
    return pd.read_csv(path)


def build_hpo_tables(
    nodes_path: str,
    relations_path: str,
) -> Dict[str, pd.DataFrame]:
    """Build the four retrieval tables from a graph export."""
    nodes = _read_csv(nodes_path)
    relations = _read_csv(relations_path)

    required_nodes = {"id:ID", "name", ":LABEL"}
    missing = required_nodes - set(nodes.columns)
    if missing:
        raise SystemExit(f"nodes.csv is missing columns: {sorted(missing)}")
    required_relations = {":TYPE", ":START_ID", ":END_ID", "weight"}
    missing = required_relations - set(relations.columns)
    if missing:
        raise SystemExit(f"relations.csv is missing columns: {sorted(missing)}")

    labels = nodes[":LABEL"].astype(str).str.upper()
    # 真实导出的 :LABEL 为中文（疾病/症状），中英文同时匹配；中文标签属数据契约
    # Real exports carry Chinese :LABEL values (疾病 / 症状), so both spellings are matched.
    node_disease_mask = labels.str.contains("DISEASE") | labels.str.contains("疾病")
    node_symptom_mask = labels.str.contains("SYMPTOM") | labels.str.contains("症状")
    disease_nodes = nodes[node_disease_mask]
    symptom_nodes = nodes[node_symptom_mask]

    disease_ids = set(disease_nodes["id:ID"].astype(str))
    symptom_ids = set(symptom_nodes["id:ID"].astype(str))

    disease_hpo_name = pd.DataFrame({
        "disease_id": disease_nodes["id:ID"].astype(str),
        "disease_name": disease_nodes["name"].astype(str),
        "hpo_id": disease_nodes.get("hpo_id", pd.Series([""] * len(disease_nodes))).astype(str),
    })

    symptom_hpo_name = pd.DataFrame({
        "symptom_id": symptom_nodes["id:ID"].astype(str),
        "symptom_name": symptom_nodes["name"].astype(str),
        "hpo_id": symptom_nodes.get("hpo_id", pd.Series([""] * len(symptom_nodes))).astype(str),
    })

    relation_type = relations[":TYPE"].astype(str)
    symptom_rel = relations[relation_type.isin(SYMPTOM_RELATION_TYPES)].copy()
    symptom_rel[":START_ID"] = symptom_rel[":START_ID"].astype(str)
    symptom_rel[":END_ID"] = symptom_rel[":END_ID"].astype(str)

    # Edges may be exported as disease -> symptom or symptom -> disease; normalise to the former.
    forward = symptom_rel[
        symptom_rel[":START_ID"].isin(disease_ids) & symptom_rel[":END_ID"].isin(symptom_ids)
    ].copy()
    backward = symptom_rel[
        symptom_rel[":START_ID"].isin(symptom_ids) & symptom_rel[":END_ID"].isin(disease_ids)
    ].copy()
    if not backward.empty:
        swapped = backward.copy()
        swapped[":START_ID"] = backward[":END_ID"].to_numpy()
        swapped[":END_ID"] = backward[":START_ID"].to_numpy()
        backward = swapped
    symptom_rel = pd.concat([forward, backward], ignore_index=True)
    if symptom_rel.empty:
        raise SystemExit("no disease-symptom relations were found; check :LABEL and :TYPE values")

    symptom_rel["weight"] = pd.to_numeric(
        symptom_rel["weight"].replace("", DEFAULT_MEDICAL_WEIGHT), errors="coerce"
    ).fillna(DEFAULT_MEDICAL_WEIGHT)

    disease_to_symptom: Dict[str, Dict[str, float]] = {}
    symptom_to_disease: Dict[str, Dict[str, float]] = {}
    for row in symptom_rel.itertuples(index=False):
        # Positional access: row[0] = :TYPE, row[1] = :START_ID, row[2] = :END_ID, row[3] = weight.
        disease_id = row[1]
        symptom_id = row[2]
        weight = float(row[3])
        disease_to_symptom.setdefault(disease_id, {})[symptom_id] = weight
        symptom_to_disease.setdefault(symptom_id, {})[disease_id] = weight

    # N = number of diseases that carry at least one symptom link.
    n_diseases_with_symptoms = len(disease_to_symptom)

    symptom_idf: Dict[str, float] = {}
    for symptom_id, linked in symptom_to_disease.items():
        df = len(linked)
        idf = math.log(n_diseases_with_symptoms / (df + DEFAULT_SMOOTHING)) if df > 0 else 0.0
        symptom_idf[symptom_id] = max(idf, DEFAULT_IDF_FLOOR)

    disease_to_symptom_df = pd.DataFrame([
        {"disease_id": disease_id, "symptom_id": symptom_id, "medical_weight": weight}
        for disease_id, symptoms in disease_to_symptom.items()
        for symptom_id, weight in symptoms.items()
    ])
    symptom_to_disease_df = pd.DataFrame([
        {"symptom_id": symptom_id, "disease_id": disease_id, "medical_weight": weight}
        for symptom_id, diseases in symptom_to_disease.items()
        for disease_id, weight in diseases.items()
    ])
    symptom_idf_df = pd.DataFrame([
        {"symptom_id": symptom_id, "idf": idf} for symptom_id, idf in symptom_idf.items()
    ])

    # Cause relations are exported for completeness; they are not used by the scorer.
    cause_rel = relations[relation_type.isin(CAUSE_RELATION_TYPES)][[":TYPE", ":START_ID", ":END_ID", "weight"]]

    return {
        "disease_to_symptom": disease_to_symptom_df,
        "symptom_to_disease": symptom_to_disease_df,
        "disease_hpo_name": disease_hpo_name,
        "symptom_hpo_name": symptom_hpo_name,
        "symptom_idf": symptom_idf_df,
        "cause_relations": cause_rel,
        "n_diseases_with_symptoms": pd.DataFrame([{"n": n_diseases_with_symptoms}]),
    }


def match_diseases(
    candidate_disease_ids: Sequence[str],
    patient_hpo_ids: Iterable[str],
    disease_to_symptom: Dict[str, Dict[str, float]],
    symptom_idf: Dict[str, float],
    disease_names: Optional[Dict[str, str]] = None,
    hpo_to_symptom: Optional[Dict[str, Sequence[str]]] = None,
    min_score: float = 0.05,
) -> List[Dict[str, object]]:
    """Score candidates against a patient HPO set (Algorithm 4).

    Score = sum over matched symptoms of IDF(symptom) * medical weight(disease, symptom).
    `patient_hpo_ids` may be HPO codes; when `hpo_to_symptom` is supplied they are first
    translated into symptom node ids (symptom nodes carry HPO codes in the graph).
    Candidates below `min_score` are still returned but flagged `available=False`,
    matching the rule that unlocatable candidates do not block adjudication.
    """
    patient: set = set()
    for item in patient_hpo_ids:
        item = str(item)
        patient.add(item)
        if hpo_to_symptom and item in hpo_to_symptom:
            patient.update(str(x) for x in hpo_to_symptom[item])
    results: List[Dict[str, object]] = []
    for disease_id in candidate_disease_ids:
        symptoms = disease_to_symptom.get(str(disease_id))
        if not symptoms:
            results.append({
                "disease_id": disease_id,
                "disease_name": (disease_names or {}).get(str(disease_id), ""),
                "match_count": 0,
                "score": 0.0,
                "available": False,
            })
            continue
        score = 0.0
        matched = 0
        for symptom_id, weight in symptoms.items():
            if symptom_id in patient:
                score += symptom_idf.get(symptom_id, DEFAULT_IDF_FLOOR) * weight
                matched += 1
        results.append({
            "disease_id": disease_id,
            "disease_name": (disease_names or {}).get(str(disease_id), ""),
            "match_count": matched,
            "score": round(score, 4),
            "available": score >= min_score,
        })

    results.sort(key=lambda row: (row["match_count"], row["score"]), reverse=True)
    return results


def _load_tables(out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    disease_to_symptom = pd.read_csv(os.path.join(out_dir, "disease_to_symptom.csv"))
    symptom_idf = pd.read_csv(os.path.join(out_dir, "symptom_idf.csv"))
    disease_hpo_name = pd.read_csv(os.path.join(out_dir, "disease_hpo_name.csv"))
    symptom_to_disease = pd.read_csv(os.path.join(out_dir, "symptom_to_disease.csv"))
    symptom_hpo_name = pd.read_csv(os.path.join(out_dir, "symptom_hpo_name.csv"), dtype=str)
    return disease_to_symptom, symptom_idf, disease_hpo_name, symptom_to_disease, symptom_hpo_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KG retrieval tables or score candidate diseases")
    parser.add_argument("--nodes", required=True, help="nodes.csv export of the property graph")
    parser.add_argument("--relations", required=True, help="relations.csv export of the property graph")
    parser.add_argument("--out", default="kg_tables", help="output directory for the retrieval tables")
    parser.add_argument("--match", action="store_true", help="run disease matching instead of table construction")
    parser.add_argument("--candidates", default=None, help="comma-separated candidate disease ids (with --match)")
    parser.add_argument("--patient-hpo", default=None, help="comma-separated patient HPO ids (with --match)")
    args = parser.parse_args()

    if args.match:
        if not args.candidates or not args.patient_hpo:
            raise SystemExit("--match requires --candidates and --patient-hpo")
        tables = _load_tables(args.out)
        disease_to_symptom_df, symptom_idf_df, disease_hpo_name_df, _, symptom_hpo_name_df = tables
        d2s: Dict[str, Dict[str, float]] = {}
        for row in disease_to_symptom_df.itertuples(index=False):
            d2s.setdefault(str(row[0]), {})[str(row[1])] = float(row[2])
        idf = {str(row[0]): float(row[1]) for row in symptom_idf_df.itertuples(index=False)}
        names = {str(row[0]): str(row[1]) for row in disease_hpo_name_df.itertuples(index=False)}
        hpo_to_symptom: Dict[str, List[str]] = {}
        for row in symptom_hpo_name_df.itertuples(index=False):
            symptom_id, hpo_id = str(row[0]), str(row[2])
            if hpo_id and hpo_id.upper().startswith("HP:"):
                hpo_to_symptom.setdefault(hpo_id, []).append(symptom_id)
        ranked = match_diseases(
            [c.strip() for c in args.candidates.split(DB_PATH_SEPARATOR) if c.strip()],
            [h.strip() for h in args.patient_hpo.split(DB_PATH_SEPARATOR) if h.strip()],
            d2s, idf, names, hpo_to_symptom,
        )
        for row in ranked:
            print(f"{row['disease_id']}\t{row['disease_name']}\tmatched={row['match_count']}\tscore={row['score']}")
        return

    tables = build_hpo_tables(args.nodes, args.relations)
    os.makedirs(args.out, exist_ok=True)
    for name, frame in tables.items():
        path = os.path.join(args.out, f"{name}.csv")
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"written {path} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
