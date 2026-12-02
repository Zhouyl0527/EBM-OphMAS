# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
import json
import pandas as pd
import re
import os
from functools import lru_cache

# ========================================
# 全局单例缓存 / module-level singleton cache
# ========================================
_engine_singleton = None


class CaseSimilarityEngine:
    """病例相似度引擎：按 HPO 集合的 Jaccard 相似度检索相似病例。
    Case-similarity engine: retrieves similar cases by the Jaccard similarity of HPO sets.
    """

    def __init__(self, db_path):
        self.db_path = db_path
        self.df = self._load_db()

    def _load_db(self):
        """加载病例库 CSV（列名与病例库格式示例一致）。
        Load the case-repository CSV (columns follow data/examples/case_repository.example.csv).
        """
        try:
            df = pd.read_csv(
                self.db_path,
                dtype={
                    'case_id': str,
                    'hpo_ids': str,
                    'disease': str,
                    '入院诊断': str,   # 病例库中文列名，属数据契约，保持不变 / Chinese column name, part of the data contract
                    'original_text': str
                }
            )
            df['hpo_ids'] = df['hpo_ids'].fillna("")
            # 缺失诊断文本以中文占位回填，保证报告呈现一致 / Chinese placeholders keep the report rendering consistent
            df['disease'] = df['disease'].fillna("未知确诊疾病")
            df['入院诊断'] = df['入院诊断'].fillna("未知入院诊断")
            # print(f"case repository loaded, {len(df)} rows")  # 并行模式下关闭 / disabled in parallel mode
            return df
        except FileNotFoundError:
            print(f"[ERROR] case repository not found: {self.db_path}")
            return pd.DataFrame()
        except Exception as e:
            print(f"[ERROR] failed to load the case repository: {e}")
            return pd.DataFrame()

    def calculate_confidence(self, query_hpo_set, case_hpo_set):
        """Jaccard 相似度（交集/并集），返回 (分数, 命中 HPO 列表)。
        Jaccard similarity (intersection over union); returns (score, matched HPO list).
        """
        if not query_hpo_set or not case_hpo_set:
            return 0.0, []
        intersection = query_hpo_set.intersection(case_hpo_set)
        union = query_hpo_set.union(case_hpo_set)
        if len(union) == 0:
            return 0.0, []
        score = len(intersection) / len(union)
        return score, list(intersection)

    def search_similar_cases(self, input_json_str, top_k=5, exclude_case_id=None):
        """按患者 HPO 集合检索 Top-k 相似病例。检索前先去掉同名病例（避免自证）。
        Retrieve the Top-k similar cases for a patient HPO set, optionally excluding the query case.
        """
        try:
            if isinstance(input_json_str, dict):
                input_data = input_json_str
            else:
                input_data = json.loads(input_json_str)
        except Exception as e:
            return {"error": f"JSON parsing failed: {str(e)}"}

        query_hpo_ids = set()
        matched_entities = input_data.get("matched_entities", [])
        for entity in matched_entities:
            hid = entity.get("hpo_id")
            if hid:
                query_hpo_ids.add(hid)

        if not query_hpo_ids:
            return {"error": "no valid hpo_id found in the input"}

        # print(f"query features ({len(query_hpo_ids)}): {query_hpo_ids}")  # 并行模式下关闭 / disabled in parallel mode

        results = []
        for index, row in self.df.iterrows():
            current_case_id = str(row.get('case_id', ''))
            if exclude_case_id and current_case_id == str(exclude_case_id):
                continue

            case_hpo_str = str(row.get('hpo_ids', ''))
            if not case_hpo_str:
                continue
            case_hpo_set = set(case_hpo_str.split('|'))
            score, matched_terms = self.calculate_confidence(query_hpo_ids, case_hpo_set)
            if score > 0:
                case_dict = row.to_dict()
                case_dict['similarity_score'] = score
                case_dict['confidence_percent'] = f"{score * 100:.1f}%"
                case_dict['matched_hpo_list'] = matched_terms
                results.append(case_dict)

        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        final_results = results[:top_k]

        response = {
            "query_summary": {
                "input_hpo_count": len(query_hpo_ids),
                "input_hpo_ids": list(query_hpo_ids),
                "excluded_case_id": exclude_case_id
            },
            "total_matches_found": len(results),
            "top_results": final_results
        }
        return response


# ========================================
# 对外暴露的缓存工厂函数 / cached factory exposed to callers
# ========================================
@lru_cache(maxsize=1)
def get_cached_case_engine(db_path):
    return CaseSimilarityEngine(db_path)


def main(db_path: str, input_data: dict, top_k: int = 5, exclude_case_id: str = None):
    """供中央主机调用的入口：返回 JSON 字符串。
    Entry point used by the central host; returns a JSON string.
    """
    # 使用缓存获取引擎，避免每次重建 / reuse the cached engine instead of rebuilding it
    engine = get_cached_case_engine(db_path)
    result_dict = engine.search_similar_cases(
        input_json_str=input_data,
        top_k=top_k,
        exclude_case_id=exclude_case_id
    )
    result_json = json.dumps(result_dict, ensure_ascii=False, indent=2)
    return result_json
