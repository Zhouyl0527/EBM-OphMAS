# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
from itertools import islice
import pandas as pd
from collections import defaultdict
import math
import os
from functools import lru_cache
import re


@lru_cache(maxsize=1)
def get_cached_matcher(nodes_file, relations_file):
    """带缓存的 KG 匹配器工厂函数（保留原有接口）。
    Cached factory for the KG matcher, keeping the original call signature.
    """
    return HPODiseaseMatcher(nodes_file, relations_file)


class HPODiseaseMatcher:
    @staticmethod
    def normalize_disease_name(name: str) -> str:
        """
        疾病名称标准化函数
        处理：前缀（双眼/单眼/左眼/右眼）、括号内容、瞳孔侧别后缀、空白、特殊符号。

        Disease-name normaliser: strips laterality prefixes, bracketed content, common
        ophthalmic suffixes, whitespace and punctuation.
        """
        if not name or not isinstance(name, str):
            return ""

        # 1. 移除前缀"双眼"、"单眼"、"左眼"、"右眼"（中文临床写法，属数据契约）
        # Strip Chinese laterality prefixes; these are clinical vocabulary, part of the data contract.
        name = re.sub(r'^(双眼|单眼|左眼|右眼)', '', name)

        # 2. 移除所有括号及括号内的内容 / drop bracketed content
        name = re.sub(r'\([^)]*\)', '', name)
        name = re.sub(r'\[[^\]]*\]', '', name)
        name = re.sub(r'\{[^}]*\}', '', name)

        # 3. 移除常见的眼科疾病后缀（按长度从长到短）
        # Strip common ophthalmic disease suffixes, longest first (Chinese terms, part of the data contract).
        suffixes_to_remove = [
            "综合征", "综合症", "发育不良", "营养不良", "病变", "异常",
            "障碍", "缺陷", "畸形", "疾患", "病", "症", "型", "眼型"
        ]
        suffixes_to_remove.sort(key=lambda x: len(x), reverse=True)

        for suffix in suffixes_to_remove:
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break

        # 4. 移除所有空白字符 / remove whitespace
        name = re.sub(r'\s+', '', name)

        # 5. 转换为小写 / lower-case
        name = name.lower()

        # 6. 移除特殊符号 / drop punctuation
        name = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', name)

        return name.strip()

    def calculate_disease_match_score(self, disease_hpo_id: str, patient_hpo_list: list,
                                      disease_name: str = None) -> dict:
        """
        计算指定疾病与患者 HPO 列表的匹配度。
        注意：疾病节点通常不携带 hpo_id，因此需传入 disease_name 参与名称匹配。

        Score one disease against the patient HPO list. Disease nodes usually carry no hpo_id,
        so `disease_name` is required for name-based matching.
        """
        disease_node_ids = []

        # 第一步：尝试通过疾病名称匹配（当前知识图谱中疾病节点未携带 hpo_id，名称匹配是唯一途径）
        # Step 1: name-based matching; disease nodes carry no hpo_id in the released KG.
        if disease_name and disease_name.strip():
            normalized_name = self.normalize_disease_name(disease_name)
            if normalized_name in self.normalized_name_to_id:
                disease_node_ids = self.normalized_name_to_id[normalized_name]
                self.last_match_method = "名称标准化匹配"  # match_method label surfaced in the result payload
            else:
                self.last_match_method = "匹配失败"
        else:
            self.last_match_method = "未传入疾病名称"

        if not disease_node_ids:
            return {
                "disease_hpo_id": disease_hpo_id,
                "disease_name": disease_name,
                "match_count": 0,
                "total_score": 0.0,
                "matched_hpo_ids": [],
                "kg_match_available": False,
                "match_method": self.last_match_method
            }

        disease_node_id = disease_node_ids[0]
        # 获取该疾病的所有症状节点 ID / symptom nodes attached to this disease
        disease_symptom_ids = self.disease_to_symptoms.get(disease_node_id, set())

        matched_hpo_ids = []
        total_score = 0.0

        for patient_hpo in patient_hpo_list:
            patient_hpo = patient_hpo.strip()
            # 查找患者 HPO 对应的症状节点 ID / map the patient HPO code onto symptom node ids
            symptom_node_ids = self.hpo_to_id.get(patient_hpo, [])
            for symptom_id in symptom_node_ids:
                if symptom_id in disease_symptom_ids:
                    matched_hpo_ids.append(patient_hpo)
                    # 使用 IDF 权重 × 医学权重计算得分 / IDF weight times the medical weight
                    total_score += self.idf_scores.get(symptom_id, 0.1) * self.symptom_weights.get(symptom_id, 1.0)
                    break

        return {
            "disease_hpo_id": disease_hpo_id,
            "disease_name": disease_name,
            "match_count": len(matched_hpo_ids),
            "total_score": round(total_score, 4),
            "matched_hpo_ids": matched_hpo_ids,
            "kg_match_available": True,
            "match_method": self.last_match_method
        }

    def __init__(self, nodes_file, relations_file):
        """
        初始化疾病-症状匹配器。
        当前知识图谱结构：
        - 节点标签：疾病、症状、病因（中文标签，属数据契约）
        - 关系类型：症状（症状→疾病）、病因（病因→疾病）
        - 疾病节点：无 hpo_id 字段
        - 症状节点：有 hpo_id 字段

        Initialise the disease-symptom matcher. Node labels and relation types are Chinese
        strings in the released KG export and are part of the data contract.
        """
        self._load_data(nodes_file, relations_file)
        self._calculate_idf()
        self._build_normalized_name_index()

        # 初始化完成打印 / startup summary
        print("\n[kg-matcher] initialisation complete")
        print(f"- total nodes: {len(self.disease_id_to_info)}")
        print(f"- disease nodes: {len(self.disease_to_symptoms)}")
        print(f"- symptom nodes: {len(self.symptom_to_diseases)}")
        print(f"- normalised disease names: {self.normalized_name_count}")

    def _build_normalized_name_index(self):
        """构建标准化疾病名称索引，只处理标签为"疾病"的节点。
        Build the normalised disease-name index; only nodes labelled 疾病 (disease) are used.
        """
        self.normalized_name_to_id = defaultdict(list)

        for node_id, info in self.disease_id_to_info.items():
            if info['label'] == '疾病':  # KG label value, part of the data contract
                original_name = info['name']
                normalized_name = self.normalize_disease_name(original_name)
                if normalized_name:
                    self.normalized_name_to_id[normalized_name].append(node_id)

        self.normalized_name_count = len(self.normalized_name_to_id)

    def _load_data(self, nodes_file, relations_file):
        """加载节点和关系数据 / load the node and relation tables."""
        self.hpo_to_id = defaultdict(list)  # 症状 hpo_id -> 症状节点 ID / symptom HPO code to node ids
        self.name_to_id = defaultdict(list)  # 节点名称 -> 节点 ID / node name to node ids
        nodes_df = pd.read_csv(nodes_file, dtype=str)
        node_info = {}

        for _, row in nodes_df.iterrows():
            node_id = row['id:ID']
            name = row['name']
            hpo_id = row['hpo_id'] if pd.notna(row['hpo_id']) else ""
            label = row[':LABEL']

            node_info[node_id] = {
                'name': name,
                'hpo_id': hpo_id,
                'label': label,
                'description': row.get('description', '')
            }

            # 只有症状节点有 hpo_id / only symptom nodes carry an hpo_id
            if hpo_id and hpo_id.strip() and label == '症状':  # KG label value, part of the data contract
                self.hpo_to_id[hpo_id.strip()].append(node_id)
            if name and name.strip():
                self.name_to_id[name.strip()].append(node_id)

        # 读取关系数据 / read the relation table
        relations_df = pd.read_csv(relations_file, dtype=str)
        self.symptom_to_diseases = defaultdict(set)       # 症状节点 ID -> {(疾病 ID, 医学权重)}
        # symptom node id -> {(disease id, medical weight)}
        self.disease_to_symptoms = defaultdict(set)       # 疾病节点 ID -> {症状节点 ID}
        # disease node id -> {symptom node ids}
        self.disease_to_symptom_names = defaultdict(set)  # 疾病 ID -> {症状名称}
        # disease id -> {symptom names}
        self.symptom_weights = defaultdict(float)         # 症状节点 ID -> 医学权重
        # symptom node id -> medical weight

        for _, rel in relations_df.iterrows():
            rel_type = rel.get(':TYPE', '')
            start_id = rel[':START_ID']
            end_id = rel[':END_ID']
            weight = rel.get('weight', 1.0)
            try:
                weight = float(weight)
            except (ValueError, TypeError):
                weight = 1.0

            # 只处理"症状"类型的关系 / keep symptom-type relations only
            if rel_type == '症状' and start_id in node_info and end_id in node_info:  # KG relation type value
                # 关系方向约定：START_ID=疾病，END_ID=症状
                # Edge convention: START_ID is the disease, END_ID is the symptom.
                disease_id = start_id
                symptom_id = end_id

                self.symptom_to_diseases[symptom_id].add((disease_id, weight))
                self.disease_to_symptoms[disease_id].add(symptom_id)
                self.symptom_weights[symptom_id] = weight
                symptom_name = node_info[symptom_id]['name']
                self.disease_to_symptom_names[disease_id].add(symptom_name)

        self.disease_hpo_to_name = {
            info['hpo_id']: info['name']
            for info in node_info.values()
            if info['hpo_id'] and info['label'] == '症状'
        }
        self.disease_id_to_info = node_info

    def _calculate_idf(self):
        """
        按论文 Algorithm 3 实现 IDF 计算：idf = ln(N / (df + ε))，其中 ε = 1，下限 0.1。
        IDF exactly as reported in Algorithm 3 of the manuscript.
        """
        total_diseases = len(self.disease_to_symptoms)
        self.idf_scores = {}
        epsilon = 1.0
        idf_min = 0.1

        for symptom_node_id, diseases_set in self.symptom_to_diseases.items():
            df = len(diseases_set)
            idf = math.log(total_diseases / (df + epsilon)) if total_diseases > 0 else idf_min
            self.idf_scores[symptom_node_id] = max(idf, idf_min)

    def find_diseases_by_symptoms(self, symptom_hpo_list, top_k=None,
                                  enable_fuzzy_match=True,
                                  min_match_count=1):
        """
        按患者症状检索候选疾病：排序先按匹配数量降序，再按总得分降序。
        Rank candidate diseases by matched-symptom count first, then by total score.
        """
        if not symptom_hpo_list:
            return []

        scores = defaultdict(float)
        disease_match_count = defaultdict(int)
        disease_matched_symptoms = defaultdict(set)

        matched_symptom_node_ids = set()
        for symptom_hpo in symptom_hpo_list:
            symptom_hpo = symptom_hpo.strip()
            if symptom_hpo in self.hpo_to_id:
                for symptom_node_id in self.hpo_to_id[symptom_hpo]:
                    matched_symptom_node_ids.add(symptom_node_id)
                    for disease_id, med_weight in self.symptom_to_diseases.get(symptom_node_id, set()):
                        idf = self.idf_scores.get(symptom_node_id, 0.1)
                        contribution = med_weight * idf
                        scores[disease_id] += contribution
                        disease_match_count[disease_id] += 1
                        disease_matched_symptoms[disease_id].add(symptom_hpo)

        if enable_fuzzy_match and len(matched_symptom_node_ids) < len(symptom_hpo_list) * 0.5:
            pass  # 预留：模糊匹配触发条件 / reserved hook for fuzzy matching

        results = []
        sorted_diseases = sorted(
            scores.items(),
            key=lambda x: (disease_match_count[x[0]], x[1]),
            reverse=True
        )[:top_k]

        for disease_id, total_score in sorted_diseases:
            if disease_id in self.disease_id_to_info:
                info = self.disease_id_to_info[disease_id]
                name = info['name']
                disease_hpo = info['hpo_id']  # 疾病节点未携带 hpo_id 时为空 / empty when the disease node has no HPO code
            else:
                name = "未知疾病"  # rendered in the result payload, kept in Chinese
                disease_hpo = ""

            if disease_match_count[disease_id] < min_match_count:
                continue

            results.append({
                "id": disease_id,
                "disease_hpo_id": disease_hpo,
                "hpo_id": disease_hpo,
                "disease_name_cn": name,
                "name": name,
                "total_score": round(total_score, 4),
                "match_count": disease_match_count[disease_id],
                "matched_symptoms": list(disease_matched_symptoms[disease_id])
            })

        return results

    def get_phenotypes_for_disease(self, disease_id):
        """原有接口：获取指定疾病关联的所有表型名称（按名称排序）。
        Legacy interface: all phenotype names attached to one disease, sorted.
        """
        phenotypes = self.disease_to_symptoms.get(disease_id, set())
        phenotype_names = []
        for phenotype in phenotypes:
            if phenotype in self.disease_id_to_info:
                phenotype_names.append(self.disease_id_to_info[phenotype]['name'])
        return sorted(phenotype_names)

    def get_phenotype_hpo_ids_for_disease(self, disease_id):
        """原有接口：获取指定疾病关联的所有表型 HPO ID（按 ID 排序）。
        Legacy interface: all phenotype HPO codes attached to one disease, sorted.
        """
        phenotypes = self.disease_to_symptoms.get(disease_id, set())
        phenotype_hpo_ids = []
        for phenotype in phenotypes:
            if phenotype in self.disease_id_to_info:
                hpo_id = self.disease_id_to_info[phenotype]['hpo_id']
                if hpo_id:
                    phenotype_hpo_ids.append(hpo_id)
        return sorted(phenotype_hpo_ids)

    def find_disease_by_name(self, disease_name: str) -> list:
        """通过疾病名称查找疾病信息（标准化后精确匹配）。
        Look a disease up by name using the normalised index.
        """
        normalized_name = self.normalize_disease_name(disease_name)
        if normalized_name not in self.normalized_name_to_id:
            return []

        results = []
        for node_id in self.normalized_name_to_id[normalized_name]:
            if node_id in self.disease_id_to_info:
                info = self.disease_id_to_info[node_id]
                results.append({
                    "id": node_id,
                    "name": info['name'],
                    "hpo_id": info['hpo_id'],
                    "label": info['label'],
                    "symptom_count": len(self.disease_to_symptoms.get(node_id, set()))
                })
        return results


# 测试代码 / manual sanity check
if __name__ == "__main__":
    # 请替换为你的实际文件路径（默认数据目录为仓库 data/，从仓库根运行）
    # Point these at your local KG export; the default data directory is the repository `data/`,
    # so run this from the repository root.
    matcher = HPODiseaseMatcher('data/nodes.csv', 'data/relations.csv')

    print("\n=== name matching test ===")
    test_names = [
        "青光眼",
        "双眼青光眼",
        "青光眼(POAG)",
        "青光眼 眼型",
        "巩膜外层炎",
        "双眼巩膜外层炎",
        "交感性眼炎"
    ]

    for test_name in test_names:
        result = matcher.find_disease_by_name(test_name)
        if result:
            print(f"[OK] '{test_name}' matched: {result[0]['name']} (symptoms: {result[0]['symptom_count']})")
        else:
            print(f"[FAIL] '{test_name}' not matched")

    # 测试匹配度计算 / score calculation test
    print("\n=== match-score test ===")
    hpo_list = [
            "HP:0030953",
            "HP:0000593",
            "HP:0000594",
            "HP:0011484",
            "HP:0007695",
            "HP:0000518",
            "HP:0100832",
            "HP:0034362",
            "HP:0012632",
            "HP:0031701"
        ]

    result = matcher.calculate_disease_match_score("", hpo_list, disease_name="交感性眼炎")
    print(f"disease: sympathetic ophthalmia")
    print(f"- match method: {result['match_method']}")
    print(f"- matched symptoms: {result['match_count']}")
    print(f"- total score: {result['total_score']}")
    print(f"- matched HPO ids: {result['matched_hpo_ids']}")
