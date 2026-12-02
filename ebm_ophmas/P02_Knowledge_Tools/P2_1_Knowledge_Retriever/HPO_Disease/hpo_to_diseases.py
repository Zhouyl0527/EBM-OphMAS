# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
from typing import Dict, List, Optional
import pandas as pd
import json
import os


class HPOToDiseases:
    """HPO ID 查询相关疾病（独立模块）。
    Look up diseases annotated to an HPO term (standalone module).
    """

    def __init__(self, hpoa_path: Optional[str] = None):
        """
        初始化 HPO→疾病 查询器。
        Initialise the HPO-to-disease lookup.

        Args:
            hpoa_path: phenotype.hpoa 文件路径 / path to phenotype.hpoa
        """
        # 参数校验 / validate the argument
        if hpoa_path is None:
            raise ValueError("hpoa_path is required (path to phenotype.hpoa)")

        self.hpoa_path = hpoa_path
        self.df = None
        self.cache: Dict[str, List[Dict]] = {}  # 缓存 HPO ID→疾病 结果 / query cache
        self.hpoa_version = None                # hpoa 文件版本 / annotation-file version
        self.load_hpoa_version()                # 读取版本信息 / read the version header

    def load_hpoa_version(self) -> None:
        """从 hpoa 文件注释行提取版本信息。
        Read the version header from the commented lines of the .hpoa file.
        """
        try:
            with open(self.hpoa_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#version:'):
                        self.hpoa_version = line.strip().split(':', 1)[1].strip()
                        break
                    elif line.startswith('#hpo-version:'):
                        self.hpoa_version = line.strip().split(':', 1)[1].strip()
                        break
        except Exception as e:
            print(f"[warning] failed to read the HPOA version: {e}")
            self.hpoa_version = "unknown"

    def parse_frequency_to_value(self, frequency_str: str) -> float:
        """
        将 frequency 字符串转换为 0-1 的数值，便于排序与计算。
        支持格式：1/1 → 1.0、50% → 0.5、Very frequent → 0.9 等。

        Convert a frequency string to a 0-1 value for ranking and arithmetic.
        """
        if not frequency_str or pd.isna(frequency_str):
            return 0.0

        # 分数格式 / fraction form
        if '/' in frequency_str:
            try:
                numerator, denominator = frequency_str.split('/')
                return float(numerator) / float(denominator)
            except (ValueError, ZeroDivisionError):
                pass

        # 百分比格式 / percentage form
        if '%' in frequency_str:
            try:
                return float(frequency_str.replace('%', '')) / 100.0
            except ValueError:
                pass

        # 文本描述（HPO 标准频率术语）/ HPO standard frequency terms
        frequency_map = {
            "Obligate": 1.0,
            "Very frequent": 0.9,
            "Frequent": 0.75,
            "Occasional": 0.5,
            "Rare": 0.25,
            "Very rare": 0.05,
            "Excluded": 0.0
        }
        for text, value in frequency_map.items():
            if text.lower() in frequency_str.lower():
                return value

        return 0.0

    def load_data(self) -> None:
        """加载 HPO 数据（仅加载所需列，控制内存占用）。
        Load the annotation table, keeping only the columns actually used.
        """
        try:
            self.df = pd.read_csv(
                self.hpoa_path,
                sep='\t',
                comment='#',
                dtype=str,
                usecols=['database_id', 'disease_name', 'hpo_id', 'evidence', 'frequency']
            )
            # 统一空值为 ''，避免后续处理异常 / normalise nulls to an empty string
            self.df = self.df.fillna('')
        except Exception as e:
            raise RuntimeError(f"failed to load the annotation file: {e}")

    def deduplicate_diseases(self, diseases: List[Dict]) -> List[Dict]:
        """对疾病列表按 disease_id 去重，并合并重复条目的频率与证据。
        De-duplicate disease entries by identifier, merging frequency and evidence fields.
        """
        dedup_dict = {}
        for disease in diseases:
            disease_id = disease['disease_id']
            if disease_id not in dedup_dict:
                dedup_dict[disease_id] = disease
            else:
                # 合并频率（取最高值）/ keep the highest frequency
                existing_freq = dedup_dict[disease_id]['frequency_value']
                new_freq = disease['frequency_value']
                if new_freq > existing_freq:
                    dedup_dict[disease_id]['frequency'] = disease['frequency']
                    dedup_dict[disease_id]['frequency_value'] = new_freq
                # 合并证据（去重）/ merge evidence, avoiding duplicates
                existing_evidence = dedup_dict[disease_id]['evidence']
                new_evidence = disease['evidence']
                if new_evidence and new_evidence not in existing_evidence:
                    dedup_dict[disease_id]['evidence'] = f"{existing_evidence}; {new_evidence}".strip('; ')

        return list(dedup_dict.values())

    def query(self, hpo_id: str) -> List[Dict]:
        """
        核心方法：根据 HPO ID 查询疾病。
        Core method: return the diseases annotated to an HPO term.

        Args:
            hpo_id: HPO 术语 ID（如 HP:0001257）/ HPO term identifier

        Returns:
            标准化疾病列表（含频率数值，已去重并按频率降序）/ normalised list of diseases
        """
        # 初始化数据 / lazy-load the table
        if self.df is None:
            self.load_data()

        # 参数格式校验 / validate the identifier prefix
        if not hpo_id.startswith("HP:"):
            print(f"[warning] malformed HPO id {hpo_id} (expected HP:xxxxxxx)")

        # 缓存命中 / cache hit
        if hpo_id in self.cache:
            return self.cache[hpo_id]

        # 执行查询 / run the lookup
        results = self.df[self.df['hpo_id'] == hpo_id].copy()

        # 转换为标准化字典 / normalise the rows
        diseases = []
        for _, row in results.iterrows():
            # 解析频率数值 / parse the frequency
            frequency_str = row.get('frequency', '')
            frequency_value = self.parse_frequency_to_value(frequency_str)

            disease_dict = {
                "disease_id": row['database_id'] or None,
                "disease_name": row['disease_name'] or None,
                "evidence": row.get('evidence', '') or None,
                "frequency": frequency_str or None,
                "frequency_value": round(frequency_value, 4),  # 频率数值 / numeric frequency
                "hpo_id": hpo_id,
            }
            diseases.append(disease_dict)

        # 去重 / de-duplicate
        diseases = self.deduplicate_diseases(diseases)

        # 按频率数值降序排序（频率越高越靠前）/ sort by descending frequency
        diseases.sort(key=lambda x: x['frequency_value'], reverse=True)

        # 缓存结果 / cache the answer
        self.cache[hpo_id] = diseases
        print(f"[diseases] HPO id {hpo_id} matched {len(diseases)} diseases after de-duplication\n")
        return diseases

    def save_result(self, diseases: List[Dict], hpo_id: str, filename: Optional[str] = None) -> str:
        """
        保存查询结果到 JSON 文件（含元数据）。
        Persist the query result as JSON together with provenance metadata.

        Args:
            diseases: query 方法返回的疾病列表 / diseases returned by `query`
            hpo_id: 查询的 HPO ID / queried HPO id
            filename: 自定义文件名 / custom filename

        Returns:
            保存的文件路径 / written file path
        """
        if filename is None:
            filename = f"hpo_{hpo_id.replace(':', '_')}_diseases.json"

        # 构造完整结果（含元数据）/ payload with metadata
        save_data = {
            "metadata": {
                "query_hpo_id": hpo_id,
                "hpoa_path": self.hpoa_path,
                "hpoa_version": self.hpoa_version,
                "total_diseases": len(diseases)
            },
            "diseases": diseases
        }

        # 保存 JSON（ensure_ascii=False 以保留中文与特殊字符）
        # Write the JSON; ensure_ascii=False keeps non-ASCII content intact.
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"[diseases] result written to {filename}")
        return filename


def main(hpoa_path: Optional[str] = None, hpo_id: Optional[str] = None) -> List[Dict]:
    """
    主函数（保持原有接口兼容）。
    Entry point kept compatible with the previous signature.

    Args:
        hpoa_path: phenotype.hpoa 文件路径 / path to phenotype.hpoa
        hpo_id: 要查询的 HPO ID / HPO term to query

    Returns:
        标准化的疾病列表 / normalised list of diseases
    """
    # 初始化查询器 / build the lookup object
    queryer = HPOToDiseases(hpoa_path=hpoa_path)

    # 参数校验 / validate the argument
    if hpo_id is None:
        raise ValueError("hpo_id is required (for example HP:0001257)")

    # 执行查询 / run the query
    diseases = queryer.query(hpo_id)

    return diseases


if __name__ == "__main__":
    # 示例：传参运行（路径按本地数据目录调整）
    # Example call; adjust the path to your local data directory.
    result = main(
        hpoa_path="data/phenotype.hpoa",
        hpo_id="HP:0001257"
    )
    print("\n=== query result ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
