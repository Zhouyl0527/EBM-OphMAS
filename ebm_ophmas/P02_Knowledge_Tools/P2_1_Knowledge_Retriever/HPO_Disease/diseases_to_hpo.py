# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
from typing import Dict, List, Optional
import pandas as pd
import json
import os
from datetime import datetime


class DiseasesToHPO:
    """疾病 ID 查询相关 HPO 术语（独立模块）。
    Look up HPO terms annotated to a disease identifier (standalone module).
    """

    def __init__(self, hpoa_path: Optional[str] = None):
        """
        初始化疾病→HPO 查询器。
        Initialise the disease-to-HPO lookup.

        Args:
            hpoa_path: phenotype.hpoa 文件路径 / path to phenotype.hpoa
        """
        # 参数校验 / validate the argument
        if hpoa_path is None:
            raise ValueError("hpoa_path is required (path to phenotype.hpoa)")

        self.hpoa_path = hpoa_path
        self.df = None
        self.cache: Dict[str, List[Dict]] = {}  # 缓存 疾病ID→HPO 结果 / query cache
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
                usecols=['database_id', 'hpo_id', 'evidence', 'frequency']
            )
            # 统一空值为 ''，避免后续处理异常 / normalise nulls to an empty string
            self.df = self.df.fillna('')
        except Exception as e:
            raise RuntimeError(f"failed to load the annotation file: {e}")

    def deduplicate_hpos(self, hpos: List[Dict]) -> List[Dict]:
        """对 HPO 列表按 hpo_id 去重，并合并重复条目的频率与证据。
        De-duplicate HPO entries by identifier, merging frequency and evidence fields.
        """
        dedup_dict = {}
        for hpo in hpos:
            hpo_id = hpo['hpo_id']
            if hpo_id not in dedup_dict:
                dedup_dict[hpo_id] = hpo
            else:
                # 合并频率（取最高值）/ keep the highest frequency
                existing_freq = dedup_dict[hpo_id]['frequency_value']
                new_freq = hpo['frequency_value']
                if new_freq > existing_freq:
                    dedup_dict[hpo_id]['frequency'] = hpo['frequency']
                    dedup_dict[hpo_id]['frequency_value'] = new_freq
                # 合并证据（去重）/ merge evidence, avoiding duplicates
                existing_evidence = dedup_dict[hpo_id]['evidence']
                new_evidence = hpo['evidence']
                if new_evidence and new_evidence not in existing_evidence:
                    dedup_dict[hpo_id]['evidence'] = f"{existing_evidence}; {new_evidence}".strip('; ')

        return list(dedup_dict.values())

    def query(self, disease_id: str) -> List[Dict]:
        """
        核心方法：根据疾病 ID 查询 HPO 术语。
        Core method: return the HPO terms annotated to a disease identifier.

        Args:
            disease_id: 疾病 ID（如 OMIM:219700、ORPHA:58）/ disease identifier

        Returns:
            标准化 HPO 列表（含频率数值，已去重并按频率降序）/ normalised list with frequency values
        """
        # 初始化数据 / lazy-load the table
        if self.df is None:
            self.load_data()

        # 参数格式校验 / validate the identifier prefix
        valid_prefixes = ["OMIM:", "ORPHA:", "DECIPHER:"]
        if not any(prefix in disease_id for prefix in valid_prefixes):
            print(f"[warning] malformed disease id {disease_id} (expected e.g. OMIM:xxxxxx)")

        # 缓存命中 / cache hit
        if disease_id in self.cache:
            return self.cache[disease_id]

        # 执行查询 / run the lookup
        results = self.df[self.df['database_id'] == disease_id].copy()

        # 转换为标准化字典 / normalise the rows
        hpos = []
        for _, row in results.iterrows():
            # 解析频率数值 / parse the frequency
            frequency_str = row.get('frequency', '')
            frequency_value = self.parse_frequency_to_value(frequency_str)

            hpo_dict = {
                "hpo_id": row['hpo_id'] or None,
                "evidence": row.get('evidence', '') or None,
                "frequency": frequency_str or None,
                "frequency_value": round(frequency_value, 4),  # 频率数值 / numeric frequency
                "disease_id": disease_id,
            }
            hpos.append(hpo_dict)

        # 去重 / de-duplicate
        hpos = self.deduplicate_hpos(hpos)

        # 按频率数值降序排序（频率越高越靠前）/ sort by descending frequency
        hpos.sort(key=lambda x: x['frequency_value'], reverse=True)

        # 缓存结果 / cache the answer
        self.cache[disease_id] = hpos
        print(f"[hpo] disease id {disease_id} matched {len(hpos)} HPO terms after de-duplication\n")
        return hpos

    def save_result(self, hpos: List[Dict], disease_id: str, filename: Optional[str] = None) -> str:
        """
        保存查询结果到 JSON 文件（含元数据）。
        Persist the query result as JSON together with provenance metadata.

        Args:
            hpos: query 方法返回的 HPO 列表 / terms returned by `query`
            disease_id: 查询的疾病 ID / queried disease id
            filename: 自定义文件名 / custom filename

        Returns:
            保存的文件路径 / written file path
        """
        if filename is None:
            filename = f"disease_{disease_id.replace(':', '_')}_hpos.json"

        # 构造完整结果（含元数据）/ payload with metadata
        save_data = {
            "metadata": {
                "query_disease_id": disease_id,
                "hpoa_path": self.hpoa_path,
                "hpoa_version": self.hpoa_version,
                "total_hpos": len(hpos)
            },
            "hpos": hpos
        }

        # 保存 JSON（ensure_ascii=False 以保留中文与特殊字符）
        # Write the JSON; ensure_ascii=False keeps non-ASCII content intact.
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"[hpo] result written to {filename}")
        return filename


def main(hpoa_path: Optional[str] = None, disease_id: Optional[str] = None) -> List[Dict]:
    """
    主函数（保持原有接口兼容）。
    Entry point kept compatible with the previous signature.

    Args:
        hpoa_path: phenotype.hpoa 文件路径 / path to phenotype.hpoa
        disease_id: 要查询的疾病 ID / disease to query

    Returns:
        标准化的 HPO 列表 / normalised list of HPO terms
    """
    # 初始化查询器 / build the lookup object
    queryer = DiseasesToHPO(hpoa_path=hpoa_path)

    # 参数校验 / validate the argument
    if disease_id is None:
        raise ValueError("disease_id is required (for example OMIM:219700)")

    # 执行查询 / run the query
    hpos = queryer.query(disease_id)

    return hpos


if __name__ == "__main__":
    # 示例：传参运行（仓库根下的 data/ 为默认数据目录，从仓库根运行）
    # Example call; run it from the repository root, where `data/` holds the default data files.
    result = main(
        hpoa_path="data/phenotype.hpoa",
        disease_id="OMIM:219700"
    )
    print("\n=== query result ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
