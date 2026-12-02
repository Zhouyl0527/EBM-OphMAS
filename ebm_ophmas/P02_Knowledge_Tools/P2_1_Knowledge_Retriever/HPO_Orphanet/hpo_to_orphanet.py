# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
# P02_Knowledge_Tools/P2_1_Knowledge_Retriever/HPO_Orphanet/hpo_to_orphanet.py
import re
import json
import os
from typing import Dict, List, Optional
from collections import defaultdict


class HPOToOrphanet:
    """HPO ID 查询 ORPHA 疾病（仅处理 HPO→疾病单向查询）。
    Look up ORPHA diseases for an HPO term; one-directional (HPO to disease).
    """

    def __init__(self, xml_file: Optional[str] = None):
        """
        初始化 HPO→ORPHA 查询器。
        Initialise the HPO-to-ORPHA lookup.

        Args:
            xml_file: Orphanet XML 文件路径（如 en_product4.xml）；为 None 时报错
                      / path to the Orphanet XML (e.g. en_product4.xml); required
        """
        # 参数校验 / validate the argument
        if xml_file is None:
            raise ValueError("xml_file is required (path to the Orphanet XML file)")

        self.xml_file = xml_file
        self.hpo_map: defaultdict[str, List[Dict]] = defaultdict(list)  # HPO→疾病映射 / HPO-to-disease map
        self._load()  # 初始化时加载数据 / load on construction

    def _load(self) -> None:
        """加载 XML 并构建 HPO→ORPHA 疾病映射（仅保留所需映射）。
        Load the XML and build the HPO-to-disease map.
        """
        try:
            with open(self.xml_file, 'r', encoding='utf-8') as f:
                data = f.read()
            print(f"[hpo->orphanet] XML file loaded: {self.xml_file}")

            # 正则提取核心信息 / extract the three core fields
            matches = re.findall(
                r'<OrphaCode>(\d+)</OrphaCode>.*?<Name[^>]*lang="en"[^>]*>(.*?)</Name>.*?<HPOId>(HP:\d+)</HPOId>',
                data, re.DOTALL | re.IGNORECASE
            )

            # 仅构建 HPO→疾病映射 / build the HPO-to-disease map only
            for orpha_num, disease_name, hpo_id in matches:
                self.hpo_map[hpo_id].append({
                    "disease_id": f"ORPHA:{orpha_num}",
                    "disease_name": disease_name.strip(),
                    "source": "Orphanet"
                })

            print(f"[hpo->orphanet] parsed {len(self.hpo_map)} HPO terms with ORPHA associations")
        except Exception as e:
            raise RuntimeError(f"failed to parse the XML: {e}")

    def query(self, hpo_id: str) -> List[Dict]:
        """
        核心方法：HPO ID 查询 ORPHA 疾病。
        Core method: look up ORPHA diseases for one HPO term.

        Args:
            hpo_id: HPO 术语 ID（如 HP:0001257）/ HPO term identifier

        Returns:
            JSON 兼容的 ORPHA 疾病列表 / JSON-compatible list of ORPHA diseases
        """
        # 参数格式校验 / validate the identifier format
        if not hpo_id.startswith("HP:"):
            print(f"[hpo->orphanet] warning: malformed HPO id {hpo_id} (expected HP:xxxxxxx)")

        diseases = self.hpo_map.get(hpo_id, [])
        print(f"[hpo->orphanet] HPO id {hpo_id} matched {len(diseases)} ORPHA diseases")
        return diseases

    def save_result(self, diseases: List[Dict], hpo_id: str, filename: Optional[str] = None) -> str:
        """
        保存 HPO→疾病查询结果到 JSON 文件。
        Persist the query result as JSON.

        Args:
            diseases: query 方法返回的疾病列表 / diseases returned by `query`
            hpo_id: 查询的 HPO ID（用于文件名）/ queried HPO id, used in the filename
            filename: 自定义文件名，None 则自动生成 / custom filename, generated when None

        Returns:
            保存的文件路径 / written file path
        """
        if filename is None:
            filename = f"hpo_{hpo_id.replace(':', '_')}_orphanet_diseases.json"

        # 标准化保存数据 / standardised payload
        save_data = {
            "query_hpo_id": hpo_id,
            "source_xml": self.xml_file,
            "total_diseases": len(diseases),
            "orphanet_diseases": diseases
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"[hpo->orphanet] result written to {filename}")
        return filename


def main(xml_file: Optional[str] = None, hpo_id: Optional[str] = None) -> List[Dict]:
    """
    主函数（支持传参，返回 JSON 兼容结果）。
    Entry point accepting explicit arguments and returning a JSON-compatible list.

    Args:
        xml_file: Orphanet XML 文件路径 / Orphanet XML path
        hpo_id: 要查询的 HPO ID / HPO term to query

    Returns:
        ORPHA 疾病列表 / list of ORPHA diseases
    """
    # 初始化查询器 / build the lookup object
    queryer = HPOToOrphanet(xml_file=xml_file)

    # 参数校验 / validate the argument
    if hpo_id is None:
        raise ValueError("hpo_id is required (for example HP:0001257)")
    # 执行查询 / run the query
    diseases = queryer.query(hpo_id)

    return diseases


if __name__ == "__main__":
    # 示例：传参运行（路径按本地数据目录调整）
    # Example call; adjust the path to your local data directory.
    main(
        xml_file="data/en_product4.xml",
        hpo_id="HP:0001257"
    )
