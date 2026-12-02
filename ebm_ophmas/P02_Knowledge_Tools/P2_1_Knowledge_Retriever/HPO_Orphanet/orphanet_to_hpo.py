# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
# P02_Knowledge_Tools/P2_1_Knowledge_Retriever/HPO_Orphanet/orphanet_to_hpo.py
import re
import json
import os
from typing import Dict, List, Optional
from collections import defaultdict


class OrphanetToHPO:
    """ORPHA 疾病 ID 查询 HPO 术语（仅处理疾病→HPO 单向查询）。
    Look up HPO terms for an ORPHA disease; one-directional (disease to HPO).
    """

    def __init__(self, xml_file: Optional[str] = None):
        """
        初始化 ORPHA→HPO 查询器。
        Initialise the ORPHA-to-HPO lookup.

        Args:
            xml_file: Orphanet XML 文件路径（如 en_product4.xml）；为 None 时报错
                      / path to the Orphanet XML (e.g. en_product4.xml); required
        """
        # 参数校验 / validate the argument
        if xml_file is None:
            raise ValueError("xml_file is required (path to the Orphanet XML file)")

        self.xml_file = xml_file
        self.disease_map: defaultdict[str, List[Dict]] = defaultdict(list)  # 疾病→HPO 映射 / disease-to-HPO map
        self._load()  # 初始化时加载数据 / load on construction

    def _load(self) -> None:
        """加载 XML 并构建 ORPHA 疾病→HPO 术语映射（仅保留所需映射）。
        Load the XML and build the disease-to-HPO map.
        """
        try:
            with open(self.xml_file, 'r', encoding='utf-8') as f:
                data = f.read()
            print(f"[orphanet->hpo] XML file loaded: {self.xml_file}")

            # 正则提取核心信息 / extract the two core fields
            matches = re.findall(
                r'<OrphaCode>(\d+)</OrphaCode>.*?<Name[^>]*lang="en"[^>]*>.*?</Name>.*?<HPOId>(HP:\d+)</HPOId>',
                data, re.DOTALL | re.IGNORECASE
            )

            # 仅构建疾病→HPO 映射 / build the disease-to-HPO map only
            for orpha_num, hpo_id in matches:
                self.disease_map[f"ORPHA:{orpha_num}"].append({
                    "hpo_id": hpo_id,
                    "source": "Orphanet"
                })

            print(f"[orphanet->hpo] parsed {len(self.disease_map)} ORPHA diseases with HPO associations")
        except Exception as e:
            raise RuntimeError(f"failed to parse the XML: {e}")

    def query(self, disease_id: str) -> List[Dict]:
        """
        核心方法：ORPHA 疾病 ID 查询 HPO 术语。
        Core method: look up HPO terms for one ORPHA disease.

        Args:
            disease_id: ORPHA 疾病 ID（如 ORPHA:58）/ ORPHA disease identifier

        Returns:
            JSON 兼容的 HPO 术语列表 / JSON-compatible list of HPO terms
        """
        # 参数格式校验 / validate the identifier format
        if not disease_id.startswith("ORPHA:"):
            print(f"[orphanet->hpo] warning: malformed disease id {disease_id} (expected ORPHA:xxx)")

        hpos = self.disease_map.get(disease_id, [])
        print(f"[orphanet->hpo] disease id {disease_id} matched {len(hpos)} HPO terms")
        return hpos

    def save_result(self, hpos: List[Dict], disease_id: str, filename: Optional[str] = None) -> str:
        """
        保存疾病→HPO 查询结果到 JSON 文件。
        Persist the query result as JSON.

        Args:
            hpos: query 方法返回的 HPO 列表 / HPO terms returned by `query`
            disease_id: 查询的疾病 ID（用于文件名）/ queried disease id, used in the filename
            filename: 自定义文件名，None 则自动生成 / custom filename, generated when None

        Returns:
            保存的文件路径 / written file path
        """
        if filename is None:
            filename = f"orphanet_{disease_id.replace(':', '_')}_hpos.json"

        # 标准化保存数据 / standardised payload
        save_data = {
            "query_disease_id": disease_id,
            "source_xml": self.xml_file,
            "total_hpos": len(hpos),
            "hpo_terms": hpos
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"[orphanet->hpo] result written to {filename}")
        return filename


def main(xml_file: Optional[str] = None, disease_id: Optional[str] = None) -> List[Dict]:
    """
    主函数（支持传参，返回 JSON 兼容结果）。
    Entry point accepting explicit arguments and returning a JSON-compatible list.

    Args:
        xml_file: Orphanet XML 文件路径 / Orphanet XML path
        disease_id: 要查询的 ORPHA 疾病 ID / ORPHA disease to query

    Returns:
        HPO 术语列表 / list of HPO terms
    """
    # 初始化查询器 / build the lookup object
    queryer = OrphanetToHPO(xml_file=xml_file)

    # 参数校验 / validate the argument
    if disease_id is None:
        raise ValueError("disease_id is required (for example ORPHA:58)")
    # 执行查询 / run the query
    hpos = queryer.query(disease_id)

    return hpos


if __name__ == "__main__":
    # 示例：传参运行（路径按本地数据目录调整）
    # Example call; adjust the path to your local data directory.
    main(
        xml_file="data/en_product4.xml",
        disease_id="ORPHA:58"
    )
