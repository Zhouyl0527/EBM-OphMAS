# -*- coding: utf-8 -*-
# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
"""
HPO / Orphanet 公开数据下载脚本
HPO / Orphanet public-data download script
================================
EBM-OphMAS 的知识检索模块需要以下公开数据文件。本脚本从官方源下载并
解压至 data/ 目录（脚本运行目录下的 data 文件夹）。

1. hp.obo            Human Phenotype Ontology 本体定义 / ontology definition
2. phenotype.hpoa    基因-表型关联注释 / gene-phenotype annotations
3. en_product4.xml   Orphanet 罕见病-基因关联 / Orphanet rare-disease-to-gene associations

数据源（均为公开可再分发数据）/ sources (all public, redistributable):
  https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo
  https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa
  https://www.orphadata.com/data/xml/en_product4.xml

用法 / Usage:
    python scripts/download_hpo_data.py          # 下载全部文件到 data/ / download everything into data/
    python scripts/download_hpo_data.py --only hp.obo
    python scripts/download_hpo_data.py --output-dir /your/data/path
"""
import argparse
import os
import sys
import urllib.request

try:
    import requests
except ImportError:
    requests = None

DEFAULT_FILES = {
    "hp.obo": "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo",
    "phenotype.hpoa": "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa",
    "en_product4.xml": "https://www.orphadata.com/data/xml/en_product4.xml",
}


def download(url: str, dest: str) -> None:
    """下载单个文件到指定路径。优先使用 requests，失败时回退 urllib。
    Download one file. Prefers requests and falls back to urllib.
    """
    print(f"[download] {os.path.basename(dest)} <- {url}")
    if requests is not None:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
    else:
        with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as f:
            f.write(resp.read())
    print(f"[ok] {dest} ({os.path.getsize(dest)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HPO / Orphanet public data")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(DEFAULT_FILES.keys()),
        default=None,
        help="只下载指定文件（默认全部）/ download only the listed files (all by default)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"),
        help="输出目录（默认仓库根目录下 data/）/ output directory (default: the repository's data/ directory)",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    targets = args.only or list(DEFAULT_FILES.keys())
    for name in targets:
        url = DEFAULT_FILES[name]
        dest = os.path.join(out_dir, name)
        try:
            download(url, dest)
        except Exception as e:
            print(f"[error] failed to download {name}: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
