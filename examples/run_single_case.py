# -*- coding: utf-8 -*-
# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
"""
EBM-OphMAS single-case example
==============================
Runs the full diagnostic pipeline on a single case.

Preparation:
  1. Install dependencies: pip install -r requirements.txt
  2. Configure .env (copy .env.example to .env and fill in your LLM settings):
       OPENAI_URL / OPENAI_KEY / MODEL_NAME
  3. Prepare data files (format examples in data/examples/):
       case_repository.csv        case repository
       nodes.csv / relations.csv  knowledge graph export
     HPO ontology files can be fetched from public sources with scripts/download_hpo_data.py

运行 / Usage:
  python examples/run_single_case.py --text "患者基本信息如下：右眼视力下降1月，眼压升高。"
  python examples/run_single_case.py --text-file P_Memory/input_clinical_text.txt
"""
import argparse
import os
import sys

# 将仓库根目录加入模块搜索路径，使 `ebm_ophmas` 包可被导入。
# Add the repository root to sys.path so that the `ebm_ophmas` package can be imported.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="EBM-OphMAS single-case example")
    parser.add_argument("--text", help="clinical text passed directly as a string")
    parser.add_argument("--text-file", help="path to a clinical text file (takes precedence over --text)")
    parser.add_argument("--output-root", default=None, help="output root directory (created automatically by default)")
    args = parser.parse_args()

    # 1. 校验 .env 配置 / validate the .env configuration
    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO_ROOT, ".env"))
    if not os.getenv("OPENAI_KEY"):
        print("[ERROR] OPENAI_KEY is not set. Copy .env.example to .env and fill in the configuration.")
        sys.exit(1)

    # 2. 准备临床文本输入 / prepare the clinical text input
    if args.text_file:
        clinical_path = os.path.abspath(args.text_file)
        if not os.path.exists(clinical_path):
            print(f"[ERROR] clinical text file not found: {clinical_path}")
            sys.exit(1)
    elif args.text:
        clinical_path = os.path.join(REPO_ROOT, "P_Memory", "input_clinical_text.txt")
        os.makedirs(os.path.dirname(clinical_path), exist_ok=True)
        with open(clinical_path, "w", encoding="utf-8") as f:
            f.write(args.text)
    else:
        print("[ERROR] provide --text or --text-file to specify the clinical text.")
        sys.exit(1)

    # 3. 调用完整诊断链路 / run the full diagnostic pipeline
    from ebm_ophmas.A_Central_Host_Agent.Central_Host_Agent import run_central_host_pipeline

    result = run_central_host_pipeline(
        exclude_case_id=None,
        custom_output_root=args.output_root,
        force_input_clinical_path=clinical_path,
    )

    if result["success"]:
        print("\n[DONE] diagnosis completed")
        print(f"  output root     : {result['output_root']}")
        print(f"  disease list    : {result['final_disease_list_path']}")
        print(f"  report          : {result['report_path']}")
    else:
        print("\n[FAILED] the pipeline produced no result; see the log in the output directory.")
        sys.exit(1)


if __name__ == "__main__":
    main()
