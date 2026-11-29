# EBM-OphMAS

**循证医学眼科多智能体辅助诊断系统** — Evidence-Based Medicine Ophthalmic Multi-Agent System

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.TODO-lightgrey.svg)
[![CI](https://img.shields.io/badge/CI-pending-lightgrey.svg)](#)

> 仓库地址 / Repository: https://github.com/Zhouyl0527/EBM-OphMAS （发布时替换占位符 / replace placeholders at release）

EBM-OphMAS 面向眼科临床诊断：将结构化临床文本经
"HPO 表型标准化 → 多源证据检索（知识图谱 / 病例库 / 学术文献 / 网络）→ 循证推理
→ 自我反思回滚"的链路，输出带证据链的 Top-5 鉴别诊断建议。

EBM-OphMAS targets ophthalmic diagnosis. Structured clinical text is processed through
phenotype standardisation, multi-source evidence retrieval (knowledge graph / case
repository / literature / web), evidence-based reasoning and self-reflection rollback,
producing a Top-5 differential diagnosis with a traceable evidence chain.

> 本仓库为**开源前准备版本**：不含任何真实患者数据与内部知识图谱数据；LLM 核心由
> 使用者自备（任意 OpenAI 兼容接口）。
>
> This repository is a **pre-release preparation version**: it contains no real patient
> data and no internal knowledge-graph data. The LLM core is supplied by the user
> (any OpenAI-compatible endpoint).

## 与论文的对应关系 / Relation to the manuscript

| 论文 Code availability 承诺 / Manuscript commitment | 本仓库对应内容 / Repository location |
| --- | --- |
| Prompt templates / 提示词模板 | `prompts/`（S1–S7，与 Supplementary Information 编号一致 / S1–S7, numbered as in the Supplementary Information） |
| Agent orchestration code / 智能体编排代码 | `ebm_ophmas/`（中央主机、表型解析、知识工具、鉴别诊断 / central host, phenotype analysis, knowledge tools, differential diagnosis） |
| Knowledge-graph construction scripts / 知识图谱构建脚本 | `scripts/build_knowledge_graph.py`（Algorithm 3 检索表 + Algorithm 4 疾病打分）、`scripts/HPO_Table_Structuring.py`、`scripts/download_hpo_data.py` |

## 目录结构 / Repository layout

```
EBM-OphMAS/
├── ebm_ophmas/                      # 系统核心代码（单套通用版本，无基座变体）
│                                    # core system code, one generic version, no backbone variants
│   ├── A_Central_Host_Agent/        # 中央主机 Agent（主流程编排 + 自我反思）
│   │                                # central host agent (orchestration + self-reflection)
│   ├── P01_HPO_Analysis_Agent/      # HPO 表型解析 Agent / phenotype analysis agent
│   ├── P02_Knowledge_Tools/         # 知识工具（文献/病例/画像/网页检索）
│   │                                # knowledge tools (literature / case / profile / web)
│   ├── P03_OD_Diagnosis_Agent/      # 眼科鉴别诊断 Agent（含知识图谱疾病匹配）
│   │                                # differential diagnosis agent (with KG disease matching)
├── prompts/                         # 论文 Prompt S1–S7 模板 / prompt templates S1–S7
├── scripts/                         # 知识图谱构建 / HPO 数据工具
│                                    # knowledge-graph construction and HPO utilities
├── data/
│   ├── examples/                    # 病例库、知识图谱格式示例（虚构占位数据）
│   │                                # format examples for the case repository and KG (synthetic)
│   └── README.md                    # 数据说明 / data notes
├── examples/run_single_case.py      # 单病例运行示例 / single-case example
├── .env.example
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

## 快速开始 / Quick start

```bash
# 1. 安装依赖 / install dependencies
pip install -r requirements.txt

# 2. 配置 LLM（任意 OpenAI 兼容接口）/ configure the LLM (any OpenAI-compatible endpoint)
cp .env.example .env      # 编辑 OPENAI_URL / OPENAI_KEY / MODEL_NAME

# 3. 准备公开数据与内部数据 / prepare public and internal data
python scripts/download_hpo_data.py                      # HPO 本体注释（公开）/ public HPO annotations
python scripts/HPO_Table_Structuring.py                  # 生成 hpo_structured_table.csv
python scripts/build_knowledge_graph.py \
    --nodes data/nodes.csv --relations data/relations.csv \
    --out data/kg_tables                                # 图谱检索表（需自备图谱导出 / needs your own KG export）
                                                          # retrieval tables, requires a graph export

# 4. 运行单病例 / run a single case
python examples/run_single_case.py --text "患者基本信息如下：右眼视力下降1月，眼压升高。"
```

## 运行时数据目录约定 / Runtime data layout

模块统一以仓库内 `data/` 为数据根目录（默认值即该目录），可用环境变量 `EBM_DATA_ROOT` 覆盖。
All modules use the in-repository `data/` directory as the data root (this is the default);
override it with the `EBM_DATA_ROOT` environment variable.

| 文件 / File | 内容 / Content | 来源 / Source |
| --- | --- | --- |
| `hpo_structured_table.csv` | HPO 结构化表 / structured HPO table | `scripts/HPO_Table_Structuring.py` |
| `phenotype.hpoa` | HPO 基因-表型注释 / HPO gene-phenotype annotations | `scripts/download_hpo_data.py` |
| `case_repository.csv` | 病例库（格式见 `data/examples/`）/ case repository (format in `data/examples/`) | 使用者自备 / supplied by the user |
| `nodes.csv` / `relations.csv` | 知识图谱导出（格式见 `data/examples/`）/ KG export (format in `data/examples/`) | 使用者自备 / supplied by the user |

输入侧 / inputs：`P_Memory/input_clinical_text.txt`（`INPUT_CLINICAL_PATH`）。

## 系统工作流 / System workflow

```
临床文本（结构化） ──► P01 HPO 表型解析 ──► 标准化症状集
structured clinical text ──► P01 phenotype analysis ──► standardised phenotype set
                                              │
     ┌───────────────┬───────────────────────┤
     ▼               ▼                       ▼
 病例库检索     知识图谱疾病匹配         学术文献 / 网页检索
 case search   KG disease matching      literature / web search
 (P02_Case)   (P03_KG_MATCH)          (P02_Academic / Web)
     └───────────────┴───────────────────────┘
                 │ 证据汇集 / evidence aggregation
                 ▼
         P03 鉴别诊断（候选疾病 + 证据链）
         differential diagnosis (candidate diseases + evidence chain)
                 │
                 ▼
       A_Central_Host_Agent 自我反思（循证审查 / 回滚）
       self-reflection (evidence review / rollback)
                 │
                 ▼
       最终诊断建议 + 报告（含证据来源）
       final diagnosis + report with evidence sources
```

## 数据说明 / Data notes

- 本仓库**不含**真实患者数据与真实知识图谱。`data/examples/` 仅提供格式示例（虚构
  占位数据），用于说明列结构与字段含义。
  The repository contains **no** real patient data and **no** real knowledge graph.
  `data/examples/` only provides format examples with synthetic placeholder values.
- HPO 本体与 Orphanet 注释为公开数据，可用 `scripts/download_hpo_data.py` 获取。
  The HPO ontology and Orphanet annotations are public and can be fetched with
  `scripts/download_hpo_data.py`.
- 真实病例库与知识图谱属受保护数据，获取方式见论文 Data Availability。
  The real case repository and knowledge graph are protected; see the Data Availability
  statement of the manuscript.

## 引用 / Citation

本仓库对应论文正在投稿于 *npj Digital Medicine*（投稿中）。论文标题与作者信息将在
录用后补充。
The associated manuscript is under review at *npj Digital Medicine*. Title and author
information will be added upon acceptance.

## 许可证 / License

[Apache License 2.0](LICENSE)。

`data/examples/*.csv` 仅用于演示格式，禁止用于临床决策或形成研究结论。
The example CSVs are for format demonstration only and must not be used for clinical
decision-making or research conclusions.

## 引用 / Citation

论文录用后请按期刊正式引用格式引用；代码版本建议同时引用 Zenodo DOI（见 release）。
Please cite the manuscript upon acceptance; for the software version, also cite the
Zenodo DOI attached to the release. A placeholder BibTeX block:

```bibtex
@software{ebm_ophmas,
  author  = {TODO: author list},
  title   = {EBM-OphMAS: Evidence-Based Medicine Ophthalmic Multi-Agent System},
  year    = {2026},
  url     = {https://github.com/Zhouyl0527/EBM-OphMAS},
  doi     = {10.5281/zenodo.TODO}
}
```

## 联系方式 / Contact

- 问题与功能请求 / Issues & feature requests: https://github.com/Zhouyl0527/EBM-OphMAS/issues
- 联系邮箱 / Contact: hanzk@hzcu.edu.cn
- 数据（真实病例库 / 知识图谱）受控申请 / controlled data access: 见 [DATA_AND_CODE_AVAILABILITY.md](DATA_AND_CODE_AVAILABILITY.md)

## 致谢 / Acknowledgments

- HPO 本体（Human Phenotype Ontology）与 Orphanet 注释为公开数据。
- The HPO ontology and Orphanet annotations are public resources.
- 提示词模板中涉及的第三方大模型服务归其各自条款约束。
