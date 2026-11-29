# Data and Code Availability / 数据与代码可用性声明

> This statement is used both as a repository document and as the basis for the
> *Data Availability* and *Code availability* sections of the manuscript. All
> repository identifiers and DOIs below are placeholders (`TODO`) until the
> release is actually created; do not copy a placeholder into the manuscript
> without replacing it.
>
> 本声明同时作为仓库文档与论文 Data / Code availability 章节的底稿。文中所有仓库
> 链接与 DOI 均为占位符（`TODO`），正式发布前必须替换，切勿把占位符写入论文。

## Code availability / 代码可用性

The full source code of EBM-OphMAS (agent orchestration, retrieval tools,
differential-diagnosis module, prompt templates S1–S7, and knowledge-graph
construction scripts) is released under the Apache License 2.0 and is available at:

- Repository: https://github.com/Zhouyl0527/EBM-OphMAS
- Archived software release (with Zenodo DOI): https://doi.org/10.5281/zenodo.TODO  *(fill after first release)*

The code is supplied as a single generic version with no real patient data and
no model weights. The LLM core is invoked through any OpenAI-compatible endpoint
configured by the user.

## Data availability / 数据可用性

| Dataset / 数据集 | Access route / 获取方式 | Location / 位置 |
| --- | --- | --- |
| Source code & prompts | Public, open-source | GitHub repository + Zenodo archive (above) |
| HPO ontology & gene–phenotype annotations (`phenotype.hpoa`) | Public | Downloaded by `scripts/download_hpo_data.py` from the HPO project (https://hpo.jax.org); Orphanet annotations from Orphanet. |
| Format examples for the case repository and knowledge graph | Public, synthetic only | `data/examples/` (clearly fictional placeholders, not real data) |
| Real case repository (`case_repository.csv`) | **Controlled access** | Protected clinical data; available from the corresponding author upon reasonable request, subject to the host institution's ethics approval, data-use agreement, and privacy regulations. |
| Internal knowledge-graph export (`nodes.csv` / `relations.csv`) | **Controlled access** | Built from internal knowledge resources; available from the corresponding author under the same controlled-access conditions. |
| Fundus-image model (VisionUnite) | **Not redistributed** | The imaging experiment in the manuscript used the proprietary VisionUnite model, which is not part of this repository; its report was cleaned into morphological observations and merged through a separate interface. |

### Rationale for controlled access / 受控获取说明

The real case repository contains identifiable ophthalmic clinical records
collected under ethics approvals from multiple hospitals. Re-identification risk
and institutional policy prevent public deposition. Researchers seeking access
should contact the corresponding author with: (1) a research proposal,
(2) institutional ethics approval, and (3) a signed data-use agreement. Access is
provided on a controlled basis and does not include patient-identifiable fields
beyond what is necessary to reproduce the reported analyses.

真实病例库含多中心伦理审批下的可识别眼科临床记录，因再识别风险与机构政策
不公开。申请者需提供研究方案、机构伦理批件与数据使用协议，通讯作者在受控
条件下提供去标识化后的数据。

## What is NOT in this repository / 本仓库不包含的内容

- No real patient records, images, or reports.
- No internal knowledge-graph data.
- No live API keys or model weights.
- No hospital-internal hostnames, absolute paths, or credentials.

## FAIR metadata checklist / FAIR 元数据核对

- [x] **Findable**: repository URL + persistent Zenodo DOI after release.
- [x] **Accessible**: code retrievable over HTTPS under Apache-2.0.
- [x] **Interoperable**: Python 3.10+, CSV/JSON interfaces, documented env vars.
- [x] **Reusable**: license (Apache-2.0), citation block in README, provenance table above.
- [ ] DOI badge in README — replace `10.5281/zenodo.TODO` after the first Zenodo release.
- [ ] Corresponding-author email — replace `hanzk@hzcu.edu.cn`.
