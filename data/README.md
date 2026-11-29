# 数据说明 / Data notes

本目录仅包含**格式示例**，不含任何真实临床数据。
This directory contains **format examples only** and no real clinical data.

## 为什么只有示例 / Why examples only

- **病例库（case_repository.csv）**：包含真实患者病历文本，属于受保护的临床数据，不随代码公开。
  **Case repository (`case_repository.csv`)**: contains real patient records and is
  protected clinical data, therefore not released with the code.
- **知识图谱（nodes.csv / relations.csv）**：由内部知识整理构建，属内部数据，仅保留格式示例。
  **Knowledge graph (`nodes.csv` / `relations.csv`)**: built from internal knowledge
  resources; only the format example is kept here.
- 论文的 Data Availability 声明中将说明：真实病例库与知识图谱可依伦理与隐私政策在受控条件下向通讯作者申请。
  The manuscript's Data Availability statement explains that the real case repository and
  knowledge graph are available from the corresponding author under controlled conditions,
  subject to ethical and privacy policies.

## 示例文件格式 / Example file formats

| 文件 / File | 用途 / Purpose | 说明 / Notes |
|---|---|---|
| `case_repository.example.csv` | 病例库格式示例 / case-repository format example | 列 / columns：`case_id, original_text, hpo_ids, mapped_terms, disease, 入院诊断`；文本为虚构占位，仅演示清洗后格式 / synthetic placeholder text showing the cleaned layout |
| `kg_nodes.example.csv` | 知识图谱节点格式示例 / KG node format example | 列 / columns：`id:ID, name, :LABEL, description, hpo_id` |
| `kg_relations.example.csv` | 知识图谱关系格式示例 / KG relation format example | 列 / columns：`:TYPE, :START_ID, :END_ID, weight` |

## 使用示例 / Usage

运行时数据根目录默认即本目录 `data/`（对应 `Central_Host_Agent.py` 中的 `data_root`）；如需指向其他位置，设置环境变量 `EBM_DATA_ROOT`。
The runtime data root defaults to this `data/` directory (the `data_root` constant in
`Central_Host_Agent.py`); set the `EBM_DATA_ROOT` environment variable to point elsewhere.

将示例文件复制为实际文件名后，需替换为符合格式的真实/内部数据。
Copy an example file to the working filename, then replace its content with real or
internal data that follows the same layout.

```bash
copy data\examples\case_repository.example.csv data\case_repository.csv
```

**注意**：示例数据仅用于演示列结构与字段含义，禁止直接用于临床或研究结论。
**Note**: example data demonstrates column structure and field semantics only; it must
not be used for clinical decisions or research conclusions.
