# 提示词模板 / Prompt templates

本目录存放论文报告的提示词模板（Prompts S1–S7，Supplementary Information）。txt 文件为
与论文 SI 一致的参考副本；仓库运行时代码以内嵌的英文版提示词为准（见下表「运行时模块」），
两处内容一致，修改时需同步。
This directory holds the prompt templates reported in the manuscript (Prompts S1–S7,
Supplementary Information). The .txt files are reference copies kept in sync with the SI;
at runtime the released code uses the corresponding inline English prompts in the modules
listed below. The two copies are identical, so changes must be applied to both.

| 文件 / File | 在流程中的角色 / Role in the pipeline | 运行时模块 / Runtime module |
| --- | --- | --- |
| `S1_phenotype_extraction.txt` | 表型提取与中英标准化（Algorithm 1）/ phenotype extraction and Chinese-to-English standardisation (Algorithm 1) | `P01_HPO_Analysis_Agent/HPO_Analyzer.py` |
| `S2_patient_profile.txt` | 三维度患者画像（基本信息、临床特征、偏好约束）/ patient profile in three dimensions (basic info, clinical features, preference constraints) | `P02_Knowledge_Tools/P2_3_Patient_Profile_Extractor/Patient_Profile_Extractor.py` |
| `S3_candidate_generation.txt` | 五候选鉴别假设生成；回滚排除块仅在自我反思时注入 / five-candidate hypothesis generation; the rollback exclusion block is injected only during self-reflection | `P03_OD_Diagnosis_Agent/OD_Diagnostic.py` |
| `S4_differential_analysis.txt` | 知识图谱参考分驱动的逐候选鉴别分析 / KG-grounded differential analysis per candidate | `P03_OD_Diagnosis_Agent/OD_Diagnostic.py` |
| `S5_central_adjudication.txt` | 循证中心裁决、保留/排除判定与报告生成；含最大回滚兜底变体 / evidence-based adjudication, retain/exclude decision and report generation; includes the maximum-rollback fallback variant | `A_Central_Host_Agent/Self_Reflection.py` |
| `S6_baseline.txt` | 原生基座基线提示词（任务指令与 Top-5 输出结构与系统一致）/ native-backbone baseline prompt (same task instruction and Top-5 output structure as the system) | 原生基线（不在本仓库）/ native baselines (not part of this repository) |
| `S7_llm_judge.txt` | 独立 LLM-as-a-judge 评分提示词（盲评 + 共享评分标准）/ independent LLM-as-a-judge scoring prompt (blinded, shared rubric) | 评分流程（不在本仓库）/ judge harness (not part of this repository) |

## 说明 / Notes

- 提示词与论文一致，使用英文撰写；仓库代码运行时使用内嵌的同款英文版（S1–S5 已全部切换为英文）。
  The prompts are written in English, matching the manuscript, and the released code embeds
  these same English variants inline (S1–S5 have all been switched to English).
- 实际系统运行于中文临床文本，S1–S5 已显式包含翻译规则或中文输出约束。
  The deployed system operated on Chinese clinical text; prompts S1–S5 therefore state the
  translation rule or the Chinese-output requirement explicitly.
- 中文字面量属数据契约，代码与提示词中均不改写：报告章节标题（`## 一、患者基本信息` 等，下游解析依赖）、
  JSON 契约字段名、JSON 契约中的中文取值（`未知`、`无相关循证支持` 等）、知识图谱标签。
  Chinese literals are part of the data contract and are preserved in both code and prompts:
  report section headings (`## 一、患者基本信息` and the rest, which downstream parsing depends
  on), JSON contract field names, Chinese values inside those contracts (`未知`,
  `无相关循证支持`, and others), and knowledge-graph labels.
- S5 除论文模板外，运行时还追加 JSON 控制参数块（`excluded_disease_codes`、`retained_diseases_list`、
  `diagnosis_status`）与 11 条强制要求；模板节选见本目录文件，完整约束见 `Self_Reflection.py`。
  Beyond the manuscript template, S5 appends a JSON control block (`excluded_disease_codes`,
  `retained_diseases_list`, `diagnosis_status`) plus eleven hard requirements at runtime; this
  directory holds the template excerpt, while the full constraint set lives in `Self_Reflection.py`.
- 占位符命名沿用论文记号；代码中的对应字符串常量按语义命名（例如裁决提示词构建
  `input_clinical_context`、`patient_profile_context`）。
  Placeholder names follow the manuscript's notation. In code, the corresponding string
  constants are named after their semantic role (for example the adjudication prompt builds
  `input_clinical_context` and `patient_profile_context`).
- S6 复现基线输出契约，使原生运行与框架封装运行共享同一 Top-5 结构，这是配对 McNemar 比较成立的前提。
  Prompt S6 reproduces the baseline output contract so that native and framework-wrapped
  runs share an identical Top-5 structure, which is what makes the paired McNemar
  comparison valid.
- S7 的评分标准即医生评审组与 LLM 评分器共用的评分标准（Supplementary Table "Shared rating rubric"）。
  Prompt S7's rubric is the shared rubric used by both the physician panel and the LLM
  judge (Supplementary Table "Shared rating rubric").
