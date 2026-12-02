# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
import json
import re
import os
import sys

# 允许以脚本方式直接运行本文件：此时包路径不可用，需先把仓库根加入 sys.path
# Allows direct execution of this file; the repository root is added to sys.path first.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from ebm_ophmas.P02_Knowledge_Tools.P2_3_Patient_Profile_Extractor.Patient_Profile_Extractor import PatientProfileExtractor
from dotenv import load_dotenv

# 统一加载环境变量（模块独立加载，确保单独运行也正常）
# Environment variables are loaded here so the module also works when run standalone.
load_dotenv()
api_key = os.getenv("OPENAI_KEY")
base_url = os.getenv("OPENAI_URL")
model_name = os.getenv("MODEL_NAME")

# 环境变量控制：如果是并行模式，静默所有 print
# In parallel mode every print is suppressed.
SILENT_MODE = os.getenv("BATCH_PARALLEL_MODE", "false").lower() == "true"


def _print_if_not_silent(msg):
    if not SILENT_MODE:
        print(msg)


def ophthalmology_differential_diagnosis(
        llm_api_key: str = "",
        base_url: str = "",
        model_name: str = "",
        temperature: float = 0.1,
        input_files: dict = None,
        return_full_response: bool = True,
        rollback_depth: int = 0,
        max_rollback_depth: int = 2
) -> dict or None:
    # 优先级：传入参数 > 环境变量（兼容中央主机统一传参）
    # Explicit arguments take precedence over the environment (the central host passes them).
    used_api_key = llm_api_key or api_key
    used_base_url = base_url or os.getenv("OPENAI_URL")
    used_model = model_name or os.getenv("MODEL_NAME")

    # 环境变量验证 / validate the configuration
    if not all([used_api_key, used_base_url, used_model]):
        raise ValueError("missing API configuration; check OPENAI_KEY, OPENAI_URL and MODEL_NAME in .env")

    default_input_files = {
        "input_clinical": "patient_clinical_info.txt",
        "top_k_diagnosis": "final_diagnosis_result.json",
        "similar_cases": "similar_cases_result.json",
        "knowledge_base": "knowledge_retrieval_result.json",
        "patient_profile": "patient_profile.json"
    }
    used_input_files = default_input_files if input_files is None else {**default_input_files, **input_files}

    def _load_txt_file(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
            return content if content else "无患者临床信息记录"
        except Exception as e:
            return "无有效患者临床信息"

    def _load_json_file(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return {}

    def _load_context_data():
        clinical_text = _load_txt_file(used_input_files.get("input_clinical"))
        top_k = _load_json_file(used_input_files.get("top_k_diagnosis"))
        similar = _load_json_file(used_input_files.get("similar_cases"))
        knowledge = _load_json_file(used_input_files.get("knowledge_base"))
        profile_extractor = PatientProfileExtractor(api_key=used_api_key, model_name=used_model)
        patient_profile = profile_extractor.load_profile(used_input_files.get("patient_profile"))
        return clinical_text, top_k, similar, knowledge, patient_profile, profile_extractor

    def _index_and_format_literature(knowledge_data, candidate_diseases):
        global_literature_map = {}
        disease_literature_map = {}
        if candidate_diseases:
            for d in candidate_diseases:
                names = set()
                for f in ['disease_name', 'disease_name_cn', 'name', 'chinese_name', 'name_cn', 'english_name']:
                    val = d.get(f)
                    if val and isinstance(val, str):
                        names.add(val.strip())
                refs = []
                for name in names:
                    if name in disease_literature_map:
                        refs = disease_literature_map[name]
                        break
                for name in names:
                    disease_literature_map[name] = refs

        current_index = 1
        grade_summary = ""

        if not knowledge_data or "literature_data" not in knowledge_data:
            return disease_literature_map, global_literature_map, "无循证文献数据", grade_summary

        literature_list = knowledge_data.get("literature_data", [])
        grade_distribution = {"高": 0, "中": 0, "低": 0, "极低": 0, "临床指南/专家共识": 0}

        for disease_item in literature_list:
            disease_name = disease_item.get("disease", "")
            lit_list = disease_item.get("papers", [])
            for doc in lit_list:
                doc_doi = str(doc.get('doi', '')).strip()
                doc_title = str(doc.get('title', '未知标题')).strip()
                duplicate_flag = False

                for exist_idx, exist_doc in global_literature_map.items():
                    if (doc_doi and exist_doc.get('doi') == doc_doi) or (doc_title == exist_doc.get('title')):
                        if disease_name in disease_literature_map:
                            disease_literature_map[disease_name].append(exist_idx)
                        duplicate_flag = True
                        break
                if duplicate_flag:
                    continue

                authors_raw = doc.get('authors', [])
                doc_authors = ", ".join(authors_raw) if isinstance(authors_raw, list) and authors_raw else "未知作者"
                raw_url = doc.get('url')
                doc_url = f"https://doi.org/{doc_doi}" if (raw_url is None or str(raw_url).strip() in ["", "null",
                                                                                                       "None"]) and doc_doi else str(
                    raw_url).strip()
                doc_journal = str(doc.get('journal', '未知期刊')).strip()
                doc_year = str(doc.get('year', '未知年份')).strip()[:4]
                doc_abstract = str(doc.get('abstract', '无摘要')).strip()
                grade_level = doc.get('grade_level', '未知')
                grade_weight = doc.get('grade_weight', 0.1)
                grade_reason = doc.get('grade_reason', '无分级依据')
                study_type = doc.get('study_type', '未知')
                sample_size = doc.get('sample_size', 0)
                is_guideline = doc.get('is_guideline', False)

                if grade_level in grade_distribution:
                    grade_distribution[grade_level] += 1

                global_literature_map[current_index] = {
                    'index': current_index,
                    'title': doc_title,
                    'authors': doc_authors,
                    'journal': doc_journal,
                    'year': doc_year,
                    'doi': doc_doi,
                    'url': doc_url,
                    'abstract': doc_abstract,
                    'grade_level': grade_level,
                    'grade_weight': grade_weight,
                    'grade_reason': grade_reason,
                    'study_type': study_type,
                    'sample_size': sample_size,
                    'is_guideline': is_guideline
                }
                if disease_name in disease_literature_map:
                    disease_literature_map[disease_name].append(current_index)
                current_index += 1

        prompt_literature_str = "### Evidence-reference index (reasoning only; never write it into the report body)\n"
        prompt_literature_str += ("[GRADE rule] Clinical guidelines / expert consensus carry the highest priority as a diagnostic basis; "
                                  "high and moderate evidence are core diagnostic support, low evidence is supplementary only, and very low "
                                  "evidence must never serve as core support. When evidence conflicts the priority order is: clinical "
                                  "guideline > high > moderate > low > very low.\n")
        for idx, doc in global_literature_map.items():
            prompt_literature_str += (f"[{idx}] {doc['title']}, authors: {doc['authors']}, journal: {doc['journal']}, "
                                      f"year: {doc['year']}, study type: {doc['study_type']}, GRADE: {doc['grade_level']}\n")
        if not global_literature_map:
            prompt_literature_str = "no evidence records"

        grade_summary = f"本次诊断共纳入{len(global_literature_map)}篇循证文献，GRADE等级分布：临床指南/专家共识{grade_distribution['临床指南/专家共识']}篇，高等级{grade_distribution['高']}篇，中等级{grade_distribution['中']}篇，低等级{grade_distribution['低']}篇，极低等级{grade_distribution['极低']}篇"
        return disease_literature_map, global_literature_map, prompt_literature_str, grade_summary

    def _format_similar_cases(similar_cases_data):
        global_case_map = {}
        full_case_list = []
        prompt_case_str = "no similar clinical case"
        case_index = 1
        if not similar_cases_data or "top_results" not in similar_cases_data:
            return prompt_case_str, global_case_map, full_case_list

        # 强制按相似度降序排列 / force descending similarity order
        sorted_cases = sorted(similar_cases_data["top_results"], key=lambda x: float(x.get('similarity_score', 0.0)),
                              reverse=True)[:5]
        if not sorted_cases:
            return prompt_case_str, global_case_map, full_case_list

        diagnosis_pattern = re.compile(
            r'(眼部[:：]|眼部检查[:：]|入院查体[:：]|入院情况[:：])(.*?)(?=。|；|眼压|辅助检查|诊疗经过|诊治经过|出院情况)',
            re.S)
        treatment_pattern = re.compile(r'(诊疗经过[:：]|诊治经过[:：])(.*?)(?=。|办理出院|出院情况|$)', re.S)

        prompt_case_str = "### Similar-case reference index (reasoning only; never write it into the report body)\n"
        for case in sorted_cases:
            case_id = f"Case{case_index}"
            similarity = round(float(case.get('similarity_score', 0.0)), 2)
            matched_hpo = case.get('matched_hpo_list', [])
            original_text = str(case.get('original_text', '无病例原文')).strip()
            case_unique_id = str(case.get('case_id', '未知ID')).strip()

            doctor_diagnosis = str(case.get('disease', '未知确诊疾病')).strip()
            admission_diagnosis = str(case.get('入院诊断', '未知入院诊断')).strip()
            diagnosis_content = f"医生确诊疾病：{doctor_diagnosis}；入院诊断：{admission_diagnosis}"

            diagnosis_match = diagnosis_pattern.search(original_text)
            if diagnosis_match:
                eye_check_content = diagnosis_match.group(2).strip()
                if eye_check_content:
                    diagnosis_content += f"；眼部查体：{eye_check_content[:200]}"

            treatment_content = "未提取到明确治疗方案"
            treatment_match = treatment_pattern.search(original_text)
            if treatment_match:
                treatment_extract = treatment_match.group(2).strip()
                if treatment_extract and len(treatment_extract) > 5:
                    treatment_content = treatment_extract

            case_info = {
                'case_id': case_id,
                'original_case_id': case_unique_id,
                'similarity_score': similarity,
                'matched_hpo': ", ".join(matched_hpo) if matched_hpo else "无匹配HPO",
                'diagnosis_content': diagnosis_content,
                'treatment_content': treatment_content,
                'original_text': original_text
            }
            global_case_map[case_id] = case_info
            full_case_list.append(case_info)
            prompt_case_str += (f"{case_id} (similarity {similarity}): matched HPO: "
                                f"{', '.join(matched_hpo) if matched_hpo else 'none'}; core diagnosis: {diagnosis_content[:150]}...\n")
            case_index += 1
        return prompt_case_str, global_case_map, full_case_list

    def _generate_standard_reference_section(full_response, global_literature_map):
        cited_literature_ids = re.findall(r'\[(\d+)\]', full_response)
        cited_literature_ids = [
            int(idx) for idx in cited_literature_ids
            if idx.isdigit() and int(idx) in global_literature_map
        ]

        old_to_new_id_map = {}
        new_id_counter = 1
        main_content_reindexed = full_response

        for old_id in cited_literature_ids:
            if old_id not in old_to_new_id_map:
                old_to_new_id_map[old_id] = new_id_counter
                new_id_counter += 1

        for old_id in sorted(old_to_new_id_map.keys(), reverse=True):
            new_id = old_to_new_id_map[old_id]
            main_content_reindexed = re.sub(rf'\[{old_id}\]', f'[{new_id}]', main_content_reindexed)

        reference_section = "## 四、参考文献\n\n"
        if not old_to_new_id_map:
            reference_section += "无引用的循证文献\n\n"
        else:
            for old_id, new_id in sorted(old_to_new_id_map.items(), key=lambda x: x[1]):
                doc = global_literature_map[old_id]
                reference_line = f"[{new_id}] {doc['authors']}. {doc['title']}[J]. {doc['journal']}, {doc['year']}. GRADE证据等级：{doc['grade_level']}"
                if doc['url'] and doc['url'] != "无可用链接":
                    reference_line += f"\n可访问链接：{doc['url']}"
                reference_section += reference_line + "\n\n"

        return main_content_reindexed, reference_section

    def _generate_full_case_section(full_case_list):
        case_section = "## 五、相似病例列表（完整）\n\n"
        if not full_case_list:
            case_section += "无相似临床病例数据\n\n"
        else:
            for case in full_case_list:
                case_line = (
                    f"### {case['case_id']}\n"
                    f"- 原始病例ID：{case['original_case_id']}\n"
                    f"- 相似度得分：{case['similarity_score']}\n"
                    f"- 匹配HPO表型：{case['matched_hpo']}\n"
                    f"- 核心诊断信息：{case['diagnosis_content']}\n"
                    f"- 治疗方案：{case['treatment_content']}\n"
                    f"- 病例完整原文：{case['original_text']}\n"
                )
                case_section += case_line + "\n---\n\n"
        return case_section

    def _format_inputs(clinical_text, top_k, similar, knowledge, patient_profile, profile_extractor):
        candidate_diseases = top_k.get("match_result", []) if top_k else []

        if not candidate_diseases:
            candidate_diseases = top_k.get("top_n_diagnosis_list", []) if top_k else []

        # 候选疾病排序：优先 rank，其次 match_score/total_score 降序
        # Candidate ordering: by rank first, then by descending score.
        def sort_key(item):
            r = item.get('rank', 999)
            # 如果 rank 是字符串或无效，设为很大的数放后面
            # A non-numeric rank is pushed to the end.
            if not isinstance(r, int) and not str(r).isdigit():
                r = 999
            score = float(item.get('match_score', item.get('total_score', 0.0)))
            # 排序逻辑：先按 rank 升序 (1, 2, 3...)，rank 相同则按分数降序
            # Ascending rank, then descending score for equal ranks.
            return (int(r), -score)

        try:
            candidate_diseases = sorted(candidate_diseases, key=sort_key)
        except Exception:
            pass  # 如果排序失败，保持原样 / keep the original order when sorting fails

        disease_lit_map, global_lit_map, prompt_lit_str, grade_summary = _index_and_format_literature(knowledge,
                                                                                                      candidate_diseases)
        prompt_case_str, global_case_map, full_case_list = _format_similar_cases(similar)
        formatted_patient_profile = profile_extractor.format_profile_for_prompt(patient_profile)
        diff_context_str = ""

        # 确保遍历顺序是排序后的，且显式指定 rank 为 1, 2, 3...
        # Iterate the sorted list and re-number the ranks from 1.
        for idx, item in enumerate(candidate_diseases, 1):
            # 强制将当前的 idx 作为 rank，确保提示词里的顺序与列表一致
            # The current index becomes the rank so the prompt order matches the list.
            display_rank = idx

            d_name_cn = item.get('disease_name_cn',
                                 item.get('chinese_name',
                                          item.get('name_cn',
                                                   item.get('name', '未知疾病'))))

            d_name_en = item.get('disease_name_en',
                                 item.get('english_name',
                                          item.get('name_en', '')))

            target_hpo_code = item.get('disease_hpo_id',
                                       item.get('hop',
                                                item.get('hpo_id', '')))
            display_hpo_str = "未匹配到标准hpo编码"

            if target_hpo_code and isinstance(target_hpo_code, str):
                target_hpo_code = target_hpo_code.strip()
                if target_hpo_code and not target_hpo_code.startswith("DISEASE_"):
                    display_hpo_str = target_hpo_code

            title_parts = [d_name_cn]
            suffix_content = ""
            if d_name_en:
                suffix_content = f"{d_name_en} {display_hpo_str}"
            else:
                suffix_content = f"{display_hpo_str}"

            full_title = f"{d_name_cn} ({suffix_content})"

            d_code = item.get('disease_id', item.get('disease_code', item.get('hpo_id', '无编码')))

            ai_reason = item.get('llm_analysis_result', {}).get('support_evidence',
                                                                item.get('llm_analysis_result', {}).get(
                                                                    'diagnosis_reason', '无分析结果'))

            hpo_info = item.get('hpo_matching_info', {})
            matched_hpo = hpo_info.get('matching_hpo_list',
                                       hpo_info.get('matched_hpo_list',
                                                    item.get('matched_hpo_list', [])))

            lit_idx_list = disease_lit_map.get(d_name_cn, disease_lit_map.get(d_name_en, []))
            lit_desc = f"citable literature indices: {lit_idx_list}" if lit_idx_list else "no directly related evidence"

            diff_context_str += f"""
    ### Candidate {display_rank}: {full_title}
    - Matched patient HPO phenotypes: {', '.join(matched_hpo) if matched_hpo else 'none'}
    - Preliminary diagnostic basis: {ai_reason}
    - {lit_desc}
    ---
    """
        diff_context_str = diff_context_str if diff_context_str else "no valid candidate data"
        return diff_context_str, prompt_lit_str, prompt_case_str, clinical_text, global_lit_map, global_case_map, candidate_diseases, full_case_list, formatted_patient_profile, grade_summary

    try:
        _print_if_not_silent("\n [self-reflection] loading data and the patient profile...")
        clinical_text, top_k_data, similar_cases_data, knowledge_data, patient_profile, profile_extractor = _load_context_data()

        # 尝试多种字段路径加载候选疾病 / tolerate several field names for the candidate list
        candidate_diseases = top_k_data.get("match_result", [])
        if not candidate_diseases:
            candidate_diseases = top_k_data.get("top_n_diagnosis_list", [])

        _print_if_not_silent(
            f"[loaded] clinical text length: {len(clinical_text)}, candidates: {len(candidate_diseases)}")

        diff_context, prompt_lit_str, prompt_case_str, patient_info, global_lit_map, global_case_map, sorted_candidate_diseases, full_case_list, formatted_patient_profile, grade_summary = _format_inputs(
            clinical_text, top_k_data, similar_cases_data, knowledge_data, patient_profile,
            profile_extractor
        )

        # 使用排序后的列表 / use the sorted candidate list
        candidate_diseases = sorted_candidate_diseases
        total_candidate_count = len(candidate_diseases)

        # ========== 提示词：论文 Prompt S5 英文版 + JSON 控制参数块 ==========
        # 报告正文与章节标题仍为中文（下游解析依赖这些固定标题），Prompt 中已明确约束
        # English variant of Prompt S5 (see prompts/S5_central_adjudication.txt) with the JSON control
        # block appended. The report body and section headings stay Chinese because downstream
        # parsing depends on those fixed headings; the prompt states this explicitly.
        if rollback_depth >= max_rollback_depth:
            final_prompt = """
# Ophthalmic differential-diagnosis report (maximum rollback depth reached; this round is the LLM fallback diagnosis)

## Output contract (mandatory, read before writing)

Write the whole report body in Simplified Chinese. The section headings must be exactly the Chinese strings listed below, in this order; do not rename, merge, reorder, add or remove any section:

- Title line: # 眼科疾病鉴别诊断报告（已达最大回滚深度，本次为LLM兜底诊断结果）
- Section 1: ## 一、患者基本信息
- Section 2: ## 二、LLM疾病诊断分析
- Section 3: ## 三、最终诊断结论与临床建议
- Reference block: 【引用参考索引（仅用于推理，禁止写入上述正文）】 (reasoning only; never copied into the three report sections)

## Section 1 content (患者基本信息)

1. Clinical history and symptoms: {input_clinical_context}
2. Patient profile: {patient_profile_context}

## Section 2 content (LLM疾病诊断分析)

Using the patient's clinical history, symptoms, phenotypes and profile, and citing ONLY the literature indices [n] from the evidence-reference table below and the case indices [CaseX] from the similar-case table below, propose 3-5 most-likely blinding eye diseases ranked by likelihood. Each disease must state:

1. Disease name and its standard code;
2. Diagnostic basis (literature citations as [1][2], preferring GRADE high / moderate / ungraded evidence; case citations as [Case1][Case2]; if there is no citation, state 「无相关循证支持」);
3. Key differential points.

## Section 3 content (最终诊断结论与临床建议)

1. Final diagnosis ranked by confidence;
2. Recommended next-step examination plan (must incorporate the patient profile);
3. Clinical management and treatment recommendations (must incorporate the patient profile and be individualised to age, comorbidities, treatment intention and economic situation).

## Reference indices (reasoning only; never written into the report body)

{general_knowledge_context}
{similar_cases_context}

## Hard requirements (mandatory)

1. The patient may have several co-existing diseases from the candidate list, so several may be retained; when two retained diagnoses contradict each other (for example open-angle and angle-closure glaucoma in the same eye), keep the higher-ranked candidate.
2. Broader category diagnoses are acceptable (e.g. 「青光眼」 instead of 「左眼闭角型青光眼」, 「白内障」 instead of 「并发性白内障」) when the candidate list itself uses the broader category; in Section 3 the left / right / bilateral designation may be refined using available information.
3. In Section 3, do not merge distinct diseases into one item; the same disease in both eyes may be a single item (e.g. 「双眼慢性闭角型青光眼」), whereas different diseases or co-existing diseases must be separate items.
4. Cite only the literature and cases supplied below; never fabricate any literature, case or citation index.
5. Follow the fixed three-section structure above exactly; do not add, remove, reorder or rename sections.
6. If every candidate is excluded, state 「所有候选疾病均被排除」 on the first line of Section 3.
7. Never copy the reference-index content into the three report sections.
8. 【绝对禁止】 In Section 1, never use 「内容同题干」「略」「详见题干」 or any other elision; reproduce the supplied clinical history and symptoms verbatim and in full.
9. Evidence priority: clinical guideline / expert consensus > GRADE high > moderate > low > very low; when evidence conflicts, the higher-priority evidence prevails.
10. The clinical recommendations must incorporate the patient profile in at least three explicit places; generic template wording is forbidden.
11. Follow Markdown formatting with consistent heading levels; no disorder or broken formatting.

---
## Output format requirement (control block)

At the very end of your reply, on a new line, output exactly this JSON control block (do not wrap it in a Markdown code block):
{{
  "excluded_disease_codes": ["HP:0000001"],
  "retained_diseases_list": [
    {{
      "rank": 1,
      "disease_name_cn": "具体眼科疾病名1",
      "disease_name_en": "Specific Ophthalmic Disease",
      "hpo_id": "HP:0000001"
    }}
  ],
  "diagnosis_status": 1
}}
Field notes:
- "excluded_disease_codes": HPO codes of the diseases you explicitly excluded; an empty array [] when none.
- "retained_diseases_list": the diseases retained in Section 3, ranked by confidence, each with rank, disease_name_cn (the full Chinese name as written in Section 3, including left / right / bilateral wording), disease_name_en (the full English name) and hpo_id (the disease code, empty when not supplied).
- "diagnosis_status": integer; 1 means the diagnosis ends (diseases retained), 0 means a rollback is needed (all candidates excluded). The maximum rollback depth has been reached, so this round must be 1 and retained_diseases_list must not be empty.
"""
        else:
            final_prompt = """
# Ophthalmic differential-diagnosis report

## Output contract (mandatory, read before writing)

Write the whole report body in Simplified Chinese. The section headings must be exactly the Chinese strings listed below, in this order; do not rename, merge, reorder, add or remove any section:

- Title line: # 眼科疾病鉴别诊断报告
- Section 1: ## 一、患者基本信息
- Section 2: ## 二、候选疾病逐一鉴别诊断
- Section 3: ## 三、最终诊断结论与临床建议
- Reference block: 【引用参考索引（仅用于推理，禁止写入上述正文）】 (reasoning only; never copied into the three report sections)

## Section 1 content (患者基本信息)

1. Clinical history and symptoms: {input_clinical_context}
2. Patient profile: {patient_profile_context}

## Section 2 content (候选疾病逐一鉴别诊断)

{differential_diagnosis_context}

For each candidate disease, using the patient's clinical history and symptoms and citing ONLY the reference indices supplied below, you must complete:

1. Evidence supporting the diagnosis (literature citations as [1][2], preferring GRADE high / moderate / ungraded evidence; case citations as [Case1][Case2]; if there is no citation, state 「无相关循证支持」);
2. Evidence for exclusion or against the diagnosis (cite likewise; if none, state 「无相关循证支持」);
3. An explicit conclusion: retain or exclude; if excluded, record the disease's **HP code**.

## Section 3 content (最终诊断结论与临床建议)

1. Final retained diagnosis queue ranked by confidence;
2. Core differential-diagnosis reasoning;
3. Recommended next-step examination plan (must incorporate the patient profile);
4. Clinical management and treatment recommendations (must incorporate the patient profile and be individualised to age, comorbidities, treatment intention and economic situation).

## Reference indices (reasoning only; never written into the report body)

{general_knowledge_context}
{similar_cases_context}

## Hard requirements (mandatory)

1. The patient may have several co-existing diseases from the candidate list (never invent a disease outside the candidate list), so several may be retained; when two retained diagnoses contradict each other (for example open-angle and angle-closure glaucoma in the same eye), keep the higher-ranked candidate.
2. When the candidate list does not contain both a broad category and its subtype, broader category diagnoses are acceptable (e.g. 「青光眼」 instead of 「左眼闭角型青光眼」, 「白内障」 instead of 「并发性白内障」); in Section 3 the left / right / bilateral designation may be refined on the retained candidates using available information.
3. In Section 3, do not merge distinct diseases into one item; the same disease in both eyes may be a single item (e.g. 「双眼慢性闭角型青光眼」), whereas different diseases, or co-existing diseases that were retained from the candidate list, must be separate items.
4. Cite only the literature and cases supplied below; never fabricate any literature, case or citation index.
5. Follow the fixed three-section structure above exactly; do not add, remove, reorder or rename sections.
6. If every candidate is excluded, state 「所有候选疾病均被排除」 on the first line of Section 3.
7. Never copy the reference-index content into the three report sections.
8. 【绝对禁止】 In Section 1, never use 「内容同题干」「略」「详见题干」 or any other elision; reproduce the supplied clinical history and symptoms verbatim and in full.
9. Evidence priority: clinical guideline / expert consensus > GRADE high > moderate > low > very low; when evidence conflicts, the higher-priority evidence prevails.
10. The clinical recommendations must incorporate the patient profile in at least three explicit places; generic template wording is forbidden.
11. Follow Markdown formatting with consistent heading levels; no disorder or broken formatting.

---
## Output format requirement (control block)

At the very end of your reply, on a new line, output exactly this JSON control block (do not wrap it in a Markdown code block):
{{
  "excluded_disease_codes": ["HP:0000001", "HP:0000002"],
  "retained_diseases_list": [
    {{
      "rank": 1,
      "disease_name_cn": "具体眼科疾病名1",
      "disease_name_en": "Specific Ophthalmic Disease",
      "hpo_id": "HP:0000001"
    }},
    {{
      "rank": 2,
      "disease_name_cn": "具体眼科疾病名2",
      "disease_name_en": "Specific Ophthalmic Disease 2",
      "hpo_id": "HP:0000002"
    }}
  ],
  "diagnosis_status": 1
}}
Field notes:
- "excluded_disease_codes": HPO codes of the diseases you explicitly excluded; an empty array [] when none.
- "retained_diseases_list": the diseases retained in Section 3, ranked by confidence, each with rank, disease_name_cn (the full Chinese name as written in Section 3, including left / right / bilateral wording), disease_name_en (the full English name) and hpo_id (the disease code, empty when not supplied).
- "diagnosis_status": integer; **1** means the diagnosis ends (diseases retained and retained_diseases_list non-empty), **0** means a rollback is needed (all candidates excluded and retained_diseases_list empty).
"""
        # ========== 提示词定义结束 / end of the prompt definition ==========

        llm = ChatOpenAI(
            api_key=used_api_key,
            base_url=used_base_url,
            model_name=used_model,
            temperature=temperature,
            streaming=False,
        )
        prompt = ChatPromptTemplate.from_template(final_prompt)
        chain = prompt | llm | StrOutputParser()
        _print_if_not_silent(f"[self-reflection] adjudication round {rollback_depth}\n" + "=" * 60)
        raw_response = chain.invoke({
            "input_clinical_context": patient_info,
            "patient_profile_context": formatted_patient_profile,
            "general_knowledge_context": prompt_lit_str,
            "similar_cases_context": prompt_case_str,
            "differential_diagnosis_context": diff_context
        })
        _print_if_not_silent("\n" + "=" * 60)

        # ========== 控制参数解析：优先从响应中提取 JSON ==========
        # Control-parameter parsing: the trailing JSON block is located first.
        excluded_codes = []
        is_all_excluded = False
        retained_diseases_data = []
        json_str = ""
        control_json = {}

        try:
            # 正则精准提取最后一个完整 JSON，自动过滤所有多余字符（根治 Extra data）
            # Extract the last complete JSON object so stray trailing text is discarded.
            json_pattern = re.compile(r'\{[\s\S]*\}', re.DOTALL)
            match = json_pattern.search(raw_response)
            if match:
                # 提取纯 JSON 并清洗 / keep only the JSON text
                json_str = match.group(0).strip()
                control_json = json.loads(json_str)

                # 提取排除的疾病编码 / excluded disease codes
                if "excluded_disease_codes" in control_json:
                    codes = control_json["excluded_disease_codes"]
                    excluded_codes = [str(c).strip() for c in codes if
                                      isinstance(c, str) and c.strip().startswith("HP:")]

                # 提取保留疾病列表 / retained disease list
                if "retained_diseases_list" in control_json and isinstance(control_json["retained_diseases_list"],
                                                                           list):
                    retained_diseases_data = control_json["retained_diseases_list"]
                    _print_if_not_silent(f"[self-reflection] retained disease list parsed: {len(retained_diseases_data)} item(s)")

                # 提取诊断状态 / diagnosis status
                status = control_json.get("diagnosis_status", 1)
                is_all_excluded = (status == 0)

                # 强制校验：有保留疾病则禁止回滚
                # Guard: a non-empty retained list forbids a rollback.
                if retained_diseases_data:
                    is_all_excluded = False

        except Exception as e:
            _print_if_not_silent(f"[self-reflection] failed to parse the JSON control block: {str(e)}")
            # 兜底逻辑：从候选疾病生成列表 / fallback: rebuild the list from the candidates
            if candidate_diseases:
                for item in candidate_diseases[:2]:
                    retained_diseases_data.append({
                        "rank": len(retained_diseases_data) + 1,
                        "disease_name_cn": item.get('disease_name_cn', '未知疾病'),
                        "disease_name_en": item.get('disease_name_en', 'Unknown Disease'),
                        "hpo_id": item.get('hpo_id', item.get('hop', ''))
                    })

                # ========== 兜底：正文保留疾病提取（兼容不同基座输出风格）==========
        # 当控制 JSON 中 retained_diseases_list 为空，但报告正文已明确写出保留疾病时，
        # 从正文提取（优先于候选疾病兜底，语义更贴合模型真实裁决）
        # Fallback: when the control list is empty but the report body already states the
        # retained diseases, extract them from the body; this follows the model's own verdict
        # more closely than rebuilding the list from the candidates.
        if not retained_diseases_data and raw_response:
            body_extracted = []
            # 匹配正文中的条目：1. **疾病中文名（English Name）** – HP:xxxxxxx
            # Match list items of the form "1. **Name (English)** - HP:xxxxxxx".
            item_pattern = re.compile(
                r'^\s*\d+[\.、]\s*\*\*(.+?)\*\*\s*(?:[–—\-]\s*)?(?:HP[:：]\s*)?(HP:\d+)',
                re.MULTILINE
            )
            for m in item_pattern.finditer(raw_response):
                name_part = m.group(1).strip()
                hpo_id = m.group(2).strip().upper()
                # 拆分中文名与英文名：形如 "中文名（English Name）"
                # Split "Chinese name（English name）" into its two parts.
                cn_en_match = re.match(r'^(.+?)[（(](.+?)[）)]$', name_part)
                if cn_en_match:
                    name_cn = cn_en_match.group(1).strip()
                    name_en = cn_en_match.group(2).strip()
                else:
                    name_cn = name_part
                    name_en = name_part
                body_extracted.append({
                    "rank": len(body_extracted) + 1,
                    "disease_name_cn": name_cn,
                    "disease_name_en": name_en,
                    "hpo_id": hpo_id
                })
            if body_extracted:
                retained_diseases_data = body_extracted
                is_all_excluded = False
                _print_if_not_silent(
                    f"[self-reflection] control JSON list empty; {len(body_extracted)} retained disease(s) recovered from the report body")

        # 最终轮强制兜底（保证流程不中断）
        # Final-round guard so that the pipeline always terminates.
        if rollback_depth >= max_rollback_depth:
            is_all_excluded = False
            if not retained_diseases_data and candidate_diseases:
                backup_disease = candidate_diseases[0]
                retained_diseases_data.append({
                    "rank": 1,
                    "disease_name_cn": backup_disease.get('disease_name_cn', '眼科疾病'),
                    "disease_name_en": backup_disease.get('disease_name_en', 'Ophthalmic Disease'),
                    "hpo_id": backup_disease.get('hpo_id', 'HP:0000478')
                })

        # 清理报告正文：删除 JSON 片段
        # Strip the JSON control block from the report body.
        main_content = raw_response
        if json_str:
            main_content = main_content.replace(json_str, "").strip()

        main_content = re.sub(r'---\n【引用参考索引.*?---', '', main_content, flags=re.DOTALL)
        # 移除提示词中残留的【排除编码】行 / drop the residual excluded-code line
        main_content = re.sub(r'【排除编码】:[^\n]*', '', main_content).strip()

        main_content_reindexed, reference_section = _generate_standard_reference_section(main_content, global_lit_map)

        # 这部分保持原样，用于美化报告标题 / keep as is; only the section headings are normalised
        if candidate_diseases:
            for idx, item in enumerate(candidate_diseases, 1):
                # 使用排序后的 idx / use the sorted index
                rank = idx
                d_name_cn = item.get('disease_name_cn',
                                     item.get('chinese_name',
                                              item.get('name_cn',
                                                       item.get('name', '未知疾病'))))
                d_name_en = item.get('disease_name',
                                     item.get('english_name',
                                              item.get('name_en', '')))

                target_hpo_code = item.get('hop', item.get('hpo_id', ''))
                display_hpo_str = "未匹配到标准hpo编码"
                if target_hpo_code and isinstance(target_hpo_code, str):
                    target_hpo_code = target_hpo_code.strip()
                    if target_hpo_code and not target_hpo_code.startswith("DISEASE_"):
                        display_hpo_str = target_hpo_code

                expected_suffix = ""
                if d_name_en:
                    expected_suffix = f"{d_name_en} {display_hpo_str}"
                else:
                    expected_suffix = f"{display_hpo_str}"

                expected_full_title = f"候选疾病 {rank}：{d_name_cn} ({expected_suffix})"
                pattern = re.compile(rf"候选疾病\s*{re.escape(str(rank))}[:：]\s*[^\n(]*\([^\)]*\)")

                if pattern.search(main_content_reindexed):
                    main_content_reindexed = pattern.sub(expected_full_title, main_content_reindexed)
                else:
                    pattern_simple = re.compile(rf"候选疾病\s*{re.escape(str(rank))}[:：]\s*[^\n]*")
                    if pattern_simple.search(main_content_reindexed):
                        main_content_reindexed = pattern_simple.sub(f"### {expected_full_title}",
                                                                    main_content_reindexed)

        full_case_section = _generate_full_case_section(full_case_list)
        evidence_summary_section = f"## 六、循证证据质量总结\n\n{grade_summary}\n"

        final_report = (
                main_content_reindexed
                + "\n\n---\n\n"
                + reference_section
                + "\n\n---\n\n"
                + full_case_section
                + "\n\n---\n\n"
                + evidence_summary_section
                + "\n\n---\n"
                + f"\n【排除编码】: {excluded_codes}"
        )

        return {
            "report": final_report,
            "is_all_excluded": is_all_excluded,
            "rollback_depth": rollback_depth,
            "excluded_disease_codes": excluded_codes,
            "literature_index_map": global_lit_map,
            "similar_cases_map": global_case_map,
            "total_candidate_count": total_candidate_count,
            "grade_summary": grade_summary,
            "retained_diseases_list": retained_diseases_data
        }
    except Exception as e:
        print(f"[self-reflection] adjudication failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "report": f"诊断推理执行失败：{str(e)}",
            "is_all_excluded": False,
            "rollback_depth": rollback_depth,
            "excluded_disease_codes": [],
            "literature_index_map": {},
            "similar_cases_map": {},
            "total_candidate_count": 0,
            "retained_diseases_list": []
        }
