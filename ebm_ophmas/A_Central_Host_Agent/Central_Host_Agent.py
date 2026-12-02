# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
# ========== 核心模块导入 / core module imports ==========
import os
import json
import csv
from datetime import datetime
import sys
from functools import lru_cache
import re
from openai import OpenAI  # 统一使用 OpenAI 兼容客户端 / single OpenAI-compatible client

# 允许以脚本方式直接运行本文件：此时包路径不可用，需先把仓库根加入 sys.path
# Allows running this file directly: the package path is then unavailable, so the repository
# root is added to sys.path first.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# 原有核心 Agent 模块 / original core agent modules
from ebm_ophmas.P01_HPO_Analysis_Agent.HPO_Analyzer import HPOEntityMatcher
from ebm_ophmas.P02_Knowledge_Tools.P2_2_Case_Finder.case_matching_engine import main as case_finder
from ebm_ophmas.P02_Knowledge_Tools.P2_1_Knowledge_Retriever.AcademicLiteratures.Academic import main as pubmed_search
from ebm_ophmas.P03_OD_Diagnosis_Agent.OD_Diagnostic import HpoDiseaseDiagnoser
from ebm_ophmas.A_Central_Host_Agent.Self_Reflection import ophthalmology_differential_diagnosis
from ebm_ophmas.P03_OD_Diagnosis_Agent.KG_DISEASE_MATCH.kg_disease_match import HPODiseaseMatcher, get_cached_matcher

# 患者画像工具 / patient-profile tool
from ebm_ophmas.P02_Knowledge_Tools.P2_3_Patient_Profile_Extractor.Patient_Profile_Extractor import PatientProfileExtractor

from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("OPENAI_KEY")
llm_base_url = os.getenv("OPENAI_URL")
model_version = os.getenv("MODEL_NAME")


# ========== 全局静默开关 / global silent-mode switch ==========
# 并行批处理时置 true，抑制非关键日志 / enables true during parallel batch runs to suppress non-critical logs
SILENT_MODE = os.getenv("BATCH_PARALLEL_MODE", "false").lower() == "true"


# ========== 日志捕获保存工具 / log-teeing helper ==========
class LoggerWriter:
    """把同一条输出同时写入多个流（控制台 + 日志文件）。
    Tee the same output into several streams (console and log file).
    """

    def __init__(self, *writers):
        self.writers = writers

    def write(self, buf):
        for writer in self.writers:
            writer.write(buf)
            writer.flush()

    def flush(self):
        for writer in self.writers:
            writer.flush()


# ======================================== 全局参数配置 / global parameters ========================================
MAX_ROLLBACK_DEPTH = 2
ROLLBACK_THRESHOLD_ADJUST = 5
MIN_SEMANTIC_THRESHOLD = 60
initial_semantic_threshold = 75

top_k_candidate_disease = 5
max_results = 5
search_multiplier = 10
llm_temperature = 0.1

kg_score_threshold = 0.05
kg_candidate_pool_multiplier = 5

excluded_diseases = set()
rollback_records = []

# ======================================== 路径配置（模块加载即固化绝对路径）/ paths, resolved at import time ========================================
CURRENT_FILE = os.path.abspath(__file__)
CURRENT_FILE_DIR = os.path.dirname(CURRENT_FILE)
PROJECT_ROOT = _REPO_ROOT   # 仓库根（ebm_ophmas 的上一级）/ repository root, one level above ebm_ophmas

# 支持环境变量覆盖输入路径（用于并行/批处理场景）
# Input paths can be overridden through environment variables for parallel or batch runs.
input_clinical_path = os.getenv("INPUT_CLINICAL_PATH",
                                os.path.join(PROJECT_ROOT, "P_Memory", "input_clinical_text.txt"))

# 数据根目录（默认仓库 data/，与 README 和 data/README.md 的约定一致；可用 EBM_DATA_ROOT 覆盖）
# Data root: the repository `data/` directory by default, matching README and data/README.md;
# override it with EBM_DATA_ROOT.
data_root = os.getenv("EBM_DATA_ROOT", os.path.join(PROJECT_ROOT, "data"))
hpo_csv_path = os.path.join(data_root, "hpo_structured_table.csv")
case_library_path = os.path.join(data_root, "case_repository.csv")
hpoa_path = os.path.join(data_root, "phenotype.hpoa")
# KG 文件路径 / knowledge-graph export paths
kg_nodes_path = os.path.join(data_root, "nodes.csv")
kg_relations_path = os.path.join(data_root, "relations.csv")


# ======================================== 工具函数（精简输出）/ utility functions ========================================
def log_key_info(stage: str, status: str = "INFO", depth: int = 0, verbose: bool = False):
    """
    打印关键阶段日志。
    Emit a key-stage log line.

    :param verbose: 如果为 True 或非并行模式，才打印到控制台
                    printed to the console when verbose is True or in non-parallel mode
    """
    # 并行模式下，非关键信息直接返回 / in parallel mode non-key messages are dropped
    if SILENT_MODE and not verbose:
        return

    time_str = datetime.now().strftime("%m-%d %H:%M:%S")
    log_line = f"[{time_str}] [轮次{depth}] {stage} | {status}"

    # 关键节点定义：初始化、成功、失败、触发回滚；中英文关键词均参与匹配，保留原有中文判定并支持英文日志。
    # Key-node detection: init / success / failure / rollback. Both Chinese and English keywords
    # are matched, so the English log wording below fires the same events as the original Chinese
    # strings.
    is_key_node = any(keyword in stage or keyword in status for keyword in
                      ["启动", "完成", "成功", "失败", "触发回滚", "开始诊断推理", "结束", "候选池", "滑动窗口",
                       "LLM候选生成", "start", "done", "success", "fail", "rollback", "reasoning",
                       "finished", "candidate"])

    if is_key_node or verbose or not SILENT_MODE:
        print(log_line)


def load_hpo_id_to_english_name(hpo_csv_path):
    """从结构化 HPO 表构建 HPO ID → 英文名称映射。
    Build the HPO identifier to English-name map from the structured table.
    """
    hpo_id2name = {}
    if not os.path.exists(hpo_csv_path):
        return hpo_id2name
    with open(hpo_csv_path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            hpo_id = row.get('hpo_id', '').strip()
            en_name = row.get('english_name', '').strip()
            if hpo_id and en_name:
                hpo_id2name[hpo_id] = en_name
    return hpo_id2name


def get_rollback_file_paths(current_depth, base_dirs):
    """构建当前回滚轮次的中间结果文件路径。
    Build the intermediate-result paths for the current rollback depth.
    """
    prefix = f"rollback_{current_depth}"
    return {
        "hpo_result": f"{base_dirs['rollback_data']}/{prefix}_hpo_result.json",
        # 文件名沿用历史命名，下游脚本依赖该文件名 / filename kept for downstream compatibility
        "kg_result": f"{base_dirs['rollback_data']}/{prefix}_kg_candidate_diseases.json",
        "case_result": f"{base_dirs['rollback_data']}/{prefix}_case_output.json",
        "literature_result": f"{base_dirs['rollback_data']}/{prefix}_literature_result.json",
        "pre_diag_result": f"{base_dirs['rollback_data']}/{prefix}_preliminary_diagnosis.json",
        "reflection_result": f"{base_dirs['rollback_data']}/{prefix}_self_reflection.md"
    }


# ======================================== 核心流程函数 / core pipeline steps ========================================
def _parse_llm_json_list(llm_output):
    """多层容错解析 LLM 输出的 JSON 数组（兼容 JSON 输出不稳定的不同基座）。
    Layered parsing of a JSON array returned by an LLM, robust to unstable backbones.
    """
    if not isinstance(llm_output, str) or not llm_output.strip():
        return None
    # 1. 预处理：移除 Markdown 加粗符号，防止干扰 / strip Markdown bold markers
    cleaned_text = llm_output.replace("**", "")
    # 2. 尝试提取代码块 / try a fenced code block
    json_str = None
    pattern = r"```(?:json|JSON|Json)?\s*(.*?)\s*```"
    match = re.search(pattern, cleaned_text, re.DOTALL | re.IGNORECASE)
    if match:
        json_str = match.group(1).strip()
    else:
        start_idx = cleaned_text.find('[')
        if start_idx != -1:
            json_str = cleaned_text[start_idx:].strip()
    if not json_str:
        return None
    # 3. 第一层：直接解析 / first attempt: parse as is
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    # 4. 第二层：修复 trailing comma 等常见 LLM JSON 错误
    # Second attempt: repair trailing commas, a common LLM JSON defect.
    try:
        fixed_str = re.sub(r',\s*([}\]])', r'\1', json_str)
        return json.loads(fixed_str)
    except json.JSONDecodeError:
        pass
    # 5. 第三层：正则逐个提取对象 / third attempt: extract each object separately
    if json_str.startswith('['):
        try:
            items = []
            content = json_str[1:-1].strip()
            raw_items = re.split(r'}\s*,\s*{', content)
            for item in raw_items:
                if not item.startswith('{'):
                    item = '{' + item
                if not item.endswith('}'):
                    item = item + '}'
                try:
                    items.append(json.loads(item))
                except:
                    continue
            if items:
                return items
        except:
            pass
    return None


def run_llm_candidate_generation(hpo_result, hpo_id_list, current_paths, depth, historical_disease_names=None, clinical_text=""):
    """LLM 直接生成候选疾病（支持历史疾病名称排除与患者原始临床文本）。
    LLM-generated candidate diseases, with history-based exclusion and the raw clinical text.
    """
    log_key_info("LLM candidate generation", "running", depth)
    hpo_names = [f"{e['hpo_id']} ({e['hpo_english_name']})" for e in hpo_result.get("matched_entities", [])]
    hpo_list_str = "\n".join([f"- {name}" for name in hpo_names])

    # 构建患者原始临床文本提示（英文，对应论文 Prompt S3 的
    # "Patient's original clinical presentation" 段）
    # Clinical-text block (English, the corresponding section of Prompt S3).
    clinical_prompt = ""
    if clinical_text and clinical_text.strip():
        # 截断过长文本（保留前 1000 字，避免超出 token 限制）
        # Truncate long text to 1,000 characters to stay within the token budget.
        truncated_clinical = clinical_text.strip()[:1000]
        clinical_prompt = f"""
## Patient's original clinical presentation

{truncated_clinical}

Please also take the patient's age, sex, medical history, family history and disease course into account.
"""

    # 构建历史排除提示（英文）/ exclusion block for previously proposed diseases
    exclude_prompt = ""
    if historical_disease_names and len(historical_disease_names) > 0:
        exclude_prompt = f"""
## Important exclusion requirement

You must **never** generate the following already-considered diseases:
{', '.join(historical_disease_names)}
None of the generated diseases may appear in the list above.
"""

    # 提示词为论文 Prompt S3 的英文版（对应 prompts/S3_candidate_generation.txt）；
    # 输出示例中的中文病名是示例数据，用于示范 name 字段的中文契约
    # English variant of Prompt S3 (see prompts/S3_candidate_generation.txt). The Chinese disease name
    # in the output example is sample data that demonstrates the Chinese-name contract of `name`.
    prompt = f"""You are a senior ophthalmologist. Based on the patient's **original clinical presentation** and the **standardised HPO phenotype list**, recommend five most-likely ophthalmic differential diagnoses, ranked by likelihood.

{clinical_prompt}

## Patient's standardised HPO phenotype list

{hpo_list_str}

{exclude_prompt}

## Output requirements (strict JSON, no other text)

Return a JSON array of five disease objects; each object contains:

- "name": Chinese disease name (primary name)
- "chinese_name": Chinese disease name (alias, for compatibility)
- "name_cn": Chinese disease name (alias, for compatibility)
- "english_name": standard English disease name
- "hpo_id": the **real standard disease HPO identifier** (format HP:XXXXXXX; it must actually exist in the HPO ontology; do not fabricate and do not leave empty)
- "total_score": recommendation score (0-1; 0.95 for the top-ranked disease, decreasing by 0.05 thereafter)
- "matched_hpo_ids": list of HPO IDs matched by this disease (chosen from the input HPO IDs above)

## Output example

[
    {{"name": "原发性开角型青光眼", "chinese_name": "原发性开角型青光眼", "name_cn": "原发性开角型青光眼", "english_name": "Primary open-angle glaucoma", "hpo_id": "HP:0012108", "total_score": 0.95, "matched_hpo_ids": ["HP:0000505", "HP:0007771"]}}
]
"""
    try:
        # 统一使用 OpenAI 客户端 / single OpenAI-compatible client
        client = OpenAI(
            api_key=api_key,
            base_url=llm_base_url
        )
        response = client.chat.completions.create(
            model=model_version,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000,
        )
        llm_output = response.choices[0].message.content.strip()

        json_match = re.search(r'\[[\s\S]*]', llm_output)
        if json_match:
            llm_candidates = _parse_llm_json_list(json_match.group())
        else:
            llm_candidates = _parse_llm_json_list(llm_output)
        if llm_candidates is None:
            raise ValueError("the LLM returned no valid JSON")

        # 统一字段名标准化 / normalise the field names
        hpo_id2en = load_hpo_id_to_english_name(hpo_csv_path)
        for idx, d in enumerate(llm_candidates, 1):
            disease_cn_name = d.get("name", f"眼科疾病_{idx}")
            disease_en_name = hpo_id2en.get(d.get("hpo_id", ""), d.get("english_name", f"Ophthalmic_Disease_{idx}"))
            # 使用规范字段名，同时保留别名以兼容下游
            # Canonical field names are added while legacy aliases are kept for downstream code.
            d["disease_name_cn"] = disease_cn_name
            d["disease_name_en"] = disease_en_name
            d["disease_hpo_id"] = d.get("hpo_id", "")
            d["match_score"] = d.get("total_score", 0)
            # 保留原有别名以确保兼容性 / keep the original aliases
            d["name"] = disease_cn_name
            d["chinese_name"] = disease_cn_name
            d["name_cn"] = disease_cn_name
            d["english_name"] = disease_en_name
            d["name_en"] = disease_en_name
            d["hop"] = d.get("hpo_id", "")

        with open(current_paths["kg_result"], "w", encoding="utf-8") as f:
            json.dump(llm_candidates, f, ensure_ascii=False, indent=4)

        log_key_info(f"LLM candidate generation done | candidates: {len(llm_candidates)}", "success", depth)
        return llm_candidates, len(llm_candidates) > 0

    except Exception as e:
        log_key_info(f"LLM candidate generation failed: {str(e)}", "ERROR", depth, verbose=True)
        return [], False


def run_phenotype_parsing(current_threshold, current_paths, depth, base_dirs, api_key, model_version, hpo_csv_path,
                          input_clinical_path):
    """执行表型解析（Phase 1），返回 (HPO 结果, HPO ID 列表, 是否成功)。
    Run phenotype parsing and return (HPO result, HPO id list, success flag).
    """
    try:
        matcher = HPOEntityMatcher(
            api_key=api_key, model_version=model_version, hpo_csv_path=hpo_csv_path,
            semantic_match_threshold=current_threshold, output_dir=base_dirs['rollback_data']
        )
    except Exception as e:
        log_key_info("phenotype parsing initialisation failed", "ERROR", depth, verbose=True)
        return {}, [], False

    with open(input_clinical_path, "r", encoding="utf-8") as f:
        input_text = f.read().strip()

    try:
        hpo_json = matcher.process(text=input_text, save_file=False)
        hpo_result = json.loads(hpo_json) if hpo_json else {}
        with open(current_paths["hpo_result"], "w", encoding="utf-8") as f:
            json.dump(hpo_result, f, ensure_ascii=False, indent=4)

        hpo_id_list = [e["hpo_id"].strip().upper() for e in hpo_result.get("matched_entities", [])
                       if e.get("hpo_id", "").startswith("HP:")]
        hpo_id_list = list(set(hpo_id_list))
        return hpo_result, hpo_id_list, len(hpo_id_list) > 0
    except Exception as e:
        log_key_info("phenotype parsing failed", "ERROR", depth, verbose=True)
        return {}, [], False


def run_preliminary_diagnosis(hpo_result, kg_candidates, current_paths, depth, hpoa_path, api_key,
                              model_version, llm_temperature, top_k_candidate_disease):
    """执行初步鉴别诊断（Phase 2-3），返回 (诊断结果, 是否有效)。
    Run the preliminary differential diagnosis and return (result, validity flag).
    """
    try:
        diagnoser = HpoDiseaseDiagnoser()
        # 使用全局统一的 LLM API 配置 / reuse the global LLM configuration
        diag_result = diagnoser.run_diagnosis(
            hpo_json_data={**hpo_result, "kg_candidate_diseases": kg_candidates},
            hpoa_path=hpoa_path,
            api_key=api_key,
            llm_api_url=llm_base_url,
            model_version=model_version,
            use_llm_inference=True,
            temperature=llm_temperature,
            analyze_top_n=top_k_candidate_disease,
            confidence_threshold=0.0,
            save_file=False
        )

        # 回填真实 HPO 编码，适配返回结构 / restore the real HPO codes in the returned structure
        if diag_result and "match_result" in diag_result:
            for idx, final_item in enumerate(diag_result["match_result"]):
                if idx < len(kg_candidates):
                    original_kg_data = kg_candidates[idx]
                    real_hpo_id = original_kg_data.get('hpo_id', '')
                    final_item['hop'] = real_hpo_id
                    final_item['hpo_id'] = real_hpo_id

        with open(current_paths["pre_diag_result"], "w", encoding="utf-8") as f:
            json.dump(diag_result, f, ensure_ascii=False, indent=4)

        # 检查返回结果是否有效 / validate the returned structure
        has_valid_result = "match_result" in diag_result and len(diag_result["match_result"]) > 0
        return diag_result, has_valid_result
    except Exception as e:
        import traceback
        log_key_info(f"preliminary diagnosis failed: {str(e)}", "ERROR", depth, verbose=True)
        if not SILENT_MODE: print(traceback.format_exc())
        return {}, False


def run_evidence_retrieval(hpo_result, kg_candidates, current_paths, depth, case_library_path, top_k_candidate_disease,
                           max_results, search_multiplier, exclude_case_id=None):
    """检索相似病例与文献证据（Phase 4-5），返回 (病例结果, 文献结果)。
    Retrieve similar cases and literature evidence, returning (case result, literature result).
    """
    try:
        case_json = case_finder(
            db_path=case_library_path,
            input_data=hpo_result,
            top_k=top_k_candidate_disease,
            exclude_case_id=exclude_case_id
        )
        case_result = json.loads(case_json) if case_json else {"top_results": []}
        case_result["top_results"] = case_result["top_results"][:top_k_candidate_disease]
    except Exception as e:
        case_result = {"top_results": []}

    # 证据等级键为中文，属报告数据契约（与文献检索模块输出一致）
    # Grade keys are Chinese strings and are part of the reporting data contract.
    lit_result = {
        "literature_data": [],
        "grade_distribution": {"高": 0, "中": 0, "低": 0, "极低": 0, "临床指南/专家共识": 0}
    }
    total_lit_num = 0
    candidate_list = kg_candidates[:top_k_candidate_disease]

    try:
        for idx, disease in enumerate(candidate_list, 1):
            disease_cn_name = disease.get('name', disease.get('chinese_name', f'未知疾病{idx}'))
            query = disease.get('english_name', disease.get('name_en', '')).strip()
            disease_grade = {"高": 0, "中": 0, "低": 0, "极低": 0, "临床指南/专家共识": 0}

            if not query:
                lit_result["literature_data"].append({
                    "disease_rank": idx, "disease": disease_cn_name, "paper_num": 0,
                    "grade_distribution": disease_grade, "papers": []
                })
                continue

            papers = pubmed_search(query=query, max_results=max_results, search_multiplier=search_multiplier,
                                   save_file=False, verbose=False)
            paper_num = len(papers)
            total_lit_num += paper_num

            for p in papers:
                lv = p.get("grade_level", "低")
                if lv in disease_grade:
                    disease_grade[lv] += 1
                if lv in lit_result["grade_distribution"]:
                    lit_result["grade_distribution"][lv] += 1

            lit_result["literature_data"].append({
                "disease_rank": idx, "disease": disease_cn_name, "paper_num": paper_num,
                "grade_distribution": disease_grade, "papers": papers
            })
    except Exception as e:
        pass

    with open(current_paths["case_result"], "w", encoding="utf-8") as f:
        json.dump(case_result, f, ensure_ascii=False, indent=4)
    with open(current_paths["literature_result"], "w", encoding="utf-8") as f:
        json.dump(lit_result, f, ensure_ascii=False, indent=4)

    return case_result, lit_result


# ======================================== 封装主流程函数 / wrapped main pipeline ========================================
def run_central_host_pipeline(
        exclude_case_id=None,
        custom_output_root=None,
        force_input_clinical_path=None
):
    """中央主机完整诊断链路：量表型解析 → LLM 候选生成 → KG 参考打分 → 初步诊断 → 循证检索 → 自我反思与裁决。
    Full central-host pipeline: phenotype parsing, LLM candidate generation, KG reference scoring,
    preliminary diagnosis, evidence retrieval, then self-reflection and adjudication.
    """
    global excluded_diseases
    excluded_diseases = set()
    # 历史排除：记录疾病中文名称集合 / history-based exclusion of previously proposed diseases
    historical_disease_names = set()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if custom_output_root:
        memory_root = custom_output_root
    else:
        memory_root = os.path.join(PROJECT_ROOT, "P_Memory", f"run_{timestamp}")


    base_dirs = {
        "base_data": f"{memory_root}/base_data",
        "rollback_data": f"{memory_root}/rollback_data",
        "final_result": f"{memory_root}/final_result"
    }

    for dir_path in base_dirs.values():
        os.makedirs(dir_path, exist_ok=True)

    base_paths = {
        "patient_profile": f"{base_dirs['base_data']}/patient_profile.json",
        "clinical_text": f"{base_dirs['base_data']}/input_clinical_text.txt",
        "console_log": f"{base_dirs['base_data']}/console_log.txt"
    }

    final_paths = {
        "report": f"{base_dirs['final_result']}/final_diagnosis_report.md",
        "fail_report": f"{base_dirs['final_result']}/diagnosis_fail_report.md",
        "rollback_summary": f"{base_dirs['final_result']}/rollback_summary.json",
        "disease_list": f"{base_dirs['final_result']}/final_diagnosis_list.json"
    }

    log_key_info("EBM-OphMAS pipeline started", "init", verbose=True)
    log_file = open(base_paths["console_log"], 'w', encoding='utf-8')
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = LoggerWriter(sys.stdout, log_file)
    sys.stderr = LoggerWriter(sys.stderr, log_file)

    final_success = False
    current_depth = 0
    reflection = None

    try:
        # 确定输入路径：优先使用传入的参数，否则使用默认路径
        # Explicit arguments take precedence over the configured defaults.
        current_input_clinical = force_input_clinical_path or input_clinical_path

        # 第一步：统一提取并保存患者画像 / step 1: extract and persist the patient profile
        with open(current_input_clinical, "r", encoding="utf-8") as f:
            clinical_text = f.read()
        with open(base_paths["clinical_text"], "w", encoding="utf-8") as f:
            f.write(clinical_text)

        profile_extractor = PatientProfileExtractor(api_key=api_key, model_name=model_version)
        patient_profile = profile_extractor.extract(clinical_text)
        profile_extractor.save_profile(patient_profile, base_paths["patient_profile"])

        # 第二步：回滚诊断主循环 / step 2: rollback-controlled diagnostic loop
        while current_depth <= MAX_ROLLBACK_DEPTH and not final_success:
            log_key_info("diagnostic reasoning round", f"depth {current_depth}", current_depth, verbose=True)
            current_paths = get_rollback_file_paths(current_depth, base_dirs)
            current_threshold = max(initial_semantic_threshold - current_depth * ROLLBACK_THRESHOLD_ADJUST,
                                    MIN_SEMANTIC_THRESHOLD)

            # 1. 表型解析 / phenotype parsing
            hpo_result, hpo_ids, parse_ok = run_phenotype_parsing(
                current_threshold, current_paths, current_depth, base_dirs,
                api_key, model_version, hpo_csv_path, current_input_clinical
            )
            if not parse_ok:
                # 已达最大深度，强制继续 / at maximum depth the loop must continue
                if current_depth >= MAX_ROLLBACK_DEPTH:
                    log_key_info("max depth reached, phenotype parsing failed, continuing with fallback", "forced continue", current_depth, verbose=True)
                    hpo_result = {"matched_entities": []}
                    hpo_ids = []
                else:
                    log_key_info("phenotype parsing failed", "rollback", current_depth, verbose=True)
                    current_depth += 1
                    continue

            # 2. LLM 生成候选疾病（传入历史排除列表）
            # Step 2: LLM candidate generation, with the accumulated exclusion list.
            kg_candidates, kg_ok = run_llm_candidate_generation(
                hpo_result, hpo_ids, current_paths, current_depth,
                historical_disease_names,
                clinical_text=clinical_text
            )

            if kg_ok and os.path.exists(kg_nodes_path) and os.path.exists(kg_relations_path):
                log_key_info("KG reference scoring (informational only)", "running", current_depth)
                kg_matcher = get_cached_matcher(kg_nodes_path, kg_relations_path)

                for disease in kg_candidates:
                    # KG 中疾病可能缺少 hpo_id，仅传疾病名称参与匹配
                    # Disease nodes may lack an HPO code, so matching relies on the name.
                    disease_name = disease.get("disease_name_cn", disease.get("name", ""))
                    if disease_name:
                        match_info = kg_matcher.calculate_disease_match_score(
                            "",  # hpo_id 留空 / left empty by design
                            hpo_ids,
                            disease_name=disease_name
                        )
                        # 将 KG 匹配信息补充到疾病对象中 / attach the KG reference scores
                        disease["kg_match_count"] = match_info["match_count"]
                        disease["kg_total_score"] = match_info["total_score"]
                        disease["kg_matched_hpo_ids"] = match_info["matched_hpo_ids"]
                        disease["kg_match_available"] = match_info["kg_match_available"]
                        disease["kg_match_method"] = match_info["match_method"]

                # 保存包含 KG 匹配信息的结果（下游模块可直接使用）
                # Persist the candidates enriched with KG reference scores.
                with open(current_paths["kg_result"], "w", encoding="utf-8") as f:
                    json.dump(kg_candidates, f, ensure_ascii=False, indent=4)

            # 将本轮疾病的中文名称加入历史排除集合
            # Add this round's disease names to the exclusion set.
            for disease in kg_candidates:
                disease_name = disease.get("disease_name_cn", disease.get("name", ""))
                if disease_name and disease_name != "未知":
                    historical_disease_names.add(disease_name)

            # 3. 初步诊断（完全使用传入的 LLM 疾病列表，无内部 KG 生成）
            # Step 3: preliminary diagnosis over the supplied candidate list.
            pre_result, pre_ok = run_preliminary_diagnosis(
                hpo_result, kg_candidates, current_paths, current_depth,
                hpoa_path, api_key, model_version, llm_temperature,
                top_k_candidate_disease
            )

            # 最大深度兜底：即使初步诊断失败，也强制进入后续流程
            # At maximum depth the pipeline continues even without a preliminary result.
            if not pre_ok:
                if current_depth >= MAX_ROLLBACK_DEPTH:
                    log_key_info("max depth reached, no preliminary diagnosis, continuing with fallback", "forced continue", current_depth, verbose=True)
                    pre_result = {"match_result": []}
                    pre_ok = True
                else:
                    log_key_info("preliminary diagnosis failed", "rollback", current_depth, verbose=True)
                    current_depth += 1
                    continue

            # 4. 循证检索 / step 4: evidence retrieval
            case_result, lit_result = run_evidence_retrieval(
                hpo_result, kg_candidates, current_paths, current_depth,
                case_library_path, top_k_candidate_disease, max_results,
                search_multiplier, exclude_case_id
            )

            # 5. 自反思与最终裁决 / step 5: self-reflection and final adjudication
            try:
                reflection_input = {
                    "input_clinical": base_paths["clinical_text"],
                    "top_k_diagnosis": current_paths["pre_diag_result"],
                    "similar_cases": current_paths["case_result"],
                    "knowledge_base": current_paths["literature_result"],
                    "patient_profile": base_paths["patient_profile"]
                }

                # 使用全局统一的 LLM API 配置 / reuse the global LLM configuration
                reflection = ophthalmology_differential_diagnosis(
                    llm_api_key=api_key,
                    base_url=llm_base_url,
                    model_name=model_version,
                    temperature=llm_temperature,
                    input_files=reflection_input,
                    return_full_response=True,
                    rollback_depth=current_depth,
                    max_rollback_depth=MAX_ROLLBACK_DEPTH
                )

                if not reflection:
                    if current_depth < MAX_ROLLBACK_DEPTH:
                        current_depth += 1
                        continue
                    else:
                        final_success = False
                        break

                is_all_excluded = reflection.get("is_all_excluded", False)
                excluded_codes = reflection.get("excluded_disease_codes", [])

                # 记录 LLM 明确排除的编码 / record the codes the adjudicator explicitly excluded
                excluded_diseases.update(excluded_codes)

                with open(current_paths["reflection_result"], "w", encoding="utf-8") as f:
                    f.write(reflection.get("report", ""))

                if current_depth >= MAX_ROLLBACK_DEPTH:
                    log_key_info("max depth reached, finishing with the fallback diagnosis", "finished", current_depth, verbose=True)
                    final_success = True
                elif is_all_excluded:
                    log_key_info("all candidates excluded by the adjudicator (JSON status=0)", "rollback", current_depth, verbose=True)
                    current_depth += 1
                    continue
                else:
                    final_success = True

                # 保存最终报告 / persist the final report
                with open(final_paths["report"], "w", encoding="utf-8") as f:
                    f.write(reflection.get("report", ""))

                # 保存疾病列表 JSON / persist the final disease list
                if reflection:
                    # 直接透传 reflection 返回的列表，不做任何加工
                    # The list returned by the adjudicator is passed through unchanged.
                    disease_list_info = {
                        "model_type": "EBM-OphMAS",
                        "timestamp": timestamp,
                        "is_ebm_system": True,
                        "rollback_depth_used": current_depth,
                        "exclude_case_id_used": exclude_case_id,
                        "final_diagnosis_list": reflection.get("retained_diseases_list", [])
                    }
                    with open(final_paths["disease_list"], "w", encoding="utf-8") as f:
                        json.dump(disease_list_info, f, ensure_ascii=False, indent=4)

                log_key_info("diagnosis finished", "success", current_depth, verbose=True)

                # 仅在单病例模式打印 / print the report only in single-case mode
                if not exclude_case_id and not SILENT_MODE:
                    print("\n" + "=" * 50)
                    print(reflection.get("report", ""))
                    print("=" * 50)
                break

            except Exception as e:
                log_key_info(f"self-reflection exception: {str(e)}", "rollback", current_depth, verbose=True)
                import traceback
                if not SILENT_MODE: print(traceback.format_exc())
                current_depth += 1
                continue

        # 极端失败兜底 / last-resort fallback for the disease list
        if not os.path.exists(final_paths["disease_list"]):
            disease_list_info = {
                "model_type": "EBM-OphMAS",
                "timestamp": timestamp,
                "is_ebm_system": True,
                "rollback_depth_used": MAX_ROLLBACK_DEPTH,
                "exclude_case_id_used": exclude_case_id,
                "final_diagnosis_list": []
            }
            with open(final_paths["disease_list"], "w", encoding="utf-8") as f:
                json.dump(disease_list_info, f, ensure_ascii=False, indent=4)

        # 保存回滚汇总 / persist the rollback summary
        with open(final_paths["rollback_summary"], "w", encoding="utf-8") as f:
            json.dump({
                "total_rollback": current_depth, "max_depth": MAX_ROLLBACK_DEPTH,
                "excluded_diseases": list(excluded_diseases), "records": rollback_records
            }, f, ensure_ascii=False, indent=4)

        if not final_success:
            log_key_info("diagnosis failed", "maximum rollback depth reached", verbose=True)
            # 失败报告使用中文模板，与最终报告语言一致
            # The failure report uses a Chinese template to match the clinical report language.
            fail_report = f"""# 诊断失败报告
执行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
总轮次：{current_depth}
排除病例ID：{exclude_case_id}
失败原因：所有候选疾病均被排除或流程异常
"""
            with open(final_paths["fail_report"], "w", encoding="utf-8") as f:
                f.write(fail_report)

    finally:
        log_file.close()
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    return {
        "success": final_success,
        "output_root": memory_root,
        "final_disease_list_path": final_paths["disease_list"],
        "report_path": final_paths["report"]
    }


# ======================================== 独立测试函数 / standalone test ========================================
def run_independent_test():
    """独立测试：使用 P_Memory 下的输入文件，输出到 P_Memory 目录。
    Standalone test: reads the input files under P_Memory and writes into P_Memory.
    """
    test_clinical_path = os.path.join(PROJECT_ROOT, "P_Memory", "input_clinical_text.txt")
    test_output_root = os.path.join(PROJECT_ROOT, "P_Memory")

    if not os.path.exists(test_clinical_path):
        print(f"[test] ERROR: input file not found -> {test_clinical_path}")
        return

    print(f"[test] clinical text input: {test_clinical_path}")
    print(f"[test] output root: {test_output_root}")

    result = run_central_host_pipeline(
        exclude_case_id=None,
        custom_output_root=test_output_root,
        force_input_clinical_path=test_clinical_path
    )

    status_text = "SUCCESS" if result['success'] else "FAILED"
    print(f"\n[test finished] status: {status_text}")


# ======================================== 运行入口 / entry point ========================================
if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        # 独立测试模式：python Central_Host_Agent.py --test
        # Standalone test mode.
        run_independent_test()
    else:
        # 默认运行模式 / default run mode
        result = run_central_host_pipeline(exclude_case_id=None, custom_output_root=None)
        status_text = "SUCCESS" if result['success'] else "FAILED"
        print(f"\n[finished] status: {status_text}")
