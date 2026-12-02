# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
"""
患者个人画像提取工具：从临床文本提取结构化患者画像（严格对齐 EBM 字段）
Patient-profile extractor: builds a structured patient profile from clinical text, aligned
with the EBM three-dimension field set used in the manuscript.

内嵌提示词对应 Prompt S2（English version in prompts/S2_patient_profile.txt）；
运行期使用中文版以匹配中文临床文本。
The inline prompt corresponds to Prompt S2 (English version in prompts/S2_patient_profile.txt);
the Chinese variant is used at runtime to match Chinese clinical text.
"""
import json
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

# 全局配置 / global configuration
DEFAULT_TEMPERATURE = 0.01  # 医疗场景强制极低温度，禁止编造 / near-zero temperature in clinical use to prevent fabrication
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("OPENAI_KEY")
DEFAULT_BASE_URL = os.getenv("OPENAI_URL")
DEFAULT_MODEL = os.getenv("MODEL_NAME")


class PatientProfileExtractor:
    """患者画像提取器（严格对齐字段名）/ patient-profile extractor with strict field alignment."""

    def __init__(self, api_key: str, model_name=DEFAULT_MODEL, temperature=DEFAULT_TEMPERATURE, base_url=DEFAULT_BASE_URL):
        # 初始化大模型 / initialise the LLM client
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            temperature=temperature,
            top_p=0.9,
            streaming=False,
        )

        # 标准化画像模板（严格对齐 EBM 三维框架字段名，缺失值统一为"未知"）
        # Standard profile template: the EBM three-dimension field set; missing values are "未知" (unknown).
        self.template = {
            "basic_info": {
                "age": "未知",
                "gender": "未知",
                "occupation": "未知",
                "residence": "未知",
                "nation": "未知"
            },
            "clinical_features": {
                "past_systemic_history": "未知",
                "past_ocular_history": "未知",
                "surgery_history": "未知",
                "allergy_history": "未知",
                "treatment_history": "未知",
                "disease_course": "未知",
                "visual_acuity": "未知",
                "comorbidities": "未知",
                "treatment_contraindications": "未知"
            },
            "preferences_constraints": {
                "treatment_intention": "未知",
                "economic_condition": "未知",
                "medical_insurance": "未知",
                "follow_up_compliance": "未知",
                "core_demands": "未知"
            }
        }

        # 强约束 Prompt（英文，对应论文 Prompt S2）；占位符 "未知" 属数据契约，须原样保留
        # Constrained English prompt (manuscript Prompt S2). The "未知" placeholder is part of the
        # data contract and must be emitted verbatim, so the rule states that explicitly.
        self.prompt = ChatPromptTemplate.from_template("""
# Ophthalmic patient-profile extraction task (evidence-based medicine requirements)

## Mandatory rules

1. **No fabrication**: every item must come 100% from the patient clinical text below. Any field not mentioned in the source must be filled with "未知" — the literal placeholder already used in the output template (it means "unknown"); do not translate, replace or leave it empty.
2. **Extract only explicit information**: no subjective inference, completion or association.
3. **Strict JSON**: output JSON only, with no other text, comments or Markdown.
4. **Field names must match exactly**: use the field names in the given template; do not add, remove or rename any field.

## Patient clinical text

{clinical_text}

## Output template (follow this JSON structure exactly, keys and placeholders verbatim)

{format_template}
""")

        self.parser = JsonOutputParser()

    def extract(self, clinical_text: str) -> dict:
        """从临床文本提取患者画像（核心方法）/ core extraction method."""
        if not clinical_text.strip():
            print("[patient-profile] empty input, returning the default template")
            return json.loads(json.dumps(self.template))  # 深拷贝 / deep copy

        try:
            chain = self.prompt | self.llm | self.parser
            profile = chain.invoke({
                "clinical_text": clinical_text,
                "format_template": json.dumps(self.template, ensure_ascii=False, indent=2)
            })
            return self._validate_and_fill(profile)
        except Exception as e:
            print(f"[patient-profile] extraction failed: {str(e)}; returning the default template")
            return json.loads(json.dumps(self.template))

    def _validate_and_fill(self, profile: dict) -> dict:
        """校验并补全画像格式，确保字段 100% 完整 / validate and complete the profile so every field is present."""
        result = json.loads(json.dumps(self.template))  # 从默认模板开始 / start from the default template
        try:
            for main_key in result:
                if main_key in profile and isinstance(profile[main_key], dict):
                    for sub_key in result[main_key]:
                        if sub_key in profile[main_key]:
                            val = profile[main_key][sub_key]
                            # 空值处理：空字符串、空数组、None 统一填"未知"
                            # Empty values (blank string, empty list, None) fall back to "未知" (unknown).
                            if val in ["", [], None, "null", "None"]:
                                result[main_key][sub_key] = "未知"
                            else:
                                result[main_key][sub_key] = str(val) if not isinstance(val, list) else "、".join(val)
        except Exception as e:
            print(f"[patient-profile] validation failed: {str(e)}")
        return result

    def save_profile(self, profile: dict, save_path: str) -> bool:
        """保存画像到文件（中央主机统一调用）/ persist the profile; called by the central host."""
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(profile, f, ensure_ascii=False, indent=4)
            return True
        except Exception as e:
            print(f"[patient-profile] save failed: {str(e)}")
            return False

    def load_profile(self, file_path: str) -> dict:
        """加载本地画像文件 / load a stored profile from disk."""
        if not os.path.exists(file_path):
            print(f"[patient-profile] file not found: {file_path}")
            return json.loads(json.dumps(self.template))
        try:
            with open(file_path, encoding="utf-8") as f:
                return self._validate_and_fill(json.load(f))
        except Exception as e:
            print(f"[patient-profile] load failed: {str(e)}")
            return json.loads(json.dumps(self.template))

    def format_profile_for_prompt(self, profile: dict) -> str:
        """将结构化画像转为 Prompt 文本（严格对齐格式）
        Render the structured profile as prompt text (section layout aligned with the adjudication prompt).
        """
        if not profile:
            return "### 患者个人画像（循证医学EBM要求）\n无患者个人画像信息"

        basic_info = profile.get("basic_info", {})
        basic_str_parts = []
        for k, v in basic_info.items():
            if v and v != "未知":
                basic_str_parts.append(f"{k}：{v}")
        basic_str = "、".join(basic_str_parts) if basic_str_parts else "无"

        clinical_str_parts = []
        for k, v in profile.get("clinical_features", {}).items():
            if v and v != "未知":
                clinical_str_parts.append(f"{k}：{v}")
        clinical_str = "；".join(clinical_str_parts) if clinical_str_parts else "无"

        preference_str_parts = []
        for k, v in profile.get("preferences_constraints", {}).items():
            if v and v != "未知":
                preference_str_parts.append(f"{k}：{v}")
        preference_str = "；".join(preference_str_parts) if preference_str_parts else "无"

        return f"""### 患者个人画像（循证医学EBM要求）
1. 基础人口学信息：{basic_str}
2. 临床个体特征：{clinical_str}
3. 治疗偏好与约束条件：{preference_str}
"""


# 系统便捷调用函数（保留兼容性）/ convenience wrapper kept for backward compatibility
def extract_patient_profile(clinical_text: str, api_key: str, save_path=None) -> dict:
    extractor = PatientProfileExtractor(api_key)
    profile = extractor.extract(clinical_text)
    if save_path:
        extractor.save_profile(profile, save_path)
    return profile
