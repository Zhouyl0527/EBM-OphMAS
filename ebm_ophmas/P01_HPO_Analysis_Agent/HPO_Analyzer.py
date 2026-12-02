# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
import json
import pandas as pd
import re
import os
from fuzzywuzzy import fuzz
from collections import defaultdict
from typing import Optional, Dict, List, Tuple
from openai import OpenAI
from dotenv import load_dotenv

# 统一加载环境变量 / load environment variables once
load_dotenv()
api_key = os.getenv("OPENAI_KEY")
base_url = os.getenv("OPENAI_URL")
model = os.getenv("MODEL_NAME")


class HPOEntityMatcher:
    """HPO 表型实体提取与匹配工具类。
    Phenotype entity extraction and HPO term matching.
    """

    def __init__(
            self,
            api_key: str = "",
            model_version: str = "",
            hpo_csv_path: str = "",
            semantic_match_threshold: int = 75,
            enable_semantic_match: bool = True,
            syn_match_order: List[str] = ['EXACT', 'RELATED', 'NARROW', 'BROAD'],
            output_dir: str = 'test'
    ):
        """
        初始化 HPO 实体匹配器。
        Initialise the matcher.

        :param api_key: API 密钥（可选，优先使用环境变量）/ API key, environment variable fallback
        :param model_version: 模型版本（可选，优先使用环境变量）/ model name
        :param hpo_csv_path: HPO 结构化表路径 / structured HPO table
        :param semantic_match_threshold: 语义匹配最低得分 / fuzzy-match threshold
        :param enable_semantic_match: 是否启用语义匹配 / enable fuzzy matching
        :param syn_match_order: 同义词匹配优先级 / synonym-type priority
        :param output_dir: 文件保存目录 / output directory
        """
        # 优先级：传入参数 > 环境变量 / explicit arguments first
        self.api_key = api_key or os.getenv("OPENAI_KEY")
        self.model_version = model_version or os.getenv("MODEL_NAME")
        if hpo_csv_path:
            self.hpo_csv_path = hpo_csv_path
        else:
            # 默认数据根目录：仓库根下的 data/（支持 EBM_DATA_ROOT 环境变量覆盖）
            # Default data root: the repository `data/` directory; override with EBM_DATA_ROOT.
            data_root = os.getenv("EBM_DATA_ROOT", os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data"))
            self.hpo_csv_path = os.path.join(data_root, "hpo_structured_table.csv")
        self.semantic_match_threshold = semantic_match_threshold
        self.enable_semantic_match = enable_semantic_match
        self.syn_match_order = syn_match_order
        self.output_dir = output_dir

        # LLM API 配置（统一使用环境变量）/ LLM endpoint from the environment
        self.llm_api_url = os.getenv("OPENAI_URL")

        # 环境变量验证 / validate the configuration
        if not all([self.api_key, self.llm_api_url, self.model_version]):
            raise ValueError("missing API configuration; check the .env file")

        # 预加载 HPO 表 / preload the HPO table
        self.hpo_df = self._load_hpo_table()

    # ======================== 内部工具方法 / internal helpers ========================
    def _save_to_json(self, data: Dict, filename_prefix: str) -> Optional[str]:
        """内部方法：保存 JSON 文件（仅当 save_file=True 时调用）。
        Internal helper: write a JSON file; only called when save_file is true.
        """
        try:
            filename = f"{filename_prefix}.json"
            file_path = os.path.join(self.output_dir, filename)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            print(f"[hpo-analyzer] written to: {file_path}")
            return file_path
        except Exception as e:
            print(f"[hpo-analyzer] failed to write the file: {str(e)}")
            return None

    def _parse_synonyms_detail(self, syn_str: str) -> Dict[str, List[str]]:
        """内部方法：解析 synonyms_detail 为 {同义词类型: [文本]} 字典。
        Internal helper: parse the typed-synonym column into a type-to-texts dictionary.
        """
        syn_dict = defaultdict(list)
        if pd.isna(syn_str) or syn_str == '':
            return syn_dict
        for item in syn_str.split('||'):
            if '|' in item:
                text, typ = item.split('|', 1)
                text = text.strip().lower()
                typ = typ.strip()
                if typ in self.syn_match_order:
                    syn_dict[typ].append(text)
        return dict(syn_dict)

    def _parse_is_a(self, is_a_str: str) -> List[str]:
        """内部方法：解析 is_a 为父级 HPO ID 列表（保留以加载数据，但不用于匹配）。
        Internal helper: parse the is_a column; kept for completeness, unused in matching.
        """
        if pd.isna(is_a_str) or is_a_str == '':
            return []
        return [x.strip() for x in is_a_str.split('||')]

    def _load_hpo_table(self) -> Optional[pd.DataFrame]:
        """内部方法：加载 HPO 表 / internal helper: load the structured HPO table."""
        try:
            hpo_df = pd.read_csv(self.hpo_csv_path, encoding='utf-8')
            hpo_df['synonyms'] = hpo_df['synonyms'].fillna('').astype(str).apply(
                lambda x: x.split(', ') if x.strip() else [])
            hpo_df['match_text'] = hpo_df['match_text'].fillna('').astype(str).str.lower()
            hpo_df['english_name_lower'] = hpo_df['english_name'].fillna('').astype(str).str.lower()
            hpo_df['synonyms_detail'] = hpo_df['synonyms_detail'].fillna('').astype(str).apply(
                self._parse_synonyms_detail)
            hpo_df['is_a'] = hpo_df['is_a'].fillna('').astype(str).apply(self._parse_is_a)
            if 'match_text_exact' in hpo_df.columns:
                hpo_df['match_text_exact'] = hpo_df['match_text_exact'].fillna('').astype(str).str.lower()

            # 处理 xref 和 definition 列 / normalise the reference and definition columns
            hpo_df['xref'] = hpo_df['xref'].fillna('').astype(str)
            hpo_df['definition'] = hpo_df['definition'].fillna('').astype(str)

            print(f"[hpo-analyzer] HPO table loaded, {len(hpo_df)} terms")
            return hpo_df
        except FileNotFoundError:
            print(f"[hpo-analyzer] ERROR: HPO table not found: {self.hpo_csv_path}")
            return None
        except Exception as e:
            print(f"[hpo-analyzer] failed to load the HPO table: {str(e)}")
            return None

    # ======================== 实体提取方法 / entity extraction ========================
    def _extract_phenotype_by_llm(self, text: str, save_file: bool = False) -> List[Tuple[str, str]]:
        """内部方法：调用大模型提取表型实体。
        提示词为论文 Prompt S1 的英文版（对应 prompts/S1_phenotype_extraction.txt）。

        Internal helper: LLM-based entity extraction. The prompt is the English variant of
        Prompt S1 (see prompts/S1_phenotype_extraction.txt).
        """
        if not self.api_key.strip():
            raise ValueError("API key not configured; check the .env file")

        # 提示词为论文 Prompt S1 的英文版（对应 prompts/S1_phenotype_extraction.txt）；
        # 示例段中的中文临床文本是示例数据，输出为"原始表述 + 英文术语"对，属输出契约
        # English variant of Prompt S1 (see prompts/S1_phenotype_extraction.txt). The Chinese text in
        # the examples is sample data; the output contract is an "original wording + English term" pair.
        prompt = f"""
You are a medical phenotype-extraction specialist. Perform only the phenotype-extraction task below, strictly following the stated steps, with no action outside them:

1. Translation: From a clinical-domain perspective, translate Chinese medical expressions in the input into standard English (keep English expressions already in English; do not translate them twice).
2. Extraction: Extract ONLY entities that belong to the PATIENT and are relevant to the Human Phenotype Ontology (HPO), including symptoms, signs, morphological abnormalities and diseases; filter out all non-HPO content. Exclude non-patient information such as family history at the extraction level.
3. Initial screening: Remove entities with fewer than 2 characters; if none remain, proceed directly to step 7.
4. Semantic deduplication and merging: apply semantic-equivalence de-duplication to the screened entities, retaining the most canonical original wording.
5. Term mapping: map each entity to the closest standard HPO English term; each original entity maps to exactly one standard term.
6. Output format: Return ONLY a JSON array in the form [["original entity 1","English term 1"],["original entity 2","English term 2"]], with no extra text, punctuation or comments.
7. If no eligible entity remains after the above steps, output exactly [["",""]].

Input text:
{text}

Reference examples (the Chinese text below is example data; the output keeps the original wording paired with the English HPO term):

Example 1
Input:
患者，男；6岁；家族遗传病史：父亲和爷爷都患有糖尿病，母亲患白内障；
患者基本信息：糖尿病，主要症状：癫痫发作、身材矮、发育迟缓、发育慢，尿道下裂、眼球震颤、甲状腺功能减退、脑积水、肥胖，看不清东西，吃不下饭，poor memory，Short stature，无药物过敏史。
Output:
[["糖尿病","Diabetes mellitus"],["癫痫发作","Epileptic seizure"],["发育迟缓","Global developmental delay"],["尿道下裂","Hypospadias"],["眼球震颤","Nystagmus"],["甲状腺功能减退","Hypothyroidism"],["脑积水","Hydrocephalus"],["肥胖","Obesity"],["看不清东西","Visual impairment"],["吃不下饭","Anorexia"],["poor memory","Impaired memory"],["身材矮","Short stature"]]

Example 2
Input:
患者，女；8岁；家族遗传病史：父亲患有青光眼；
患者基本信息：无药物过敏史
Output:
[["",""]]
""".strip()

        try:
            # 统一初始化客户端 / single client construction
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.llm_api_url
            )

            # 统一调用参数 / single call configuration
            response = client.chat.completions.create(
                model=self.model_version,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                top_p=0.1,
            )
            llm_output = response.choices[0].message.content
            # 可选保存原始输出 / optionally dump the raw output
            if save_file:
                print("\n=== raw LLM output ===")
                print(llm_output)
                self._save_to_json(
                    data={"raw_output": llm_output, "input_text": text.strip()},
                    filename_prefix="llm_raw_output"
                )

            # 解析并过滤有效实体 / parse and keep only non-empty pairs
            json_entity_pairs = json.loads(llm_output)
            valid_entities = [
                (orig.strip(), en.strip())
                for orig, en in json_entity_pairs
                if orig.strip() and en.strip()
            ]
            return valid_entities

        except Exception as e:
            raise RuntimeError(f"LLM call failed: {str(e)}")

    # ======================== HPO 匹配核心方法 / HPO matching ========================
    def _match_entity_to_hpo(self, entity_en_term: str) -> Optional[Dict]:
        """内部方法：单实体匹配到 HPO（按名称与同义词匹配）。
        Internal helper: match one English term onto HPO by name and then by synonym.
        """
        clean_term = re.sub(r'\s+', ' ', entity_en_term.lower().strip())
        if not clean_term:
            return None

        # 步骤1：英文名完全匹配 / step 1: exact English name
        name_exact_mask = self.hpo_df['english_name_lower'] == clean_term
        name_exact_matches = self.hpo_df[name_exact_mask]
        if not name_exact_matches.empty:
            match_row = name_exact_matches.iloc[0]
            return {
                'hpo_id': match_row['hpo_id'],
                'hpo_english_name': match_row['english_name'],
                'match_type': 'exact_name',
                'match_score': 1.0,
                'synonym_type': None,
                'xref': match_row['xref'],
                'definition': match_row['definition']
            }

        # 步骤2：按优先级匹配同义词 / step 2: synonym lookup in priority order
        for syn_type in self.syn_match_order:
            syn_mask = self.hpo_df['synonyms_detail'].apply(lambda x: clean_term in x.get(syn_type, []))
            syn_matches = self.hpo_df[syn_mask]
            if not syn_matches.empty:
                match_row = syn_matches.iloc[0]
                return {
                    'hpo_id': match_row['hpo_id'],
                    'hpo_english_name': match_row['english_name'],
                    'match_type': 'exact_synonym',
                    'match_score': 0.95,
                    'synonym_type': syn_type,
                    'xref': match_row['xref'],
                    'definition': match_row['definition']
                }

        # 步骤3：语义模糊匹配（全库检索）/ step 3: fuzzy match over the whole table
        if self.enable_semantic_match:
            similarity_scores = []
            for idx, row in self.hpo_df.iterrows():
                name_similarity = fuzz.token_sort_ratio(clean_term, row['english_name_lower'])
                syn_similarity = max([fuzz.token_sort_ratio(clean_term, s.lower()) for s in row['synonyms']]) if row['synonyms'] else 0
                max_similarity = max(name_similarity, syn_similarity)
                if max_similarity >= self.semantic_match_threshold:
                    similarity_scores.append({
                        'idx': idx,
                        'similarity': max_similarity,
                        'hpo_id': row['hpo_id'],
                        'hpo_english_name': row['english_name'],
                        'xref': row['xref'],
                        'definition': row['definition']
                    })

            if similarity_scores:
                bestMatch = max(similarity_scores, key=lambda x: x['similarity'])
                matchScore = round(bestMatch['similarity'] / 100, 2)
                return {
                    'hpo_id': bestMatch['hpo_id'],
                    'hpo_english_name': bestMatch['hpo_english_name'],
                    'match_type': 'semantic',
                    'match_score': matchScore,
                    'synonym_type': None,
                    'xref': bestMatch['xref'],
                    'definition': bestMatch['definition']
                }

        return None

    def _batch_match_entities(self, extracted_entities: List[Tuple[str, str]], save_file: bool = False) -> Dict:
        """内部方法：批量匹配实体 / internal helper: batch matching."""
        match_results = {
            'matched_entities': [],
            'unmatched_entities': [],
            'total_entities': len(extracted_entities),
            'matched_count': 0,
            'match_rate': 0.0
        }

        for orig_entity, en_entity in extracted_entities:
            match_info = self._match_entity_to_hpo(en_entity)
            if match_info:
                match_results['matched_entities'].append({
                    'original_entity': orig_entity,
                    'english_term': en_entity,
                    'hpo_id': match_info['hpo_id'],
                    'hpo_english_name': match_info['hpo_english_name'],
                    'match_type': match_info['match_type'],
                    'match_score': match_info['match_score'],
                    'synonym_type': match_info['synonym_type'],
                    'authoritative_citation': match_info['xref'],
                    'term_description': match_info['definition']
                })
                match_results['matched_count'] += 1
            else:
                match_results['unmatched_entities'].append({
                    'original_entity': orig_entity,
                    'english_term': en_entity,
                    # 该字段会进入下游 JSON，沿用中文表述 / this field reaches downstream JSON and stays Chinese
                    'reason': '未在HPO表中找到匹配的术语'
                })

        # 计算匹配率 / compute the match rate
        if match_results['total_entities'] > 0:
            match_results['match_rate'] = round(match_results['matched_count'] / match_results['total_entities'], 4)

        # 打印统计信息 / statistics
        print("=== entity matching summary ===")
        print(f"total entities : {match_results['total_entities']}")
        print(f"matched        : {match_results['matched_count']}")
        print(f"unmatched      : {len(match_results['unmatched_entities'])}")
        print(f"match rate     : {match_results['match_rate'] * 100}%\n")

        # 可选保存匹配结果 / optionally persist the matching output
        if save_file:
            self._save_to_json(data=match_results, filename_prefix="hpo_matching_result")
            self._save_to_json(
                data={
                    "input_text": self._input_text,
                    "extracted_entities": [list(pair) for pair in extracted_entities],
                    "entity_count": len(extracted_entities)
                },
                filename_prefix="extracted_phenotype_entities"
            )

        return match_results

    # ======================== 对外核心调用方法 / public entry point ========================
    def process(self, text: str, save_file: bool = False) -> str:
        """
        对外暴露的核心方法：处理自由文本，返回匹配后的 JSON 格式数据。
        Public entry point: process free text and return the matching result as JSON.

        :param text: 输入的自由文本（临床文本）/ clinical free text
        :param save_file: 是否保存文件，默认 False / persist intermediate files
        :return: 匹配结果的 JSON 格式字符串 / JSON string
        """
        # 缓存输入文本（用于保存文件）/ cache the input for optional dumps
        self._input_text = text

        # 1. 检查 HPO 表是否加载成功 / ensure the table is loaded
        if self.hpo_df is None:
            raise RuntimeError("the HPO table failed to load; matching cannot run")

        # 2. 提取表型实体 / extract phenotypes
        print("=== extracting phenotype entities ===")
        extracted_entities = self._extract_phenotype_by_llm(text, save_file=save_file)
        if not extracted_entities:
            print("\nno valid phenotype entity extracted")
            return json.dumps({
                "error": "未提取到有效表型实体",
                "matched_entities": [],
                "unmatched_entities": [],
                "total_entities": 0,
                "matched_count": 0,
                "match_rate": 0.0
            }, ensure_ascii=False, indent=4)

        # 3. 批量匹配 HPO / batch matching
        print("=== batch matching onto HPO ===")
        match_results = self._batch_match_entities(extracted_entities, save_file=save_file)

        # 4. 转换为 JSON 字符串返回 / serialise the result
        return json.dumps(match_results, ensure_ascii=False, indent=4)


# ======================== 调用示例 / usage example ========================
if __name__ == "__main__":
    # 1. 初始化匹配器（传入必填的 API 密钥）/ build the matcher with an explicit key
    matcher = HPOEntityMatcher(
        api_key="",  # 替换为实际密钥 / insert your key
        model_version="",
        hpo_csv_path="./hpo_structured_table.csv",
        semantic_match_threshold=75
    )

    # 2. 输入自由文本 / free-text input
    input_text = """
    Intermittent nystagmus
    """

    # 3. 处理文本（默认不保存文件）/ run the pipeline
    result_json = matcher.process(
        text=input_text,
        save_file=False  # 可选：改为 True 保存文件 / set True to persist files
    )

    # 4. 输出结果（JSON 格式）/ print the result
    print("\n=== final matching result (JSON) ===")
    print(result_json)
