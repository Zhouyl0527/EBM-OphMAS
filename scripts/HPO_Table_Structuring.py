# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
"""
HPO 结构化表构建工具
HPO structured-table builder

功能：解析 hp.obo 文件，生成结构化 HPO 表（DataFrame/CSV）。
Purpose: parse hp.obo and produce a structured HPO table (DataFrame/CSV).

字段说明 / fields：synonyms_detail（区分 EXACT/RELATED / synonym type）、is_a（父级 HPO /
parent terms）、xref（外部引用 / external references）、definition（定义 / definition）
"""
import re
import obonet
import pandas as pd
from collections import defaultdict


def load_and_build_hpo_table(obo_path, save_csv_path=None):
    """
    解析 HP.obo 文件，构建结构化 HPO 表（保留更多权威信息）
    Parse hp.obo and build a structured HPO table that keeps the authoritative metadata.

    :param obo_path: hp.obo 文件路径 / path to hp.obo
    :param save_csv_path: 保存结构化表到 CSV 的路径 / where to write the structured CSV
    :return: 结构化的 HPO DataFrame / the structured HPO DataFrame

    列说明 / columns：
        - hpo_id: HPO 唯一标识（HP:xxxxxxx）/ unique HPO identifier
        - english_name: HPO 标准英文名称 / canonical English term
        - synonyms: 所有同义词文本（兼容原有逻辑，逗号分隔）/ all synonyms, comma separated
        - synonyms_detail: 区分类型的同义词（格式：文本|类型，多个用||分隔）/ typed synonyms
        - is_a: 父级 HPO ID 列表（||分隔）/ parent HPO identifiers
        - xref: 外部权威引用（如 UMLS，||分隔）/ external references such as UMLS
        - definition: HPO 术语定义（辅助语义理解）/ term definition
        - match_text: 合并名称+所有同义词的匹配文本（小写）/ name plus all synonyms, lower-cased
        - match_text_exact: 仅合并名称+EXACT 同义词的匹配文本（精准匹配用）/ name plus EXACT synonyms only
    """
    # 1. 解析 obo 文件（obonet 支持边/节点关系解析）
    # Parse the OBO file; obonet exposes both nodes and edges.
    print(f"[hpo-table] parsing HPO file: {obo_path}")
    graph = obonet.read_obo(obo_path)
    hpo_data = []

    # 正则规则：解析同义词类型（EXACT/RELATED），并用 xref 提取 UMLS
    # Regexes: synonym type (EXACT/RELATED/...) and external references such as UMLS.
    syn_pattern = re.compile(r'"([^"]+)"\s+(EXACT|RELATED|BROAD|NARROW)\s+')
    xref_pattern = re.compile(r'(UMLS:\w+|OMIM:\d+|ORPHA:\d+)')

    for node_id in graph.nodes():
        # 仅处理 HP 开头的节点（过滤无关节点）/ keep HPO terms only
        if not node_id.startswith('HP:'):
            continue

        node_attrs = graph.nodes[node_id]

        # 核心字段提取 / core fields
        hpo_name = node_attrs.get('name', '')
        raw_synonyms = node_attrs.get('synonym', [])  # 原始同义词列表 / raw synonym strings
        definition = node_attrs.get('def', '').replace('"', '').strip()

        # 2. 解析同义词（区分类型：EXACT/RELATED 等）
        # Parse synonyms and keep their type.
        clean_synonyms = []   # 仅文本，兼容原有 synonyms 字段 / text only
        synonyms_detail = []  # 文本+类型，用于加权匹配 / text plus type
        exact_synonyms = []   # 仅 EXACT，同义词用于精准匹配 / EXACT synonyms only
        for syn in raw_synonyms:
            syn_match = syn_pattern.search(syn)
            if syn_match:
                syn_text = syn_match.group(1).strip()
                syn_type = syn_match.group(2).strip()
                clean_synonyms.append(syn_text)
                synonyms_detail.append(f"{syn_text}|{syn_type}")
                if syn_type == 'EXACT':
                    exact_synonyms.append(syn_text)

        # 3. 解析父级 HPO ID（is_a 层级关系）
        # obonet 中 is_a 关系是"子→父"，通过 predecessors 获取父节点。
        # In obonet the is_a edge points from child to parent, so parents come from predecessors.
        parent_hpos = []
        for pred in graph.predecessors(node_id):
            if pred.startswith('HP:'):
                parent_hpos.append(pred)
        parent_hpos = list(set(parent_hpos))  # 去重 / deduplicate

        # 4. 解析外部权威引用（xref，用于交叉验证）
        # Parse external references used for cross-validation.
        xrefs = []
        raw_xrefs = node_attrs.get('xref', [])
        for xref in raw_xrefs:
            xref_match = xref_pattern.search(xref)
            if xref_match:
                xrefs.append(xref_match.group(1))
        xrefs = list(set(xrefs))  # 去重 / deduplicate

        # 5. 构建匹配文本 / build the matching strings
        match_text = (hpo_name + ' ' + ' '.join(clean_synonyms)).lower()
        match_text_exact = (hpo_name + ' ' + ' '.join(exact_synonyms)).lower()

        # 6. 组装数据 / assemble the row
        hpo_data.append({
            'hpo_id': node_id,
            'english_name': hpo_name,
            'synonyms': ', '.join(clean_synonyms),         # 兼容原有 CSV 格式 / legacy column
            'synonyms_detail': '||'.join(synonyms_detail),  # 区分类型的同义词 / typed synonyms
            'is_a': '||'.join(parent_hpos),                 # 父级 HPO ID / parent terms
            'xref': '||'.join(xrefs),                       # 外部权威引用 / external references
            'definition': definition,                       # HPO 术语定义 / definition
            'match_text': match_text,                       # 原有匹配文本 / general matching text
            'match_text_exact': match_text_exact            # 精准匹配文本 / exact matching text
        })

    # 7. 构建 DataFrame 并清洗 / build and tidy the DataFrame
    hpo_df = pd.DataFrame(hpo_data)
    # 重置索引，确保顺序 / reset the index to keep a stable order
    hpo_df = hpo_df.reset_index(drop=True)

    # 8. 保存为 CSV（列表类型字段用 || 分隔，便于后续还原）
    # Write the CSV; list fields use || so they can be restored later.
    if save_csv_path:
        hpo_df.to_csv(save_csv_path, index=False, encoding='utf-8')
        print(f"[hpo-table] structured HPO table written to: {save_csv_path}")

    print(f"[hpo-table] parsed {len(hpo_df)} valid HPO terms")
    return hpo_df


# 辅助函数：读取 CSV 后还原列表类型字段
# Helper: restore the list-typed fields after reading the CSV back.
def restore_hpo_list_fields(hpo_df):
    """
    还原 CSV 中被转为字符串的列表字段（synonyms_detail/is_a/xref）
    Restore the list-typed columns (synonyms_detail/is_a/xref) that a CSV round-trip flattened.

    :param hpo_df: 从 CSV 读取的 DataFrame / DataFrame read from the CSV
    :return: 还原后的 DataFrame / DataFrame with restored fields
    """
    # 还原 synonyms_detail 为字典 {EXACT: [], RELATED: []}
    # Restore synonyms_detail into a dictionary keyed by synonym type.
    def parse_syn_detail(syn_str):
        syn_dict = defaultdict(list)
        if pd.isna(syn_str) or syn_str == '':
            return syn_dict
        for item in syn_str.split('||'):
            if '|' in item:
                text, typ = item.split('|', 1)
                syn_dict[typ].append(text.strip())
        return dict(syn_dict)

    # 还原 is_a / xref 为列表 / restore is_a and xref into lists
    def parse_list_field(field_str):
        if pd.isna(field_str) or field_str == '':
            return []
        return [x.strip() for x in field_str.split('||')]

    # 应用还原逻辑 / apply the restore logic
    hpo_df['synonyms_detail'] = hpo_df['synonyms_detail'].apply(parse_syn_detail)
    hpo_df['is_a'] = hpo_df['is_a'].apply(parse_list_field)
    hpo_df['xref'] = hpo_df['xref'].apply(parse_list_field)
    # 还原原有 synonyms 为列表 / restore the legacy synonyms column
    hpo_df['synonyms'] = hpo_df['synonyms'].apply(lambda x: x.split(', ') if pd.notna(x) and x != '' else [])

    return hpo_df


# 测试入口 / manual test entry point
if __name__ == "__main__":
    # 配置路径（按需改为自己下载的 hp.obo 路径）/ configure paths for your local hp.obo
    HPO_OBO_PATH = "./hp.obo"
    SAVE_CSV_PATH = "./hpo_structured_table.csv"

    # 构建结构化表 / build the structured table
    hpo_df = load_and_build_hpo_table(HPO_OBO_PATH, save_csv_path=SAVE_CSV_PATH)

    # 读取 CSV 并还原列表字段 / read back and restore list fields
    hpo_df_from_csv = pd.read_csv(SAVE_CSV_PATH, encoding='utf-8')
    hpo_df_restored = restore_hpo_list_fields(hpo_df_from_csv)

    # 打印示例数据（展示扩展字段）/ print a three-row preview
    print("\n=== structured HPO table, first 3 rows ===")
    sample_cols = ['hpo_id', 'english_name', 'synonyms_detail', 'is_a', 'xref']
    print(hpo_df_restored[sample_cols].head(3).to_string())
