# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
import requests
import json
from typing import List, Optional, Dict
from dataclasses import asdict, dataclass
import re
import time
import random
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==================== 核心配置 / core configuration ====================
# 打印控制参数：True=打开所有打印，False=关闭所有打印（一键控制）
# Verbosity switch: True prints everything, False silences all output.
VERBOSE = True
# PubMed API 请求配置 / PubMed request pacing
MIN_REQUEST_INTERVAL = 0.3
REQUEST_INTERVAL_RANGE = (0.3, 0.8)
RETRY_CONFIG = {
    "total": 2,
    "backoff_factor": 1,
    "status_forcelist": [429, 500, 502, 503, 504]
}
SEARCH_MULTIPLIER_DEFAULT = 3
PUBMED_MAX_BATCH = 500

# GRADE 分级配置
# GRADE configuration. The level labels ("高"/"中"/"低"/"极低"/"临床指南/专家共识") and the rule
# names below are part of the reporting data contract: they are copied verbatim into
# grade_level / grade_reason and consumed by the downstream report modules.
GRADE_WEIGHT_MAP = {"高": 1.0, "中": 0.7, "低": 0.3, "极低": 0.1}
GRADE_LEVEL_ORDER = ["极低", "低", "中", "高"]
ENABLE_GRADE_FILTER = False
MIN_GRADE_FOR_RETURN = "极低"

STUDY_TYPE_RULES = [
    {
        "name": "系统评价/Meta分析",
        "keywords": ["meta-analysis", "systematic review", "meta分析", "系统评价", "荟萃分析"],
        "pub_types": ["Meta-Analysis", "Systematic Review"],
        "initial_level": "高",
        "can_upgrade": False,
        "can_downgrade": True
    },
    {
        "name": "随机对照试验RCT",
        "keywords": ["randomized controlled trial", "rct", "随机对照试验", "随机双盲", "安慰剂对照"],
        "pub_types": ["Randomized Controlled Trial", "Clinical Trial"],
        "initial_level": "高",
        "can_upgrade": False,
        "can_downgrade": True
    },
    {
        "name": "观察性研究",
        "keywords": ["cohort study", "case-control study", "队列研究", "病例对照研究", "横断面研究",
                     "cross-sectional study"],
        "pub_types": ["Cohort Study", "Case-Control Study", "Observational Study"],
        "initial_level": "低",
        "can_upgrade": True,
        "can_downgrade": True
    },
    {
        "name": "临床指南/专家共识",
        "keywords": ["guideline", "consensus", "指南", "专家共识", "临床路径", "clinical practice guideline"],
        "pub_types": ["Practice Guideline", "Consensus Development Conference"],
        "initial_level": "无",
        "can_upgrade": False,
        "can_downgrade": False,
        "is_guideline": True
    },
    {
        "name": "病例报告/系列",
        "keywords": ["case report", "case series", "病例报告", "病例系列"],
        "pub_types": ["Case Reports"],
        "initial_level": "极低",
        "can_upgrade": False,
        "can_downgrade": False
    },
    {
        "name": "叙述性综述",
        "keywords": ["review", "综述", "narrative review"],
        "pub_types": ["Review"],
        "initial_level": "极低",
        "can_upgrade": False,
        "can_downgrade": False
    }
]

DOWNGRADE_RULES = [
    {
        "name": "研究自身缺陷（高偏倚风险）",
        "keywords": ["high risk of bias", "高偏倚", "盲法未实施", "失访", "意向性分析", "提前终止试验",
                     "未报道阴性结果"],
        "severe_keywords": ["严重偏倚", "very high risk of bias", "大量失访", "完全未实施盲法"],
        "downgrade_severe": 1,
        "downgrade_very_severe": 2
    },
    {
        "name": "结果不一致性",
        "keywords": ["inconsistent results", "结果不一致", "异质性", "heterogeneity", "i²"],
        "severe_keywords": ["显著异质性", "significant heterogeneity", "i²>50%", "结果完全相反"],
        "downgrade_severe": 1,
        "downgrade_very_severe": 2
    },
    {
        "name": "证据间接性",
        "keywords": ["indirect comparison", "间接比较", "人群不匹配", "干预不匹配", "终点指标不匹配"],
        "severe_keywords": ["无直接对比", "完全间接比较", "人群与目标问题完全不符"],
        "downgrade_severe": 1,
        "downgrade_very_severe": 2
    },
    {
        "name": "结果不精确性",
        "keywords": ["样本量小", "small sample size", "置信区间宽", "wide confidence interval", "事件发生率低"],
        "severe_keywords": ["样本量极小", "置信区间跨过无效线", "事件发生率<1%"],
        "downgrade_severe": 1,
        "downgrade_very_severe": 2
    },
    {
        "name": "发表偏倚",
        "keywords": ["publication bias", "发表偏倚", "企业资助", "industry funded", "阴性结果未发表"],
        "severe_keywords": ["显著发表偏倚", "significant publication bias", "完全由药企资助"],
        "downgrade_severe": 1,
        "downgrade_very_severe": 2
    }
]

UPGRADE_RULES = [
    {
        "name": "大样本量且结果稳定",
        "condition": lambda sample_size: sample_size >= 1000,
        "upgrade_count": 1
    },
    {
        "name": "明确的剂量-反应关系",
        "keywords": ["dose-response", "剂量反应", "剂量效应", "剂量依赖"],
        "upgrade_count": 1
    },
    {
        "name": "偏倚倾向于削弱干预效果",
        "keywords": ["conservative bias", "保守偏倚", "偏倚削弱效应", "baseline risk higher in intervention group"],
        "upgrade_count": 1
    }
]

# 正则预编译（提速）/ precompiled patterns
SAMPLE_PATTERNS = [
    re.compile(r'(?:n=|n= |样本量|共|纳入|enrolled|included)\s*(\d+)\s*(例|眼|patients|subjects|eyes|cases)',
               re.IGNORECASE),
    re.compile(r'(\d+)\s*(例|眼|patients|subjects|eyes|cases)\s*(?:were|was|enrolled|included)', re.IGNORECASE)
]
TITLE_PATTERN = re.compile(r'<ArticleTitle[^>]*>(.*?)</ArticleTitle>', re.DOTALL)
ABSTRACT_PATTERN = re.compile(r'<AbstractText[^>]*>(.*?)</AbstractText>', re.DOTALL)
JOURNAL_PATTERN = re.compile(r'<Title[^>]*>(.*?)</Title>', re.DOTALL)
YEAR_PATTERN = re.compile(r'<Year>(\d{4})</Year>')
AUTHOR_PATTERN = re.compile(r'<LastName>([^<]+)</LastName>')
DOI_PATTERN = re.compile(r'<ArticleId IdType="doi">([^<]+)</ArticleId>')
PMID_PATTERN = re.compile(r'<PMID>(\d+)</PMID>')
PUBTYPE_PATTERN = re.compile(r'<PublicationType[^>]*>([^<]+)</PublicationType>')
HTML_TAG_PATTERN = re.compile(r'<[^>]+>')
MULTI_SPACE_PATTERN = re.compile(r'\s+')


@dataclass
class PaperAbstract:
    title: str = ""
    abstract: str = ""
    authors: List[str] = None
    journal: str = ""
    year: str = ""
    doi: Optional[str] = None
    source: str = ""
    url: Optional[str] = None
    # 以下默认值沿用中文表述，与下游报告契约一致
    # The Chinese defaults below are part of the reporting contract.
    grade_level: str = "未知"
    grade_weight: float = 0.0
    grade_reason: str = "无分级依据"
    study_type: str = "未知"
    sample_size: int = 0
    pub_types: List[str] = None
    is_guideline: bool = False

    def __post_init__(self):
        self.authors = self.authors or []
        self.pub_types = self.pub_types or []

    def to_dict(self) -> Dict:
        return asdict(self)


class SimpleAbstractRetriever:
    def __init__(self, verbose: bool = VERBOSE):
        self.pubmed_base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.session = self._init_requests_session()
        self.verbose = verbose  # 打印开关 / verbosity switch

    def _init_requests_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=RETRY_CONFIG["total"],
            backoff_factor=RETRY_CONFIG["backoff_factor"],
            status_forcelist=RETRY_CONFIG["status_forcelist"],
            allowed_methods=["GET"]
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.timeout = 15
        return session

    def _anti_crawl_delay(self):
        """防反爬延迟；仅在 verbose 打开时打印延迟信息。
        Polite delay between requests; the delay itself is logged only in verbose mode.
        """
        delay = max(random.uniform(*REQUEST_INTERVAL_RANGE), MIN_REQUEST_INTERVAL)
        time.sleep(delay)
        if self.verbose:
            print(f"  rate-limit delay: {delay:.2f}s")

    def _calc_grade_level(self, paper: PaperAbstract) -> PaperAbstract:
        """GRADE 分级核心逻辑。
        Core GRADE grading logic; the reason strings are part of the report contract.
        """
        initial_level = "极低"
        identified_type = "未知"
        can_upgrade = False
        can_downgrade = False
        is_guideline = False
        downgrade_total = 0
        upgrade_total = 0
        grade_reason = []
        title_lower = paper.title.lower()
        abstract_lower = paper.abstract.lower()
        full_text_lower = f"{title_lower} {abstract_lower}"
        pub_types_lower = [pt.lower() for pt in paper.pub_types]

        for rule in STUDY_TYPE_RULES:
            keyword_match = any(kw.lower() in full_text_lower for kw in rule["keywords"])
            pub_type_match = any(pt.lower() in pub_types_lower for pt in rule["pub_types"])
            if keyword_match or pub_type_match:
                identified_type = rule["name"]
                is_guideline = rule.get("is_guideline", False)
                if is_guideline:
                    paper.is_guideline = True
                    paper.study_type = identified_type
                    paper.grade_level = "临床指南/专家共识"
                    paper.grade_weight = 1.0
                    paper.grade_reason = "临床指南/专家共识，不纳入原始研究证据分级"
                    return paper
                initial_level = rule["initial_level"]
                can_upgrade = rule["can_upgrade"]
                can_downgrade = rule["can_downgrade"]
                grade_reason.append(f"初始等级：{initial_level}（研究类型：{identified_type}）")
                break
        if identified_type == "未知":
            grade_reason.append(f"初始等级：极低（研究类型：未知）")
        paper.study_type = identified_type

        # 提取样本量 / sample-size extraction
        sample_size = 0
        for pattern in SAMPLE_PATTERNS:
            sample_matches = pattern.findall(full_text_lower)
            if sample_matches:
                sample_nums = [int(m[0]) for m in sample_matches if 0 < int(m[0]) < 100000]
                if sample_nums:
                    sample_size = max(sample_nums)
                    break
        paper.sample_size = sample_size

        # 降级逻辑 / downgrade rules
        if can_downgrade:
            for rule in DOWNGRADE_RULES:
                very_severe = any(kw.lower() in full_text_lower for kw in rule["severe_keywords"])
                if very_severe:
                    downgrade_total += rule["downgrade_very_severe"]
                    grade_reason.append(f"降级{rule['downgrade_very_severe']}级：{rule['name']}")
                    continue
                severe = any(kw.lower() in full_text_lower for kw in rule["keywords"])
                if severe:
                    downgrade_total += rule["downgrade_severe"]
                    grade_reason.append(f"降级{rule['downgrade_severe']}级：{rule['name']}")
                    continue
            if sample_size > 0:
                if initial_level == "高" and sample_size < 50:
                    downgrade_total += 1
                    grade_reason.append("降级1级：RCT样本量不足50例")
                elif initial_level == "低" and sample_size < 100:
                    downgrade_total += 1
                    grade_reason.append("降级1级：观察性研究样本量不足100例")

        # 升级逻辑 / upgrade rules
        if can_upgrade:
            for rule in UPGRADE_RULES:
                if "condition" in rule and rule["condition"](sample_size):
                    upgrade_total += rule["upgrade_count"]
                    grade_reason.append(f"升级{rule['upgrade_count']}级：{rule['name']}")
                if "keywords" in rule and any(kw.lower() in full_text_lower for kw in rule["keywords"]):
                    upgrade_total += rule["upgrade_count"]
                    grade_reason.append(f"升级{rule['upgrade_count']}级：{rule['name']}")
        max_upgrade = GRADE_LEVEL_ORDER.index("高") - GRADE_LEVEL_ORDER.index(initial_level)
        upgrade_total = min(upgrade_total, max_upgrade)

        # 最终等级 / final level
        initial_idx = GRADE_LEVEL_ORDER.index(initial_level)
        final_idx = max(0, min(3, initial_idx - downgrade_total + upgrade_total))
        final_level = GRADE_LEVEL_ORDER[final_idx]
        paper.grade_level = final_level
        paper.grade_weight = GRADE_WEIGHT_MAP[final_level]
        paper.grade_reason = "; ".join(grade_reason)
        return paper

    def search_abstracts(self, query: str, max_results: int = 10,
                         search_multiplier: int = SEARCH_MULTIPLIER_DEFAULT,
                         save_file: bool = False, save_filename: str = "abstracts.json") -> List[Dict]:
        if self.verbose:
            print(f"[pubmed] query: '{query}'")
            target_fetch = search_multiplier * max_results
            print(f"  fetch window: {search_multiplier}x ({target_fetch} retrieved, {max_results} returned)")
            print("  querying PubMed...")

        # 构造眼科专属检索词 / restrict the query to ophthalmology
        ophthalmology_query = f"{query} AND (ophthalmology[MeSH Terms] OR eye[Title/Abstract] OR glaucoma[Title/Abstract] OR optic neuropathy[Title/Abstract] OR retina[Title/Abstract])"
        pubmed_abstracts = self._search_pubmed(ophthalmology_query, search_multiplier * max_results)

        # 去重 / de-duplicate
        unique_abstracts = self._deduplicate_abstracts(pubmed_abstracts)
        if self.verbose:
            print(f"  {len(unique_abstracts)} unique record(s) after de-duplication")

        # GRADE 过滤 / optional GRADE filter
        if ENABLE_GRADE_FILTER:
            min_level_index = GRADE_LEVEL_ORDER.index(MIN_GRADE_FOR_RETURN)
            filtered_abstracts = []
            for abs_obj in unique_abstracts:
                if abs_obj.is_guideline:
                    filtered_abstracts.append(abs_obj)
                    continue
                if GRADE_LEVEL_ORDER.index(abs_obj.grade_level) >= min_level_index:
                    filtered_abstracts.append(abs_obj)
            if self.verbose:
                print(f"  {len(filtered_abstracts)} record(s) after the GRADE filter")
        else:
            filtered_abstracts = unique_abstracts

        # 排序：指南优先，其次按证据权重 / guidelines first, then by evidence weight
        sorted_abstracts = sorted(filtered_abstracts, key=lambda x: (0 if x.is_guideline else 1, -x.grade_weight))
        final_abstracts = sorted_abstracts[:max_results]
        final_abstracts_dict = [abs_obj.to_dict() for abs_obj in final_abstracts]

        # 统计分级 / grade distribution
        if self.verbose:
            grade_dist = {"高": 0, "中": 0, "低": 0, "极低": 0, "临床指南/专家共识": 0}
            for abs_obj in final_abstracts:
                if abs_obj.grade_level in grade_dist:
                    grade_dist[abs_obj.grade_level] += 1
            print(f"  returning {len(final_abstracts_dict)} paper(s); GRADE distribution: {grade_dist}")

        # 保存文件 / persist when requested
        if save_file:
            self.save_abstracts(final_abstracts_dict, save_filename)
        return final_abstracts_dict

    def _search_pubmed(self, query: str, max_results: int) -> List[PaperAbstract]:
        abstracts = []
        try:
            retstart = 0
            batch_size = min(PUBMED_MAX_BATCH, max_results)
            all_pmids = []

            while retstart < max_results and len(all_pmids) < max_results:
                self._anti_crawl_delay()
                search_url = f"{self.pubmed_base}/esearch.fcgi"
                search_params = {
                    "db": "pubmed", "term": query, "retmax": batch_size,
                    "retstart": retstart, "retmode": "json", "sort": "relevance"
                }
                search_response = self.session.get(search_url, params=search_params)
                if search_response.status_code == 200:
                    search_data = search_response.json()
                    batch_pmids = search_data.get("esearchresult", {}).get("idlist", [])
                    if not batch_pmids:
                        break
                    all_pmids.extend(batch_pmids)
                    retstart += batch_size
                else:
                    if self.verbose:
                        print(f"    ESearch failed with status {search_response.status_code}")
                    break

            if all_pmids:
                all_pmids = all_pmids[:max_results]
                if self.verbose:
                    print(f"    {len(all_pmids)} ophthalmology record(s) found")

                self._anti_crawl_delay()
                fetch_url = f"{self.pubmed_base}/efetch.fcgi"
                fetch_params = {
                    "db": "pubmed", "id": ",".join(all_pmids), "retmode": "xml", "rettype": "abstract"
                }
                fetch_response = self.session.get(fetch_url, params=fetch_params)
                if fetch_response.status_code == 200:
                    abstracts = self._parse_pubmed_response(fetch_response.text)
                    if self.verbose:
                        print(f"    parsed and graded {len(abstracts)} abstract(s)")
        except Exception as e:
            if self.verbose:
                print(f"    PubMed search failed: {e}")
        return abstracts

    def _parse_pubmed_response(self, xml_text: str) -> List[PaperAbstract]:
        abstracts = []
        paper_blocks = re.split(r'<PubmedArticle>', xml_text)
        for block in paper_blocks[1:]:
            try:
                title = TITLE_PATTERN.search(block).group(1).strip() if TITLE_PATTERN.search(block) else ""
                abstract_text = ABSTRACT_PATTERN.search(block).group(1).strip() if ABSTRACT_PATTERN.search(
                    block) else ""
                if not (title and abstract_text):
                    continue

                journal = JOURNAL_PATTERN.search(block).group(1).strip() if JOURNAL_PATTERN.search(block) else ""
                year = YEAR_PATTERN.search(block).group(1) if YEAR_PATTERN.search(block) else ""
                authors = [a.strip() for a in AUTHOR_PATTERN.findall(block)[:5]]
                doi = DOI_PATTERN.search(block).group(1) if DOI_PATTERN.search(block) else None
                pmid = PMID_PATTERN.search(block).group(1) if PMID_PATTERN.search(block) else None
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None
                pub_types = PUBTYPE_PATTERN.findall(block)

                paper = PaperAbstract(
                    title=self._clean_text(title),
                    abstract=self._clean_text(abstract_text),
                    authors=authors, journal=journal, year=year,
                    doi=doi, source="pubmed", url=url, pub_types=pub_types
                )
                abstracts.append(self._calc_grade_level(paper))
            except Exception:
                continue
        return abstracts

    def _clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = HTML_TAG_PATTERN.sub(' ', text)
        text = MULTI_SPACE_PATTERN.sub(' ', text)
        return text.strip()

    def _deduplicate_abstracts(self, abstracts: List[PaperAbstract]) -> List[PaperAbstract]:
        seen_titles = set()
        unique_abstracts = []
        for abstract in abstracts:
            title_lower = abstract.title.lower()
            if title_lower and title_lower not in seen_titles:
                seen_titles.add(title_lower)
                unique_abstracts.append(abstract)
        return unique_abstracts

    def save_abstracts(self, abstracts: List[Dict], filename: str = "abstracts.json"):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(abstracts, f, ensure_ascii=False, indent=2)
        if self.verbose:
            print(f"abstracts written to {filename}")
        return filename

    def print_abstracts(self, abstracts: List[Dict], max_display: int = 5):
        """结果打印，由 verbose 控制。
        Console preview, gated by the verbose switch.
        """
        if not self.verbose:
            return
        print(f"\n{'=' * 80}")
        print(f"abstract preview (first {min(max_display, len(abstracts))}, graded with GRADE)")
        print(f"{'=' * 80}\n")
        for i, abstract in enumerate(abstracts[:max_display], 1):
            print(f"[{i}] {abstract['title']}")
            print(f"    journal: {abstract['journal']} | year: {abstract['year']} | GRADE: {abstract['grade_level']}")
            print(
                f"    study type: {abstract['study_type']} | n: {abstract['sample_size']} | weight: {abstract['grade_weight']}")
            print(f"    authors: {', '.join(abstract['authors'][:3])}" + (
                f" (+{len(abstract['authors']) - 3} more)" if len(abstract['authors']) > 3 else ""))
            print(f"    abstract: {abstract['abstract'][:200]}..." if len(
                abstract['abstract']) > 200 else f"    abstract: {abstract['abstract']}")
            print(f"    GRADE rationale: {abstract['grade_reason']}\n")


def main(query: Optional[str] = None, max_results: int = 10,
         search_multiplier: int = SEARCH_MULTIPLIER_DEFAULT,
         save_file: bool = False, save_filename: str = "abstracts.json",
         verbose: bool = VERBOSE) -> List[Dict]:
    """
    入口函数：检索 PubMed 摘要并完成 GRADE 分级。
    Entry point: retrieve PubMed abstracts and grade them.

    参数 / Args:
        query: PubMed 检索词，必填 / search terms
        max_results: 最终返回条数 / records returned
        search_multiplier: 抓取窗口倍数 / retrieval window multiplier
        save_file: 是否保存 JSON / persist the output
        save_filename: 输出文件名 / output filename
        verbose: 是否打印过程信息 / console verbosity
    """
    if query is None:
        raise ValueError("the `query` argument (PubMed search terms) is required")

    retriever = SimpleAbstractRetriever(verbose=verbose)
    abstracts_json = retriever.search_abstracts(
        query=query,
        max_results=max_results,
        search_multiplier=search_multiplier,
        save_file=save_file,
        save_filename=save_filename
    )

    if verbose and abstracts_json:
        retriever.print_abstracts(abstracts_json, max_display=5)
        print(f"\nsummary:")
        print(f"  retrieved window: {search_multiplier * max_results} | returned: {len(abstracts_json)}")
    elif verbose and not abstracts_json:
        print("no relevant abstract found")
    return abstracts_json


if __name__ == "__main__":
    # ==================== 使用方式 / usage ====================
    # 1. 打开打印（默认）/ verbose run
    # abstracts_json = main(query="glaucoma", max_results=10, search_multiplier=3, save_file=True, verbose=True)

    # 2. 关闭所有打印（静默运行，速度更快）/ silent run, faster
    # abstracts_json = main(query="glaucoma", max_results=10, search_multiplier=3, save_file=True, verbose=False)

    # 查看原始数据（可选）/ inspect the raw record
    # print(json.dumps(abstracts_json[:1], ensure_ascii=False, indent=2))

    # 默认无自动执行（示例已注释，按需取消注释运行）
    # Nothing runs by default; uncomment an example when needed.
    pass
