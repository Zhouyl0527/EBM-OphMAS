# Copyright (c) 2026 Jian Wu, Yulin Zhou, Zhike Han, and Ningli Wang
# Henan Academy of Innovations in Medical Science; Hangzhou City University; Zhejiang University Zhongyuan Institute
# SPDX-License-Identifier: Apache-2.0
# P02_Knowledge_Tools/P2_1_Knowledge_Retriever/Web/web_DuckDuckGo.py
import json
import requests
import time
from typing import Optional, Dict, List
from bs4 import BeautifulSoup
import re
import os

# `ddgs` 为可选依赖：仅在真正执行网页检索时导入，缺失时模块其余功能不受影响。
# `ddgs` is an optional dependency, imported only when a web search actually runs; the rest of
# the module works without it.
try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - 依赖未安装时给出明确提示 / explicit hint when missing
    DDGS = None

class DuckDuckGoSearcher:
    """DuckDuckGo 搜索工具包（支持网页内容获取 + JSON 标准化输出）。
    DuckDuckGo wrapper with optional page-content fetching and JSON output.
    """

    def __init__(self):
        """初始化搜索器（无需前置参数，调用时传参）。
        Initialise the searcher; every option is passed per call.
        """
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        }

    def _fetch_webpage_content(self, url: str, timeout: int = 10, max_content_length: int = 5000) -> Optional[str]:
        """
        内部方法：获取并清理网页内容。
        Internal helper: download a page and return cleaned text.

        Args:
            url: 网页 URL / page URL
            timeout: 超时时间（秒）/ request timeout in seconds
            max_content_length: 内容最大长度 / maximum characters kept

        Returns:
            清理后的纯文本内容，失败返回 None / cleaned text, or None on failure
        """
        try:
            response = requests.get(url, headers=self.headers, timeout=timeout)
            response.raise_for_status()

            # 智能检测编码 / detect the charset
            encoding = self._detect_encoding(response)
            # 解码内容 / decode the payload
            content = self._decode_content(response.content, encoding)

            # 解析并清理 HTML / parse and prune the DOM
            soup = BeautifulSoup(content, 'html.parser')
            # 移除无关元素 / drop non-content elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside',
                                 'iframe', 'noscript', 'form', 'button', 'input']):
                element.decompose()

            # 提取纯文本并过滤 / extract plain text
            text = soup.get_text(separator='\n', strip=True)
            clean_text = self._clean_text(text, max_content_length)

            return clean_text

        except requests.exceptions.Timeout:
            print(f"[web] timeout: {url}")
            return None
        except requests.exceptions.ConnectionError:
            print(f"[web] connection failed: {url}")
            return None
        except requests.exceptions.HTTPError as e:
            print(f"[web] HTTP error ({e.response.status_code}): {url}")
            return None
        except Exception as e:
            print(f"[web] fetch failed: {url} - {str(e)[:100]}")
            return None

    def _detect_encoding(self, response: requests.Response) -> str:
        """内部方法：检测网页编码。
        Internal helper: detect the response charset.
        """
        encoding = response.encoding
        if encoding is None or encoding.lower() == 'iso-8859-1':
            # 从响应头检测 / read the Content-Type header
            content_type = response.headers.get('content-type', '').lower()
            charset_match = re.search(r'charset\s*=\s*([\w-]+)', content_type)
            if charset_match:
                encoding = charset_match.group(1)
            else:
                # 从 HTML meta 标签检测 / fall back to the meta tag
                content_start = response.content[:1000].decode('latin-1', errors='ignore')
                meta_match = re.search(r'<meta[^>]*charset\s*=\s*["\']?([\w-]+)["\']?', content_start, re.IGNORECASE)
                encoding = meta_match.group(1) if meta_match else 'utf-8'
        return encoding

    def _decode_content(self, content: bytes, encoding: str) -> str:
        """内部方法：多编码兼容解码。
        Internal helper: decode with a chain of candidate charsets.
        """
        try:
            return content.decode(encoding, errors='ignore')
        except Exception:
            # 备选编码尝试 / try the usual fallbacks
            for enc in ['utf-8', 'gbk', 'gb2312', 'iso-8859-1']:
                try:
                    return content.decode(enc, errors='ignore')
                except Exception:
                    continue
            return content.decode('utf-8', errors='ignore')

    def _clean_text(self, text: str, max_length: int) -> str:
        """内部方法：清理文本（过滤短行、截断长度）。
        Internal helper: drop very short lines, collapse blank lines and truncate.
        """
        lines = []
        for line in text.split('\n'):
            line = line.strip()
            if line and len(line) > 10:
                lines.append(line)

        # 保留行级单个换行，仅清理连续换行 / keep single breaks, collapse repeats
        clean_text = '\n'.join(lines)
        clean_text = re.sub(r'\n{2,}', '\n', clean_text)  # 把 2 个及以上 \n 替换成 1 个 / collapse runs of newlines
        clean_text = re.sub(r'\r+', '', clean_text)       # 清理 \r / strip carriage returns

        if len(clean_text) > max_length:
            clean_text = clean_text[:max_length] + "...[content truncated]"
        return clean_text

    def search(
            self,
            query: str,
            top_n: int = 5,
            fetch_content: bool = True,
            content_timeout: int = 15,
            save_json: bool = True,
            filename: Optional[str] = None,
            max_content_length: int = 5000
    ) -> Dict:
        """
        核心方法：DuckDuckGo 搜索并返回结构化结果。
        Core method: run a DuckDuckGo search and return a structured result.

        Args:
            query: 搜索关键词（必填）/ search terms, required
            top_n: 返回结果数量，默认 5 / number of results
            fetch_content: 是否获取网页内容，默认 True / fetch page content
            content_timeout: 内容获取超时时间，默认 15 秒 / per-page timeout
            save_json: 是否保存为 JSON 文件，默认 True / persist the output
            filename: 自定义 JSON 文件名，None 则自动生成 / output filename
            max_content_length: 网页内容最大长度，默认 5000 字符 / per-page character cap

        Returns:
            标准化 JSON 格式的搜索结果字典 / result dictionary
        """
        # 参数校验 / argument validation
        if not query:
            raise ValueError("the search query must not be empty")
        if top_n < 1 or top_n > 20:
            raise ValueError("top_n must lie between 1 and 20")
        if max_content_length < 100:
            raise ValueError("max_content_length must be at least 100 characters")
        if DDGS is None:
            raise RuntimeError("web search dependency missing: run `pip install ddgs` (see requirements.txt)")

        print(f"[web] searching: {query}")
        print(f"[web] top_n: {top_n} | fetch content: {fetch_content} | save json: {save_json}")
        print("=" * 60)

        results: List[Dict] = []
        try:
            # 调用 DuckDuckGo 搜索 / issue the query
            with DDGS() as ddgs:
                for i, item in enumerate(ddgs.text(query, max_results=top_n), 1):
                    result = {
                        "title": item.get('title', '').strip(),
                        "url": item.get('href', '').strip(),
                        "source": "DuckDuckGo",
                        "rank": i,
                        "snippet": item.get('body', '')[:300] if item.get('body') else '',
                        "content": "",
                        "content_length": 0,
                        "content_fetched": False,
                        "content_error": ""
                    }
                    results.append(result)

            # 构建元数据 / build the metadata block
            metadata = {
                "query": query,
                "search_engine": "DuckDuckGo",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "results_count": len(results),
                "fetch_content": fetch_content,
                "content_timeout": content_timeout,
                "max_content_length": max_content_length,
                "status": "success" if results else "no_results",
                "content_success_rate": "0/0"
            }

            # 无结果处理 / empty-result branch
            if not results:
                print("[web] no result returned")
                result_data = {"metadata": metadata, "results": []}
                if save_json:
                    self._save_json(result_data, filename, query)
                return result_data

            print(f"[web] {len(results)} result(s) found")

            # 获取网页内容（若开启）/ optional content fetching
            successful_fetches = 0
            if fetch_content:
                print("\n[web] fetching page content...")
                for i, result in enumerate(results, 1):
                    if not result['url']:
                        result['content_error'] = "empty URL"
                        print(f"  [{i}/{len(results)}] {result['title'][:50]}... (empty URL)")
                        continue

                    print(f"  [{i}/{len(results)}]  {result['title'][:50]}...")
                    content = self._fetch_webpage_content(
                        result['url'],
                        timeout=content_timeout,
                        max_content_length=max_content_length
                    )

                    if content:
                        result['content'] = content
                        result['content_length'] = len(content)
                        result['content_fetched'] = True
                        successful_fetches += 1
                        print(f"     ok ({len(content)} characters)")
                    else:
                        result['content_error'] = "fetch failed"
                        print(f"     failed")

                    # 延迟避免请求过快 / throttle to avoid rate limiting
                    if i < len(results):
                        time.sleep(1)

                # 更新内容成功率 / record the success rate
                metadata["content_success_rate"] = f"{successful_fetches}/{len(results)}"
                print(f"\n[web] content fetched: {successful_fetches}/{len(results)}")

            # 组装最终结果 / assemble the payload
            result_data = {"metadata": metadata, "results": results}

            # 保存 JSON 文件（仅当 save_json=True 时执行）/ persist when requested
            if save_json:
                self._save_json(result_data, filename, query)
            else:
                print("\n[web] JSON not saved (save_json=False)")

            return result_data

        except Exception as e:
            error_msg = str(e)[:200]
            print(f"\n[web] search failed: {error_msg}")
            # 错误结果封装 / wrap the error in the standard shape
            result_data = {
                "metadata": {
                    "query": query,
                    "search_engine": "DuckDuckGo",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "results_count": 0,
                    "fetch_content": fetch_content,
                    "status": "error",
                    "error": error_msg
                },
                "results": []
            }
            # 即使出错，也按 save_json 参数决定是否保存错误结果
            # The error payload follows the same save_json policy.
            if save_json:
                self._save_json(result_data, filename, query)
            return result_data

    def _save_json(self, result_data: Dict, filename: Optional[str], query: str) -> None:
        """内部方法：保存 JSON 文件（自动生成个性化文件名）。
        Internal helper: write the JSON file, deriving a filename when none is given.
        """
        if filename is None:
            # 生成安全文件名（替换特殊字符）/ sanitise the query into a filename
            safe_query = re.sub(r'[^\w\-_\. ]', '_', query)[:50]
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            content_flag = "_with_content" if result_data['metadata']['fetch_content'] else "_no_content"
            filename = f"ddg_search_{safe_query}{content_flag}_{timestamp}.json"

        # 确保文件名以 .json 结尾 / enforce the .json suffix
        if not filename.endswith('.json'):
            filename += '.json'

        # 保存文件 / write the file
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

        print(f"\n[web] result saved to: {os.path.abspath(filename)}")

    def print_summary(self, result_data: Dict, show_content_preview: bool = False) -> None:
        """
        打印搜索结果摘要（可视化）。
        Print a human-readable summary of a search result.

        Args:
            result_data: search 方法返回的结果字典 / payload returned by search
            show_content_preview: 是否显示内容预览 / include a content preview
        """
        metadata = result_data['metadata']
        results = result_data['results']

        print(f"\n{'=' * 60}")
        print(f" search summary")
        print(f"{'=' * 60}")
        print(f"query       : {metadata['query']}")
        print(f"engine      : {metadata['search_engine']}")
        print(f"timestamp   : {metadata['timestamp']}")
        print(f"results     : {metadata['results_count']}")
        print(f"fetch content: {metadata.get('fetch_content', False)}")
        if metadata.get('fetch_content'):
            print(f"content ok  : {metadata.get('content_success_rate', 'N/A')}")
        print(f"status      : {metadata['status']}")

        if results:
            print(f"\n result list ({len(results)}):")
            for i, item in enumerate(results, 1):
                print(f"\n{i}. {item['title']}")
                print(f"   url     : {item['url']}")
                if item.get('snippet'):
                    print(f"   snippet : {item['snippet'][:150]}...")
                if item.get('content_fetched'):
                    print(f"   content : fetched ({item['content_length']} characters)")
                    if show_content_preview and item.get('content'):
                        print(f"   preview : {item['content'][:200]}...")
                elif item.get('content_error'):
                    print(f"   content : {item['content_error']}")
        print(f"{'=' * 60}")

def main(
    query: Optional[str] = None,
    top_n: int = 5,
    fetch_content: bool = True,
    save_json: bool = False,       # 控制是否保存文件（默认 False）/ persist the output
    max_content_length: int = 5000 # 控制内容最大长度（默认 5000）/ per-page character cap
):
    """
    主函数：支持传参控制所有核心配置，兼容手动输入。
    Entry function: every option is overridable; falls back to interactive input.

    Args:
        query: 搜索关键词（必填，None 则手动输入）/ search terms
        top_n: 返回结果数量，默认 5（1-20）/ number of results
        fetch_content: 是否获取网页内容，默认 True / fetch page content
        save_json: 是否保存为 JSON 文件，默认 False / persist the output
        max_content_length: 网页内容最大长度，默认 5000 字符（≥100）/ per-page character cap
    """
    # 初始化搜索器 / build the searcher
    searcher = DuckDuckGoSearcher()

    # 执行搜索（传递所有参数）/ run the search
    result_data = searcher.search(
        query=query,
        top_n=top_n,
        fetch_content=fetch_content,
        content_timeout=20,
        save_json=save_json,
        max_content_length=max_content_length
    )

    # 打印摘要 / print the summary
    searcher.print_summary(result_data, show_content_preview=True)

if __name__ == "__main__":
    # 示例1：传参模式 - 不保存 JSON 文件（核心需求）
    # Example 1: explicit arguments, no JSON written (the common case).
    # main(
    #     query="glaucoma",
    #     top_n=5,
    #     fetch_content=True,
    #     save_json=False,
    #     max_content_length=3000
    # )

    # 示例2：传参模式 - 保存 JSON 文件 / Example 2: persist the JSON output.
    # print("\n===== example 2: explicit arguments (save JSON) =====")
    # main(
    #      query="glaucoma",
    #      top_n=3,
    #      fetch_content=True,
    #      save_json=True,
    #      max_content_length=1000
    #  )

    # 示例3：手动输入模式（兼容原有逻辑）/ Example 3: interactive query input.
    # print("\n===== example 3: interactive input =====")
    # main()

    # 默认无自动执行（示例已注释，按需取消注释运行）
    # Nothing runs by default; uncomment an example when needed.
    pass
