import os
import requests
import time
import warnings
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Union
import backoff
from ai_scientist.tools.base_tool import BaseTool

# --- ArXiv 领域代码：高纯度 ML 过滤 ---
def search_arxiv(query: str, result_limit: int = 10) -> Union[None, List[Dict]]:
    """从 ArXiv 检索高纯度 CS/AI 论文"""
    print(f"Using ArXiv fallback for query: {query}")
    
    # 强制在 AI/ML 相关分类中搜索
    categories = '(cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV OR cat:cs.NE)'
    clean_query = query.replace('"', '').replace("'", "")
    encoded_query = f"all:{clean_query} AND {categories}"
    
    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": encoded_query,
        "start": 0,
        "max_results": result_limit,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        
        # 解析 XML (ArXiv 特有格式)
        root = ET.fromstring(response.content)
        namespace = {'atom': 'http://www.w3.org/2005/Atom'}
        
        papers = []
        for entry in root.findall('atom:entry', namespace):
            title = entry.find('atom:title', namespace).text.strip().replace('\n', ' ')
            summary = entry.find('atom:summary', namespace).text.strip().replace('\n', ' ')
            published = entry.find('atom:published', namespace).text[:4] # 取年份
            paper_id = entry.find('atom:id', namespace).text.split('/abs/')[-1]
            
            authors = []
            for author in entry.findall('atom:author', namespace):
                name = author.find('atom:name', namespace).text
                authors.append({"name": name})

            papers.append({
                "title": title,
                "authors": authors,
                "venue": "ArXiv",
                "year": published,
                "abstract": summary,
                "citationCount": 0,  # ArXiv API 不直接提供引用数
                "paperId": paper_id
            })
        
        if papers:
            print(f"✅ ArXiv found {len(papers)} highly relevant AI papers.")
            return papers
        return None
    except Exception as e:
        print(f"ArXiv search failed: {e}")
        return None

# --- OpenAlex 领域代码：最后的底牌 ---
def restore_openalex_abstract(inv) -> str:
    if not inv: return ""
    words = []
    for word, positions in inv.items():
        for pos in positions: words.append((pos, word))
    return " ".join(word for _, word in sorted(words))

def search_openalex(query: str, result_limit: int = 10) -> Union[None, List[Dict]]:
    print("Using OpenAlex as last resort.")
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": result_limit,
        "filter": "concepts.id:c154945302", # 强制 AI 概念过滤
    }
    try:
        rsp = requests.get(url, params=params, timeout=20)
        data = rsp.json()
        results = data.get("results", [])
        if not results: return None
        
        papers = []
        for work in results:
            papers.append({
                "title": work.get("title", "Unknown"),
                "authors": [{"name": a['author']['display_name']} for a in work.get("authorships", []) if a.get('author')],
                "venue": (work.get("primary_location") or {}).get("source", {}).get("display_name", "Unknown"),
                "year": work.get("publication_year", "Unknown"),
                "abstract": restore_openalex_abstract(work.get("abstract_inverted_index")),
                "citationCount": work.get("cited_by_count", 0),
                "paperId": work.get("id")
            })
        return papers
    except: return None

class SemanticScholarSearchTool(BaseTool):
    def __init__(self, name="SearchSemanticScholar", description="...", max_results=10):
        super().__init__(name, description, [])
        self.max_results = max_results
        self.S2_API_KEY = os.getenv("S2_API_KEY")

    def use_tool(self, query: str) -> str:
        papers = self.search_for_papers(query)
        if not papers: return "No papers found."
        
        # --- Priority 2: 打印检索质量报告 ---
        print("\n" + "="*30 + " TOP RETRIEVED PAPERS " + "="*30)
        for i, p in enumerate(papers[:5]):
            print(f"[{i+1}] {p['title']} ({p['year']})")
        print("="*80 + "\n")
        
        return self.format_papers(papers)

    def search_for_papers(self, query: str) -> Optional[List[Dict]]:
        # 1. 尝试 Semantic Scholar (如果 Key 恢复了)
        if self.S2_API_KEY:
            # 此处省略具体 S2 实现逻辑，仅保留逻辑结构
            pass 

        # 2. 核心补丁：优先 arXiv 检索
        arxiv_results = search_arxiv(query, self.max_results)
        if arxiv_results: return arxiv_results

        # 3. 最后兜底：OpenAlex
        return search_openalex(query, self.max_results)

    def format_papers(self, papers: List[Dict]) -> str:
        res = []
        for i, p in enumerate(papers):
            res.append(f"{i+1}: {p['title']}. Year: {p['year']}.\nAbstract: {p['abstract'][:500]}...")
        return "\n\n".join(res)

# 保持全局函数兼容性
def search_for_papers(query, result_limit=10):
    tool = SemanticScholarSearchTool(max_results=result_limit)
    return tool.search_for_papers(query)