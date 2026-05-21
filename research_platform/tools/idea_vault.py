#!/usr/bin/env python3
"""
idea_vault.py
科研想法知识库 (RAG 记忆中枢)
"""

import json
from pathlib import Path
from typing import List, Dict, Any

class IdeaVault:
    def __init__(self, workspace_root: str = "~/research_platform"):
        self.vault_dir = Path(workspace_root).expanduser() / "workspace" / "knowledge_base"
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_file = self.vault_dir / "historical_ideas.jsonl"
        self.ideas: List[Dict[str, Any]] =[]
        self._load_db()

    def _load_db(self):
        if self.db_file.exists():
            with open(self.db_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            self.ideas.append(json.loads(line))
                        except Exception:
                            pass

    def add_ideas(self, new_ideas: List[Dict[str, Any]], session_id: str = "unknown"):
        """将成功过审的想法存入知识库"""
        with open(self.db_file, "a", encoding="utf-8") as f:
            for idea in new_ideas:
                idea_with_meta = idea.copy()
                idea_with_meta["_metadata"] = {"session_id": session_id}
                f.write(json.dumps(idea_with_meta, ensure_ascii=False) + "\n")
                self.ideas.append(idea_with_meta)

    def retrieve_similar_ideas(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """RAG 检索：从 MVP (最近K条) 升级到关键词匹配"""
        if not self.ideas:
            return[]
        
        # 简单关键词提取 (去除标点和短词停用词)
        query_words = set(query_text.lower().split())
        query_words = {w for w in query_words if len(w) > 3}
        
        if not query_words:
            # Fallback：如果没有有效关键词，返回最近 K 条
            return self.ideas[-top_k:]
        
        # 计算相似度分数
        scored_ideas =[]
        for idea in self.ideas:
            idea_text = " ".join([
                str(idea.get("Title", idea.get("Name", ""))),
                str(idea.get("Description", idea.get("Experiment", ""))),
                str(idea.get("Method", ""))
            ]).lower()
            
            # 计算匹配关键词数
            matches = sum(1 for w in query_words if w in idea_text)
            
            if matches > 0:
                scored_ideas.append((matches, idea))
        
        # 按相似度排序，返回最相关的 top_k
        if scored_ideas:
            scored_ideas.sort(key=lambda x: x[0], reverse=True)
            return[idea for _, idea in scored_ideas[:top_k]]
        else:
            return self.ideas[-top_k:]

    def get_avoid_ideas_summary(self, max_ideas: int = 10) -> str:
        """
        生成一段摘要：告诉 AI Scientist 哪些历史 idea 不能重复。
        用于注入 generation prompt。
        """
        if not self.ideas:
            return ""

        recent_ideas = self.ideas[-max_ideas:]

        summary = "🚫 PREVIOUSLY ACCEPTED IDEAS — DO NOT REPEAT OR SLIGHTLY REPHRASE THESE:\n"

        for i, idea in enumerate(recent_ideas, 1):
            title = idea.get("Title") or idea.get("Name") or "Untitled"
            hyp = (
                idea.get("Short Hypothesis")
                or idea.get("Description")
                or idea.get("Abstract")
                or ""
            )

            summary += f"\n{i}. {title}\n"
            if hyp:
                summary += f"   Core idea: {str(hyp)[:350]}...\n"

        summary += """
You must generate a proposal that is fundamentally different from the above.
Avoid repeating:
- the same mechanism,
- the same optimization target,
- the same adaptation signal,
- the same experiment framing,
- or a superficial rename of an existing idea.
"""
        return summary

class PaperVault:
    """
    论文知识库 - 记录所有已检索过的论文，实现两个目标：
    1. 搜索去重：过滤掉已经见过的论文，只返回新论文给 AI Scientist
    2. 方向引导：把已覆盖的论文方向告诉 AI Scientist，让它探索新领域
    """

    def __init__(self, workspace_root: str = "~/research_platform"):
        self.vault_dir = Path(workspace_root).expanduser() / "workspace" / "knowledge_base"
        self.vault_dir.mkdir(parents=True, exist_ok=True)

        self.db_file = self.vault_dir / "historical_papers.jsonl"
        self.papers: List[Dict[str, Any]] = []
        self._seen_ids: set = set()
        self._load_db()

    def _load_db(self):
        if self.db_file.exists():
            with open(self.db_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            paper = json.loads(line)
                            self.papers.append(paper)
                            pid = self._paper_id(paper)
                            if pid:
                                self._seen_ids.add(pid)
                        except Exception:
                            pass

    def _paper_id(self, paper: Dict) -> str:
        """生成论文的唯一标识（优先用 paperId，其次用标题）"""
        if paper.get("paperId"):
            return str(paper["paperId"]).strip().lower()
        title = str(paper.get("title", "")).strip().lower()
        return title if title else ""

    def is_new(self, paper: Dict) -> bool:
        """判断这篇论文是否是新的（未见过）"""
        pid = self._paper_id(paper)
        return pid not in self._seen_ids if pid else True

    def add_papers(self, papers: List[Dict], session_id: str = "unknown") -> List[Dict]:
        """
        存入新论文，过滤掉重复的。
        返回值：实际新增的论文列表（用于告知调用方哪些是真正新的）
        """
        new_papers = []
        with open(self.db_file, "a", encoding="utf-8") as f:
            for paper in papers:
                if self.is_new(paper):
                    paper_with_meta = paper.copy()
                    paper_with_meta["_metadata"] = {"session_id": session_id}
                    f.write(json.dumps(paper_with_meta, ensure_ascii=False) + "\n")
                    self.papers.append(paper_with_meta)
                    pid = self._paper_id(paper)
                    if pid:
                        self._seen_ids.add(pid)
                    new_papers.append(paper)
        return new_papers

    def get_covered_topics_summary(self, max_titles: int = 20) -> str:
        """
        生成一段摘要：告诉 AI Scientist 已经搜过哪些论文方向。
        用于注入到 ideation prompt，引导它探索新领域。
        """
        if not self.papers:
            return ""
        titles = [
            p.get("title", "Unknown")
            for p in self.papers[-max_titles:]  # 取最近的，避免太长
        ]
        summary = "📄 ALREADY RETRIEVED PAPERS (explore BEYOND these directions):\n"
        for i, t in enumerate(titles, 1):
            summary += f"  {i}. {t}\n"
        return summary

    @property
    def total(self) -> int:
        return len(self.papers)

    @property
    def new_count_this_session(self) -> int:
        """只是个工具属性，外部可以自行追踪"""
        return 0


if __name__ == "__main__":
    vault = IdeaVault()
    print(f"✅ Idea Vault initialized. Current saved ideas: {len(vault.ideas)}")
    if vault.ideas:
        similar = vault.retrieve_similar_ideas("federated learning privacy", top_k=2)
        print(f"🔍 Test Search 'federated learning': Found {len(similar)} related past ideas.")

    paper_vault = PaperVault()
    print(f"✅ Paper Vault initialized. Current saved papers: {paper_vault.total}")