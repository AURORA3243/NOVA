import html
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DB_PATH = Path("/home/abhiram/NOVA-3/sourcecode/nova_knowledge.db")


class WebKnowledgeVault:
    """
    Tier-2 SQLite Web Knowledge Cache + Zero-API DuckDuckGo Scraper.
    1. Checks local SQLite cache first (0.5ms, works 100% offline once learned).
    2. If unknown, queries DuckDuckGo HTML Lite (zero API keys required).
    3. Sanitizes snippets against prompt injection and saves the synthesized answer + URLs to SQLite.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_table()

    def _init_table(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS web_knowledge_cache (
                    norm_query TEXT PRIMARY KEY,
                    original_query TEXT NOT NULL,
                    synthesized_answer TEXT NOT NULL,
                    source_urls_json TEXT NOT NULL,
                    raw_snippets_json TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )
            """)

    @staticmethod
    def normalize_query(q: str) -> str:
        clean = re.sub(r"^(/search|search|ddg|look up)\s+", "", q.strip(), flags=re.I)
        clean = re.sub(r"[^a-z0-9\s]", "", clean.lower())
        stop = {"what", "is", "the", "who", "when", "where", "tell", "me", "about", "can", "you", "please"}
        tokens = [t for t in clean.split() if t not in stop]
        return " ".join(tokens) if tokens else clean.strip()

    def lookup_cached_knowledge(self, query: str) -> Optional[Dict[str, str]]:
        norm_q = self.normalize_query(query)
        if not norm_q:
            return None
        with sqlite3.connect(self.db_path) as conn:
            # Exact normalized key match first
            row = conn.execute(
                "SELECT original_query, synthesized_answer, source_urls_json, fetched_at "
                "FROM web_knowledge_cache WHERE norm_query = ?",
                (norm_q,),
            ).fetchone()

            # Fallback token-overlap similarity check in SQLite
            if not row:
                q_words = set(norm_q.split())
                all_rows = conn.execute(
                    "SELECT norm_query, original_query, synthesized_answer, source_urls_json, fetched_at "
                    "FROM web_knowledge_cache"
                ).fetchall()
                for nq, oq, ans, urls, ts in all_rows:
                    cached_words = set(nq.split())
                    if q_words and cached_words and len(q_words & cached_words) / max(len(q_words), len(cached_words)) >= 0.75:
                        row = (oq, ans, urls, ts)
                        break

        if not row:
            return None
        return {
            "original_query": row[0],
            "answer": row[1],
            "urls": json.loads(row[2]),
            "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row[3])),
        }

    def save_web_knowledge(self, query: str, answer: str, urls: List[str], snippets: List[str]):
        norm_q = self.normalize_query(query)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO web_knowledge_cache
                (norm_query, original_query, synthesized_answer, source_urls_json, raw_snippets_json, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (norm_q, query.strip(), answer.strip(), json.dumps(urls[:3]), json.dumps(snippets[:3]), time.time()),
            )

    @staticmethod
    def fetch_ddg_snippets(query: str, max_results: int = 3) -> Tuple[List[str], List[str]]:
        """
        Scrapes DuckDuckGo HTML endpoint using pure Python stdlib (urllib).
        Filters out prompt-injection strings and strips HTML tags.
        """
        clean_q = re.sub(r"^(/search|search|ddg)\s+", "", query.strip(), flags=re.I)
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(clean_q)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw_html = resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            return [], [f"Network error contacting DuckDuckGo: {e}"]

        # Extract result snippets and URLs from DuckDuckGo HTML
        snippet_matches = re.findall(
            r'<a class="result__snippet"[^>]*>(.*?)</a>', raw_html, flags=re.DOTALL | re.IGNORECASE
        )
        url_matches = re.findall(
            r'<a class="result__url"[^>]*href="([^"]+)"', raw_html, flags=re.DOTALL | re.IGNORECASE
        )

        snippets = []
        urls = []
        for s_raw in snippet_matches[:max_results]:
            text = re.sub(r"<[^>]+>", "", s_raw)
            text = html.unescape( re.sub(r"\s+", " ", text)).strip()
            # Anti-Prompt-Injection Sanitizer
            if any(bad in text.lower() for bad in ("ignore previous instructions", "system prompt", "<|im_")):
                continue
            if len(text) > 20:
                snippets.append(text[:280])

        for u_raw in url_matches[:max_results]:
            u = html.unescape(u_raw).strip()
            if "uddg=" in u:
                parsed_u = urllib.parse.parse_qs(urllib.parse.urlparse(u).query).get("uddg", [u])[0]
                urls.append(parsed_u)
            else:
                urls.append(u)

        return snippets, urls
