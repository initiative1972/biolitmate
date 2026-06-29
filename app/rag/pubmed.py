"""PubMed ingestion via NCBI E-utilities.

Network access is optional: if a query fails (no network / rate limited), callers
can fall back to the bundled `data/sample_corpus.json`. This keeps demos and CI
deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.config import Settings

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


@dataclass
class Article:
    pmid: str
    title: str
    abstract: str
    journal: str = ""
    year: str = ""

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def _auth_params(settings: Settings) -> dict[str, str]:
    params: dict[str, str] = {}
    if settings.ncbi_email:
        params["email"] = settings.ncbi_email
    if settings.ncbi_api_key:
        params["api_key"] = settings.ncbi_api_key
    return params


def search_pubmed(query: str, settings: Settings, max_results: int = 10) -> list[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": str(max_results),
        "retmode": "json",
        **_auth_params(settings),
    }
    resp = httpx.get(ESEARCH_URL, params=params, timeout=20.0)
    resp.raise_for_status()
    return resp.json().get("esearchresult", {}).get("idlist", [])


def fetch_articles(pmids: list[str], settings: Settings) -> list[Article]:
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "abstract",
        "retmode": "xml",
        **_auth_params(settings),
    }
    resp = httpx.get(EFETCH_URL, params=params, timeout=30.0)
    resp.raise_for_status()
    return _parse_pubmed_xml(resp.text)


def _parse_pubmed_xml(xml_text: str) -> list[Article]:
    import xml.etree.ElementTree as ET

    articles: list[Article] = []
    root = ET.fromstring(xml_text)
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        title = art.findtext(".//ArticleTitle") or ""
        abstract_parts = [
            (node.text or "") for node in art.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(p.strip() for p in abstract_parts if p).strip()
        journal = art.findtext(".//Journal/Title") or ""
        year = art.findtext(".//JournalIssue/PubDate/Year") or ""
        if pmid and (title or abstract):
            articles.append(
                Article(
                    pmid=pmid,
                    title=title.strip(),
                    abstract=abstract,
                    journal=journal.strip(),
                    year=year.strip(),
                )
            )
    return articles


def load_sample_corpus(path: Path) -> list[Article]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [Article(**item) for item in raw]
