from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable
from xml.etree import ElementTree

import requests
from flask import Flask, render_template, request

app = Flask(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
PUBMED_SEARCH_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_SUMMARY_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


@dataclass
class Discovery:
    title: str
    summary: str
    source: str
    link: str
    field: str


def normalize_terms(text: str) -> list[str]:
    terms = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", text.lower())
    seen: set[str] = set()
    keywords: list[str] = []
    stop_words = {
        "with",
        "from",
        "that",
        "this",
        "into",
        "using",
        "based",
        "study",
        "analysis",
        "results",
        "toward",
        "between",
        "through",
        "their",
        "novel",
        "model",
    }
    for term in terms:
        if term in stop_words or term in seen:
            continue
        seen.add(term)
        keywords.append(term)
        if len(keywords) == 8:
            break
    return keywords


def query_arxiv(topic: str, limit: int = 3) -> list[Discovery]:
    params = {
        "search_query": f"all:{topic}",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": limit,
    }
    response = requests.get(ARXIV_API, params=params, timeout=10)
    response.raise_for_status()

    root = ElementTree.fromstring(response.text)
    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    discoveries: list[Discovery] = []

    for entry in root.findall("atom:entry", namespace):
        title = (entry.findtext("atom:title", default="", namespaces=namespace) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=namespace) or "").strip()
        link = (entry.findtext("atom:id", default="", namespaces=namespace) or "").strip()

        if title:
            discoveries.append(
                Discovery(
                    title=title,
                    summary=summary,
                    source="arXiv",
                    link=link,
                    field=topic,
                )
            )
    return discoveries


def query_pubmed(topic: str, limit: int = 2) -> list[Discovery]:
    search_response = requests.get(
        PUBMED_SEARCH_API,
        params={
            "db": "pubmed",
            "term": topic,
            "retmax": limit,
            "sort": "pub date",
            "retmode": "json",
        },
        timeout=10,
    )
    search_response.raise_for_status()
    ids = search_response.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    summary_response = requests.get(
        PUBMED_SUMMARY_API,
        params={
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "json",
        },
        timeout=10,
    )
    summary_response.raise_for_status()
    result = summary_response.json().get("result", {})

    discoveries: list[Discovery] = []
    for pmid in ids:
        entry = result.get(pmid, {})
        title = entry.get("title", "").strip()
        journal = entry.get("fulljournalname", "PubMed")
        pubdate = entry.get("pubdate", "")
        if title:
            discoveries.append(
                Discovery(
                    title=title,
                    summary=f"Published in {journal} ({pubdate}).",
                    source="PubMed",
                    link=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    field=topic,
                )
            )
    return discoveries


def generate_strategy(discovery: Discovery) -> dict[str, Iterable[str] | str]:
    keywords = normalize_terms(f"{discovery.title} {discovery.summary}")
    anchor_terms = keywords[:3] if keywords else ["science", "breakthrough"]

    visual_hook = (
        f"Show a fast-motion reveal of '{discovery.title[:55]}...' with a zoomed-in visual metaphor "
        f"for {anchor_terms[0]}."
    )
    spoken_hook = (
        f"'This new {discovery.field} finding could change how we think about {anchor_terms[-1]} in just 10 seconds.'"
    )

    caption_keywords = [
        f"{discovery.field} breakthrough",
        "emerging science 2026",
        *anchor_terms,
    ]
    semantic_hashtags = [f"#{term.replace('-', '')}" for term in anchor_terms]
    semantic_hashtags.extend(["#ScienceTok", "#FutureTech", "#HiddenGemResearch"])

    return {
        "retention_hooks": [visual_hook, spoken_hook],
        "social_seo": caption_keywords,
        "semantic_hashtags": semantic_hashtags,
    }


def discover_breakthroughs(topic: str) -> list[Discovery]:
    discoveries: list[Discovery] = []
    try:
        discoveries.extend(query_arxiv(topic, limit=4))
    except requests.RequestException:
        pass

    try:
        discoveries.extend(query_pubmed(topic, limit=2))
    except requests.RequestException:
        pass

    return discoveries


@app.route('/', methods=['GET', 'POST'])
def index():
    topic = "physics OR biology OR space science"
    records: list[dict[str, str | dict[str, Iterable[str] | str]]] = []

    if request.method == 'POST':
        topic = request.form.get('topic', topic).strip() or topic
        for discovery in discover_breakthroughs(topic):
            records.append(
                {
                    "discovery": discovery,
                    "strategy": generate_strategy(discovery),
                }
            )

    return render_template('index.html', topic=topic, records=records)


if __name__ == '__main__':
    app.run(debug=True)
