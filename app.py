
# app.py
from typing import List, Dict, Optional, Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import asyncio
import random
import time
from datetime import datetime, timedelta
import math

# Data science / clustering
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
import networkx as nx

app = FastAPI(title="TikTok Hashtag Intelligence API (Prototype)")

# ---------- Data models ----------

class RawHashtag(BaseModel):
    tag: str
    mentions_last_7d: int
    mentions_prev_7d: int
    avg_likes: float
    avg_comments: float
    avg_shares: float
    sample_videos: List[Dict[str, Any]]  # a few video meta dicts (id, likes, comments, shares, caption)
    related_tags: List[str]  # co-occurrence sample


class EnrichedHashtag(BaseModel):
    tag: str
    popularity_score: float
    engagement_score: float
    virality: bool
    virality_factor: float
    cooccurrence_cluster: int
    related_tags: List[str]
    mentions_last_7d: int
    mentions_prev_7d: int
    avg_likes: float
    avg_comments: float
    avg_shares: float
    last_updated: datetime


# ---------- Fetcher interface & mock implementation ----------

class FetcherBase:
    """Abstract fetcher. Implement .fetch_trending() and .fetch_hashtag_details(tag)."""
    async def fetch_trending(self, limit: int = 50) -> List[RawHashtag]:
        raise NotImplementedError

    async def fetch_hashtag_details(self, tag: str) -> RawHashtag:
        raise NotImplementedError


class MockFetcher(FetcherBase):
    """Produces synthetic but realistic data for local testing/prototyping."""
    def __init__(self, seed: Optional[int] = 42):
        self.rng = random.Random(seed)

    async def fetch_trending(self, limit: int = 50) -> List[RawHashtag]:
        await asyncio.sleep(0.05)  # simulate network latency
        tags = []
        base_tags = ["dance", "learn", "challenge", "comedy", "asmr", "lifehack",
                     "fashion", "food", "tech", "pets", "gaming", "edu", "beauty"]
        for i in range(limit):
            tag = f"{self.rng.choice(base_tags)}{self.rng.randint(0,999)}"
            mentions_prev = max(10, int(self.rng.lognormvariate(4.0, 1.2)))
            # simulate growth or decline
            growth_factor = self.rng.uniform(0.5, 3.5)
            mentions_last = max(1, int(mentions_prev * growth_factor))
            avg_likes = max(1.0, self.rng.gauss(1000*growth_factor, 200))
            avg_comments = max(0.0, self.rng.gauss(50*growth_factor, 10))
            avg_shares = max(0.0, self.rng.gauss(10*growth_factor, 5))
            related = [f"{self.rng.choice(base_tags)}{self.rng.randint(0,999)}" for _ in range(self.rng.randint(1,5))]
            sample_videos = [{
                "id": f"v{self.rng.randint(100000,999999)}",
                "likes": int(max(0, np.random.normal(avg_likes, avg_likes*0.2))),
                "comments": int(max(0, np.random.normal(avg_comments, max(1, avg_comments*0.3)))),
                "shares": int(max(0, np.random.normal(avg_shares, max(1, avg_shares*0.5)))),
                "caption": f"Example caption for {tag}"
            } for _ in range(3)]
            tags.append(RawHashtag(
                tag=tag,
                mentions_last_7d=mentions_last,
                mentions_prev_7d=mentions_prev,
                avg_likes=avg_likes,
                avg_comments=avg_comments,
                avg_shares=avg_shares,
                sample_videos=sample_videos,
                related_tags=list(set(related))
            ))
        return tags

    async def fetch_hashtag_details(self, tag: str) -> RawHashtag:
        # For prototype, return same pattern as trending but deterministic from tag
        await asyncio.sleep(0.01)
        h = hash(tag)
        rng = random.Random(h & 0xffffffff)
        mentions_prev = max(5, int(rng.lognormvariate(4.0, 1.2)))
        growth_factor = rng.uniform(0.5, 3.5)
        mentions_last = max(1, int(mentions_prev * growth_factor))
        avg_likes = max(1.0, rng.gauss(1000*growth_factor, 200))
        avg_comments = max(0.0, rng.gauss(50*growth_factor, 10))
        avg_shares = max(0.0, rng.gauss(10*growth_factor, 5))
        related = [f"rel{rng.randint(0,200)}" for _ in range(rng.randint(1,5))]
        sample_videos = [{
            "id": f"v{rng.randint(100000,999999)}",
            "likes": int(max(0, np.random.normal(avg_likes, avg_likes*0.2))),
            "comments": int(max(0, np.random.normal(avg_comments, max(1, avg_comments*0.3)))),
            "shares": int(max(0, np.random.normal(avg_shares, max(1, avg_shares*0.5)))),
            "caption": f"Example caption for {tag}"
        } for _ in range(5)]
        return RawHashtag(
            tag=tag,
            mentions_last_7d=mentions_last,
            mentions_prev_7d=mentions_prev,
            avg_likes=avg_likes,
            avg_comments=avg_comments,
            avg_shares=avg_shares,
            sample_videos=sample_videos,
            related_tags=list(set(related))
        )


# Inject whichever fetcher you want here (real implementation would require TikTok API client or scraper)
FETCHER: FetcherBase = MockFetcher()

# ---------- Enrichment and scoring utils ----------

def compute_popularity_score(mentions_last: int, mentions_prev: int) -> float:
    """
    Popularity: combination of raw volume and growth rate.
    Normalized to 0-100.
    """
    if mentions_prev <= 0:
        growth = mentions_last
    else:
        growth = mentions_last / mentions_prev
    # score components
    volume_score = math.log1p(mentions_last) / math.log1p(100000)  # scale
    growth_score = min(growth / 3.0, 1.0)  # cap aggressive spikes
    score = (0.6 * volume_score + 0.4 * growth_score) * 100
    return round(float(score), 2)


def compute_engagement_score(avg_likes: float, avg_comments: float, avg_shares: float) -> float:
    """
    Engagement is weighted average of likes/comments/shares per video.
    Normalize using log scaling and clamp to 0-100.
    """
    weighted = avg_likes * 0.6 + avg_comments * 0.3 + avg_shares * 0.1
    # apply log scale for diminishing returns
    score = (math.log1p(weighted) / math.log1p(50000)) * 100
    return round(min(max(score, 0.0), 100.0), 2)


def detect_virality(mentions_last: int, mentions_prev: int) -> (bool, float): # type: ignore
    """
    Simple virality signal: sudden >2x or >3x spike in mentions.
    Return (is_viral, factor).
    """
    if mentions_prev <= 0:
        factor = float('inf') if mentions_last > 0 else 1.0
    else:
        factor = mentions_last / mentions_prev
    is_viral = factor >= 2.0  # threshold can be tuned
    return bool(is_viral), float(round(factor, 2))


def build_cooccurrence_graph(raw_tags: List[RawHashtag]) -> nx.Graph:
    """
    Build a co-occurrence graph from raw.related_tags.
    Each node = hashtag (string). Edge weight = number of co-occurrences across samples.
    """
    G = nx.Graph()
    # add all tags
    for r in raw_tags:
        G.add_node(r.tag)
    # for simplicity, for each RawHashtag create edges between tag and each related_tag
    for r in raw_tags:
        for rel in r.related_tags:
            if not G.has_node(rel):
                G.add_node(rel)
            if G.has_edge(r.tag, rel):
                G[r.tag][rel]["weight"] += 1
            else:
                G.add_edge(r.tag, rel, weight=1)
    return G


def cluster_cooccurrence_graph(G: nx.Graph, n_clusters: int = 6) -> Dict[str, int]:
    """
    Convert graph to adjacency/features and run Agglomerative clustering on spectral features.
    Returns dict tag -> cluster_id
    """
    nodes = list(G.nodes())
    if len(nodes) == 0:
        return {}
    # build adjacency matrix
    A = nx.to_numpy_array(G, nodelist=nodes, weight='weight')
    # small graphs: cluster count cannot exceed number of nodes
    n_clusters = min(n_clusters, max(1, len(nodes)))
    # Use simple feature: row sums + eigenvectors? Use row sums + normalized adjacency rows
    row_sum = A.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        norm = np.divide(A, row_sum, out=np.zeros_like(A), where=row_sum != 0)
    features = np.hstack([row_sum, norm])
    # reduce dimension if necessary by taking first N columns
    max_feats = min(20, features.shape[1])
    X = features[:, :max_feats]
    if len(nodes) <= 1 or n_clusters == 1:
        labels = [0 for _ in nodes]
    else:
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X)
    return {node: int(labels[i]) for i, node in enumerate(nodes)}


# ---------- Enrichment pipeline ----------

async def enrich_tags(raw_tags: List[RawHashtag]) -> List[EnrichedHashtag]:
    # Compute graph clusters
    G = build_cooccurrence_graph(raw_tags)
    clusters = cluster_cooccurrence_graph(G, n_clusters=6)

    enriched = []
    now = datetime.utcnow()
    for r in raw_tags:
        pop_score = compute_popularity_score(r.mentions_last_7d, r.mentions_prev_7d)
        eng_score = compute_engagement_score(r.avg_likes, r.avg_comments, r.avg_shares)
        vir, factor = detect_virality(r.mentions_last_7d, r.mentions_prev_7d)
        cluster_id = clusters.get(r.tag, -1)
        enriched.append(EnrichedHashtag(
            tag=r.tag,
            popularity_score=pop_score,
            engagement_score=eng_score,
            virality=vir,
            virality_factor=factor,
            cooccurrence_cluster=cluster_id,
            related_tags=r.related_tags,
            mentions_last_7d=r.mentions_last_7d,
            mentions_prev_7d=r.mentions_prev_7d,
            avg_likes=r.avg_likes,
            avg_comments=r.avg_comments,
            avg_shares=r.avg_shares,
            last_updated=now
        ))
    # sort by a combined "intelligence" metric
    enriched.sort(key=lambda e: (e.popularity_score * 0.6 + e.engagement_score * 0.4), reverse=True)
    return enriched


# ---------- Suggestion logic for "underrated but growing" ----------

def find_underrated(enriched: List[EnrichedHashtag], top_n: int = 10) -> List[EnrichedHashtag]:
    """
    Define 'underrated' as:
      - relatively low absolute volume (mentions_last_7d) — below median
      - but high engagement_score or strong growth (virality_factor)
    Rank by a composite: (engagement_score * growth_factor) / (1 + log(volume))
    """
    df = pd.DataFrame([{
        "tag": e.tag,
        "mentions": e.mentions_last_7d,
        "engagement": e.engagement_score,
        "virality_factor": (e.virality_factor if e.virality_factor is not None else 1.0),
        "obj": (e.engagement_score * (e.virality_factor if e.virality_factor > 1 else 1.0)) / (1 + math.log1p(e.mentions_last_7d))
    } for e in enriched])
    if df.empty:
        return []
    # filter low volume: below median
    med = df["mentions"].median()
    candidates = df[df["mentions"] <= med].copy()
    candidates.sort_values("obj", ascending=False, inplace=True)
    selected = candidates.head(top_n)["tag"].tolist()
    tag_map = {e.tag: e for e in enriched}
    return [tag_map[t] for t in selected if t in tag_map]


# ---------- API endpoints ----------

@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


@app.get("/hashtags/trending", response_model=List[EnrichedHashtag])
async def get_trending(limit: int = Query(50, ge=1, le=200)):
    """
    Fetch trending hashtags and return enriched results.
    In production, FETCHER would call TikTok API or a robust scraper.
    """
    raw = await FETCHER.fetch_trending(limit=limit)
    enriched = await enrich_tags(raw)
    return enriched


@app.get("/hashtags/{tag}", response_model=EnrichedHashtag)
async def get_hashtag(tag: str):
    raw = await FETCHER.fetch_hashtag_details(tag)
    enriched_list = await enrich_tags([raw])
    if not enriched_list:
        raise HTTPException(status_code=404, detail="Hashtag not found")
    return enriched_list[0]


@app.get("/hashtags/suggest-underrated", response_model=List[EnrichedHashtag])
async def suggest_underrated(limit: int = Query(10, ge=1, le=50), scan_limit: int = Query(200, ge=10, le=1000)):
    """
    Scan a set (scan_limit) of trending / discovered tags, enrich them, and return suggestions.
    """
    raw = await FETCHER.fetch_trending(limit=scan_limit)
    enriched = await enrich_tags(raw)
    suggestions = find_underrated(enriched, top_n=limit)
    return suggestions


# ---------- Run instructions ----------
# Use: uvicorn app:app --reload
# Example queries:
#  - GET /hashtags/trending
#  - GET /hashtags/suggest-underrated
#  - GET /hashtags/dance123

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
