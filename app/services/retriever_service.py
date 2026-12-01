"""Question -> chunks from Qdrant. Two ways, both inside access_condition(user):

search_chunks: the closest chunks. mode:
- "dense"  : by meaning (bge vector). score = cosine similarity, 0..1
- "sparse" : by keywords (BM25). score = BM25 score, no upper limit
- "hybrid" : both, merged by Qdrant with weighted RRF (Reciprocal Rank Fusion). score = RRF score:
             it only says how well a chunk ranked in both lists, so don't compare it with a threshold

fetch_sections: EVERY chunk of the given sections ("all projects"), no ranking, in resume order.
"""
from typing import Literal

from qdrant_client import models

from app.core.config import settings
from app.core.tracing import observation
from app.db.qdrant import qdrant
from app.embeddings import embed_query, sparse_embed_query
from app.models import User
from app.services.access import access_condition
from app.services.indexing_service import DENSE, SPARSE

Mode = Literal["hybrid", "dense", "sparse"]

CANDIDATES = 20  # hybrid: each search sends its top 20 to the RRF merge, then the final top_k is kept
RRF_WEIGHTS = [2.0, 1.0]  # [dense, bm25]: trust meaning more; BM25 only lifts chunks dense also rates fairly
MAX_SECTION_CHUNKS = 40  # fetch_sections: at most this many chunks go to the LLM (~6k tokens)
SECTION_SCAN_LIMIT = 500  # fetch_sections reads up to this many matches, sorts them, then keeps MAX_SECTION_CHUNKS


def build_filter(user: User, document_hashes: list[str] | None = None,
                 sections: list[str] | None = None) -> models.Filter:
    """Access first (always), then the request's own narrowing. A hash of someone else's resume is ANDed
    with the access condition, so it matches nothing: filters can narrow access, never widen it."""
    access = access_condition(user)
    must = [access] if access else []  # None = recruiter: every resume
    if document_hashes:
        must.append(models.FieldCondition(key="document_hash", match=models.MatchAny(any=document_hashes)))
    if sections:
        must.append(models.FieldCondition(key="section", match=models.MatchAny(any=sections)))
    return models.Filter(must=must)


def to_result(point, score: float | None) -> dict:
    return {
        "score": score,
        "text": point.payload["text"],
        "document_id": point.payload["document_id"],
        "document_hash": point.payload["document_hash"],
        "candidate_name": point.payload.get("candidate_name"),
        "chunk_index": point.payload["chunk_index"],
        "section": point.payload.get("section"),  # None in collections before v5
    }


async def search_chunks(user: User, query: str, top_k: int = 5, document_hashes: list[str] | None = None,
                        mode: Mode = "hybrid", sections: list[str] | None = None) -> list[dict]:
    """Best matching chunks the user may read (optionally only the given resumes / sections)."""
    flt = build_filter(user, document_hashes, sections)

    with observation("embed", as_type="embedding", metadata={"mode": mode}):
        dense = await embed_query(query) if mode != "sparse" else None
        sparse = await sparse_embed_query(query) if mode != "dense" else None

    with observation("qdrant", as_type="retriever", metadata={"mode": mode, "top_k": top_k}) as span:
        if mode == "dense":
            response = await qdrant.query_points(settings.qdrant_collection, query=dense,
                                                 using=DENSE, query_filter=flt, limit=top_k, with_payload=True)
        elif mode == "sparse":
            response = await qdrant.query_points(settings.qdrant_collection, query=sparse,
                                                 using=SPARSE, query_filter=flt, limit=top_k, with_payload=True)
        else:
            response = await qdrant.query_points(
                settings.qdrant_collection,
                prefetch=[  # run both searches first, each with the same filter
                    models.Prefetch(query=dense, using=DENSE, filter=flt, limit=CANDIDATES),
                    models.Prefetch(query=sparse, using=SPARSE, filter=flt, limit=CANDIDATES),
                ],
                query=models.RrfQuery(rrf=models.Rrf(weights=RRF_WEIGHTS)),  # then Qdrant merges the lists by rank
                limit=top_k,
                with_payload=True,
            )
        span.update(output={"n_hits": len(response.points)})
    return [to_result(point, round(point.score, 4)) for point in response.points]


async def best_chunks_per_resume(user: User, text: str, document_hashes: list[str] | None = None,
                                 sections: list[str] | None = None, group_size: int = 3,
                                 max_resumes: int = 1000) -> dict[int, list[dict]]:
    """Each resume's `group_size` chunks closest to `text` (dense, cosine), in ONE Qdrant call for all resumes.
    -> {document_id: [chunks, best first]}. Used by JD matching: the best score is the semantic part, the chunks
    are the evidence for the LLM. Resumes with no chunk in `sections` are simply absent."""
    response = await qdrant.query_points_groups(
        settings.qdrant_collection, group_by="document_id", query=await embed_query(text), using=DENSE,
        query_filter=build_filter(user, document_hashes, sections), limit=max_resumes, group_size=group_size,
        with_payload=True)
    return {group.id: [to_result(p, round(p.score, 4)) for p in group.hits] for group in response.groups}


async def fetch_sections(user: User, sections: list[str], document_hashes: list[str] | None = None,
                         limit: int = MAX_SECTION_CHUNKS) -> tuple[list[dict], bool]:
    """Every chunk of `sections` the user may read, in resume order (document, then chunk index).
    No embedding, no ranking. -> (chunks, truncated): truncated=True when more than `limit` matched,
    then the first `limit` in resume order are kept (so whole resumes come first)."""
    if not sections:
        raise ValueError("fetch_sections needs at least one section")  # no sections = the whole resume: not this
    points, _ = await qdrant.scroll(settings.qdrant_collection, scroll_filter=build_filter(user, document_hashes, sections),
                                    limit=SECTION_SCAN_LIMIT, with_payload=True, with_vectors=False)
    points.sort(key=lambda p: (p.payload["document_id"], p.payload["chunk_index"]))
    return [to_result(p, None) for p in points[:limit]], len(points) > limit
