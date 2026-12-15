from fastapi import APIRouter, Depends, HTTPException, status

from src.app.clients import REPO_ROOT, logger
from src.app.rag_workflow import (
    PROCESSED_TRANSCRIPTS_DIR,
    app_params,
    chunk_overlap,
    chunk_size,
    upsert_documents,
    vs,
)
from utils.transcript_utils import load_and_clean_transcripts

from src.api.schemas import ChunkCountResponse, TranscriptSyncResponse
from src.api.security import require_admin_key

router = APIRouter(
    prefix="/internal/vector-store",
    tags=["vector-store-admin"],
    dependencies=[Depends(require_admin_key)],
)

RAW_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "raw"


@router.get("/chunks/count", response_model=ChunkCountResponse)
def count_chunks() -> ChunkCountResponse:
    # langchain_chroma.Chroma exposes no public count() wrapper; the
    # underlying chromadb Collection does, so we reach past the wrapper.
    try:
        count = vs._collection.count()
    except Exception as e:
        logger.error(f"[vector-store] failed to count chunks: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to count chunks in the vector store.",
        ) from e
    return ChunkCountResponse(collection=app_params.collection_name, count=count)


@router.post("/transcripts/sync", response_model=TranscriptSyncResponse)
def sync_transcripts() -> TranscriptSyncResponse:
    # This is the sole entry point for data-mutating ingestion. The RAG
    # workflow only opens the vector store when imported.
    try:
        load_and_clean_transcripts(RAW_TRANSCRIPTS_DIR, PROCESSED_TRANSCRIPTS_DIR)
        stats = upsert_documents(vs, chunk_size, chunk_overlap)
    except Exception as e:
        logger.error(f"[vector-store] failed to sync transcripts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to sync transcripts into the vector store.",
        ) from e
    return TranscriptSyncResponse(**stats)
