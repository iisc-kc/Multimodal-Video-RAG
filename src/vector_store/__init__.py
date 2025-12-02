"""Vector store module."""

from ..utils.config import settings

# Import the appropriate vector store based on config
if settings.vector_db.lower() == "milvus":
    from .milvus_client import MultimodalVectorStore
else:
    from .milvus_client import MultimodalVectorStore

from .schemas import (
    ModalityType,
    ContentType,
    BaseDocument,
    TextChunk,
    FrameDocument,
    SlideDocument,
    RetrievalResult,
    QueryPlan
)

__all__ = [
    'MultimodalVectorStore',
    'ModalityType',
    'ContentType',
    'BaseDocument',
    'TextChunk',
    'FrameDocument',
    'SlideDocument',
    'RetrievalResult',
    'QueryPlan'
]
