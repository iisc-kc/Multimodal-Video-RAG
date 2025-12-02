"""Milvus vector database client for multimodal storage."""

from typing import List, Dict, Optional, Any
from pathlib import Path
import time

from pymilvus import (
    connections, Collection, CollectionSchema, FieldSchema, DataType,
    utility, MilvusException
)
import numpy as np

from ..utils.logger import log
from ..utils.config import settings
from .schemas import (
    BaseDocument, ModalityType, TextChunk, 
    FrameDocument, SlideDocument, RetrievalResult
)


class MultimodalVectorStore:
    """Vector store for multimodal documents using Milvus."""
    
    # Collection names
    TEXT_COLLECTION = "lecture_text"
    VISUAL_COLLECTION = "lecture_visual"
    SLIDE_COLLECTION = "lecture_slides"
    
    def __init__(self):
        """Initialize Milvus client and connect."""
        self.alias = "default"
        
        try:
            connections.connect(
                alias=self.alias,
                host=settings.milvus_host,
                port=settings.milvus_port,
                user=settings.milvus_user if hasattr(settings, 'milvus_user') else "",
                password=settings.milvus_password if hasattr(settings, 'milvus_password') else "",
                timeout=300
            )
            log.info(f"Connected to Milvus at {settings.milvus_host}:{settings.milvus_port}")
        except Exception as e:
            log.error(f"Failed to connect to Milvus: {e}")
            raise
    
    def create_collections(
        self,
        text_dim: int = 1024,  # bge-large-en-v1.5
        visual_dim: int = 1152,  # siglip-so400m
        recreate: bool = False
    ):
        """Create collections for different modalities.
        
        Args:
            text_dim: Text embedding dimension (1024 for bge-large)
            visual_dim: Visual embedding dimension (1152 for siglip-so400m)
            recreate: If True, drop existing collections and recreate
        """
        log.info(f"{'Recreating' if recreate else 'Creating'} Milvus collections")
        
        # Text collection
        self._create_text_collection(text_dim, recreate)
        
        # Visual collection (frames)
        self._create_visual_collection(visual_dim, recreate)
        
        # Slide collection (multimodal)
        self._create_slide_collection(text_dim, visual_dim, recreate)
        
        log.info("All collections created successfully")
    
    def _create_text_collection(self, text_dim: int, recreate: bool):
        """Create text collection."""
        if utility.has_collection(self.TEXT_COLLECTION):
            if recreate:
                utility.drop_collection(self.TEXT_COLLECTION)
                log.info(f"Dropped existing {self.TEXT_COLLECTION}")
            else:
                log.info(f"{self.TEXT_COLLECTION} already exists, skipping")
                return
        
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="lecture_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="timestamp", dtype=DataType.FLOAT),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="modality", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=text_dim)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Text chunks from lecture transcripts",
            enable_dynamic_field=True
        )
        
        collection = Collection(
            name=self.TEXT_COLLECTION,
            schema=schema,
            using=self.alias
        )
        
        # Create IVF_FLAT index for balanced performance
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        collection.load()
        
        log.info(f"Created {self.TEXT_COLLECTION} with dimension {text_dim}")
    
    def _create_visual_collection(self, visual_dim: int, recreate: bool):
        """Create visual frames collection."""
        if utility.has_collection(self.VISUAL_COLLECTION):
            if recreate:
                utility.drop_collection(self.VISUAL_COLLECTION)
                log.info(f"Dropped existing {self.VISUAL_COLLECTION}")
            else:
                log.info(f"{self.VISUAL_COLLECTION} already exists, skipping")
                return
        
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="lecture_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="frame_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="timestamp", dtype=DataType.FLOAT),
            FieldSchema(name="frame_index", dtype=DataType.INT64),
            FieldSchema(name="modality", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=visual_dim)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Visual frames from lectures",
            enable_dynamic_field=True
        )
        
        collection = Collection(
            name=self.VISUAL_COLLECTION,
            schema=schema,
            using=self.alias
        )
        
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        collection.load()
        
        log.info(f"Created {self.VISUAL_COLLECTION} with dimension {visual_dim}")
    
    def _create_slide_collection(self, text_dim: int, visual_dim: int, recreate: bool):
        """Create slides collection with visual embeddings (Milvus 2.3 limitation: single vector field)."""
        if utility.has_collection(self.SLIDE_COLLECTION):
            if recreate:
                utility.drop_collection(self.SLIDE_COLLECTION)
                log.info(f"Dropped existing {self.SLIDE_COLLECTION}")
            else:
                log.info(f"{self.SLIDE_COLLECTION} already exists, skipping")
                return
        
        # Milvus 2.3.3 doesn't support multiple vector fields
        # Use visual embedding as primary search, store OCR text for context
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="lecture_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="slide_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="timestamp", dtype=DataType.FLOAT),
            FieldSchema(name="slide_index", dtype=DataType.INT64),
            FieldSchema(name="ocr_text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="modality", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=visual_dim)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Lecture slides with visual embeddings and OCR text",
            enable_dynamic_field=True
        )
        
        collection = Collection(
            name=self.SLIDE_COLLECTION,
            schema=schema,
            using=self.alias
        )
        
        # Create index for visual embeddings
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 512}
        }
        
        collection.create_index(field_name="embedding", index_params=index_params)
        collection.load()
        
        log.info(f"Created {self.SLIDE_COLLECTION} with visual_dim={visual_dim}")
    
    def insert_text_chunks(self, chunks: List[TextChunk], batch_size: int = 100) -> int:
        """Insert text chunks into Milvus."""
        if not chunks:
            return 0
        
        collection = Collection(self.TEXT_COLLECTION, using=self.alias)
        
        data = [
            [chunk.id for chunk in chunks],
            [chunk.lecture_id for chunk in chunks],
            [chunk.content for chunk in chunks],
            [chunk.timestamp for chunk in chunks],
            [chunk.chunk_index for chunk in chunks],
            [chunk.modality.value for chunk in chunks],
            [chunk.embedding.tolist() if isinstance(chunk.embedding, np.ndarray) else chunk.embedding for chunk in chunks]
        ]
        
        collection.insert(data)
        collection.flush()
        
        log.info(f"Inserted {len(chunks)} text chunks")
        return len(chunks)
    
    def insert_frames(self, frames: List[FrameDocument], batch_size: int = 50) -> int:
        """Insert visual frames into Milvus."""
        if not frames:
            return 0
        
        collection = Collection(self.VISUAL_COLLECTION, using=self.alias)
        
        data = [
            [frame.id for frame in frames],
            [frame.lecture_id for frame in frames],
            [frame.frame_path for frame in frames],
            [frame.timestamp for frame in frames],
            [frame.frame_index for frame in frames],
            [frame.modality.value for frame in frames],
            [frame.embedding.tolist() if isinstance(frame.embedding, np.ndarray) else frame.embedding for frame in frames]
        ]
        
        collection.insert(data)
        collection.flush()
        
        log.info(f"Inserted {len(frames)} frames")
        return len(frames)
    
    def insert_slides(self, slides: List[SlideDocument], batch_size: int = 50) -> int:
        """Insert slides with visual embeddings into Milvus."""
        if not slides:
            return 0
        
        collection = Collection(self.SLIDE_COLLECTION, using=self.alias)
        
        # Use visual embedding only (Milvus 2.3 limitation)
        data = [
            [slide.id for slide in slides],
            [slide.lecture_id for slide in slides],
            [slide.slide_path for slide in slides],
            [slide.timestamp for slide in slides],
            [slide.slide_index for slide in slides],
            [slide.ocr_text or "" for slide in slides],
            [slide.modality.value for slide in slides],
            [slide.visual_embedding.tolist() if isinstance(slide.visual_embedding, np.ndarray) else slide.visual_embedding for slide in slides]
        ]
        
        collection.insert(data)
        collection.flush()
        
        log.info(f"Inserted {len(slides)} slides")
        return len(slides)
    
    def search_text(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        lecture_filter: Optional[str] = None,
        timestamp_range: Optional[tuple] = None
    ) -> List[RetrievalResult]:
        """Search text collection."""
        collection = Collection(self.TEXT_COLLECTION, using=self.alias)
        
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        
        # Build filter expression
        filter_expr = None
        if lecture_filter:
            filter_expr = f'lecture_id == "{lecture_filter}"'
        if timestamp_range:
            ts_filter = f'timestamp >= {timestamp_range[0]} && timestamp <= {timestamp_range[1]}'
            filter_expr = f'{filter_expr} && {ts_filter}' if filter_expr else ts_filter
        
        results = collection.search(
            data=[query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["lecture_id", "content", "timestamp", "chunk_index"]
        )
        
        retrieved = []
        for rank, hits in enumerate(results):
            for idx, hit in enumerate(hits):
                doc = TextChunk(
                    id=str(hit.id),
                    lecture_id=hit.entity.get("lecture_id"),
                    content=hit.entity.get("content"),
                    timestamp=float(hit.entity.get("timestamp", 0)),
                    metadata={"chunk_index": hit.entity.get("chunk_index")}
                )
                retrieved.append(RetrievalResult(
                    document=doc,
                    score=float(hit.score),
                    rank=rank * len(hits) + idx
                ))
        
        return retrieved
    
    def search_visual(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        lecture_filter: Optional[str] = None,
        timestamp_range: Optional[tuple] = None
    ) -> List[RetrievalResult]:
        """Search visual frames collection."""
        collection = Collection(self.VISUAL_COLLECTION, using=self.alias)
        
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        
        filter_expr = None
        if lecture_filter:
            filter_expr = f'lecture_id == "{lecture_filter}"'
        if timestamp_range:
            ts_filter = f'timestamp >= {timestamp_range[0]} && timestamp <= {timestamp_range[1]}'
            filter_expr = f'{filter_expr} && {ts_filter}' if filter_expr else ts_filter
        
        results = collection.search(
            data=[query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["lecture_id", "frame_path", "timestamp", "frame_index"]
        )
        
        retrieved = []
        for rank, hits in enumerate(results):
            for idx, hit in enumerate(hits):
                doc = FrameDocument(
                    id=str(hit.id),
                    lecture_id=hit.entity.get("lecture_id"),
                    content="",
                    frame_path=hit.entity.get("frame_path"),
                    frame_id=hit.entity.get("frame_index", 0),
                    timestamp=float(hit.entity.get("timestamp", 0)),
                    metadata={"frame_index": hit.entity.get("frame_index")}
                )
                retrieved.append(RetrievalResult(
                    document=doc,
                    score=float(hit.score),
                    rank=rank * len(hits) + idx
                ))
        
        return retrieved
    
    def search_slides(
        self,
        query_embedding: np.ndarray,
        embedding_type: str = "visual",  # Only "visual" supported in Milvus 2.3
        top_k: int = 10,
        lecture_filter: Optional[str] = None
    ) -> List[RetrievalResult]:
        """Search slides collection using visual embeddings."""
        collection = Collection(self.SLIDE_COLLECTION, using=self.alias)
        
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        
        filter_expr = f'lecture_id == "{lecture_filter}"' if lecture_filter else None
        
        results = collection.search(
            data=[query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["lecture_id", "slide_path", "timestamp", "slide_index", "ocr_text"]
        )
        
        retrieved = []
        for rank, hits in enumerate(results):
            for idx, hit in enumerate(hits):
                doc = SlideDocument(
                    id=str(hit.id),
                    lecture_id=hit.entity.get("lecture_id"),
                    content=hit.entity.get("ocr_text", ""),
                    slide_path=hit.entity.get("slide_path"),
                    slide_id=hit.entity.get("slide_index", 0),
                    ocr_text=hit.entity.get("ocr_text", ""),
                    timestamp=float(hit.entity.get("timestamp", 0)),
                    metadata={"slide_index": hit.entity.get("slide_index")}
                )
                retrieved.append(RetrievalResult(
                    document=doc,
                    score=float(hit.score),
                    rank=rank * len(hits) + idx
                ))
        
        return retrieved
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics for all collections."""
        stats = {}
        
        for col_name in [self.TEXT_COLLECTION, self.VISUAL_COLLECTION, self.SLIDE_COLLECTION]:
            if utility.has_collection(col_name):
                collection = Collection(col_name, using=self.alias)
                stats[col_name] = {
                    "num_entities": collection.num_entities,
                    "is_loaded": utility.load_state(col_name, using=self.alias)
                }
        
        return stats
    
    def delete_lecture(self, lecture_id: str):
        """Delete all data for a specific lecture."""
        for col_name in [self.TEXT_COLLECTION, self.VISUAL_COLLECTION, self.SLIDE_COLLECTION]:
            if utility.has_collection(col_name):
                collection = Collection(col_name, using=self.alias)
                collection.delete(expr=f'lecture_id == "{lecture_id}"')
                collection.flush()
        
        log.info(f"Deleted all data for lecture: {lecture_id}")
    
    def close(self):
        """Close connection to Milvus."""
        connections.disconnect(self.alias)
        log.info("Disconnected from Milvus")
