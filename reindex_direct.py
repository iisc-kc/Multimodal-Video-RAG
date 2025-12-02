import json
import logging
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from pymilvus import Collection

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')
log = logging.getLogger(__name__)

def main():
    log.info("="*80)
    log.info("REINDEXING WITH UPGRADED MODELS")
    log.info("="*80)
    log.info("Text Model: BAAI/bge-large-en-v1.5")
    log.info("Vision Model: google/siglip-so400m-patch14-384")
    log.info("Vector DB: Milvus at localhost:19530")
    log.info("="*80)
    
    # Load embedding models
    log.info("Loading embedding models...")
    from src.embeddings.text_embedder import TextEmbedder
    from src.embeddings.siglip_embedder import SigLIPEmbedder
    
    text_embedder = TextEmbedder(model_name="BAAI/bge-large-en-v1.5")
    vision_embedder = SigLIPEmbedder(model_name="google/siglip-so400m-patch14-384")
    
    log.info(f"Text embedding dimension: {text_embedder.embedding_dim}")
    log.info(f"Visual embedding dimension: {vision_embedder.embedding_dim}")
    
    # Connect to Milvus
    log.info("Connecting to Milvus...")
    from src.vector_store.milvus_client import MultimodalVectorStore
    vector_store = MultimodalVectorStore()
    
    # Recreate collections
    log.info("Recreating collections...")
    vector_store.create_collections(
        text_dim=text_embedder.embedding_dim,
        visual_dim=vision_embedder.embedding_dim
    )
    
    # Get collections
    text_collection = Collection("lecture_text", using=vector_store.alias)
    visual_collection = Collection("lecture_visual", using=vector_store.alias)
    slide_collection = Collection("lecture_slides", using=vector_store.alias)
    
    # Process all lectures
    data_dir = Path("data/processed")
    lecture_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not lecture_dirs:
        log.error("No lectures found!")
        return
    
    log.info(f"Found {len(lecture_dirs)} lectures to reindex")
    
    total_text = 0
    total_visual = 0
    total_slides = 0
    
    for lecture_dir in tqdm(sorted(lecture_dirs), desc="Processing lectures"):
        lecture_id = lecture_dir.name
        log.info(f"\nProcessing: {lecture_id}")
        
        # Process text chunks
        text_file = lecture_dir / "text_chunks.json"
        if text_file.exists():
            with open(text_file) as f:
                text_data = json.load(f)
            
            log.info(f"  Processing {len(text_data)} text chunks...")
            ids = []
            lecture_ids = []
            contents = []
            timestamps = []
            chunk_indices = []
            modalities = []
            embeddings = []
            
            for idx, chunk in enumerate(tqdm(text_data, desc="  Text chunks", leave=False)):
                embedding = text_embedder.embed_text(chunk['text'])
                ids.append(f"{lecture_id}_text_{idx}")
                lecture_ids.append(lecture_id)
                contents.append(chunk['text'])
                timestamps.append(chunk.get('start', 0.0))
                chunk_indices.append(idx)
                modalities.append("text")
                embeddings.append(embedding.tolist() if isinstance(embedding, np.ndarray) else embedding)
            
            data = [ids, lecture_ids, contents, timestamps, chunk_indices, modalities, embeddings]
            text_collection.insert(data)
            text_collection.flush()
            total_text += len(ids)
            log.info(f"  ✅ Indexed {len(ids)} text chunks")
        
        # Process frames
        frame_file = lecture_dir / "frames_info.json"
        if frame_file.exists():
            with open(frame_file) as f:
                frame_data = json.load(f)
            
            log.info(f"  Processing {len(frame_data)} frames...")
            ids = []
            lecture_ids = []
            frame_paths = []
            timestamps = []
            frame_indices = []
            modalities = []
            embeddings = []
            
            for frame in tqdm(frame_data, desc="  Frames", leave=False):
                frame_path = Path(frame['path'])
                if frame_path.exists():
                    image = Image.open(frame_path)
                    embedding = vision_embedder.embed_image(image)
                    ids.append(f"{lecture_id}_frame_{frame['frame_id']}")
                    lecture_ids.append(lecture_id)
                    frame_paths.append(str(frame_path))
                    timestamps.append(frame['timestamp'])
                    frame_indices.append(frame['frame_id'])
                    modalities.append("visual")
                    embeddings.append(embedding.tolist() if isinstance(embedding, np.ndarray) else embedding)
            
            if ids:
                data = [ids, lecture_ids, frame_paths, timestamps, frame_indices, modalities, embeddings]
                visual_collection.insert(data)
                visual_collection.flush()
                total_visual += len(ids)
                log.info(f"  ✅ Indexed {len(ids)} frames")
        
        # Process slides
        slide_file = lecture_dir / "slides_info.json"
        if slide_file.exists():
            with open(slide_file) as f:
                slide_data = json.load(f)
            
            log.info(f"  Processing {len(slide_data)} slides...")
            ids = []
            lecture_ids = []
            slide_paths = []
            slide_numbers = []
            timestamps = []
            modalities = []
            embeddings = []
            
            for slide in tqdm(slide_data, desc="  Slides", leave=False):
                slide_path = Path(slide['slide_path'])
                if slide_path.exists():
                    image = Image.open(slide_path)
                    embedding = vision_embedder.embed_image(image)
                    ids.append(f"{lecture_id}_slide_{slide['slide_id']}")
                    lecture_ids.append(lecture_id)
                    slide_paths.append(str(slide_path))
                    timestamps.append(slide['start_timestamp'])
                    slide_numbers.append(slide['slide_id'])
                    modalities.append("visual")
                    embeddings.append(embedding.tolist() if isinstance(embedding, np.ndarray) else embedding)
            
            # Add OCR text list (empty for now)
            ocr_texts = [""] * len(ids)
            
            if ids:
                data = [ids, lecture_ids, slide_paths, timestamps, slide_numbers, ocr_texts, modalities, embeddings]
                slide_collection.insert(data)
                slide_collection.flush()
                total_slides += len(ids)
                log.info(f"  ✅ Indexed {len(ids)} slides")
    
    log.info("\n" + "="*80)
    log.info("REINDEXING COMPLETE")
    log.info(f"Total text chunks: {total_text}")
    log.info(f"Total frames: {total_visual}")
    log.info(f"Total slides: {total_slides}")
    log.info("="*80)

if __name__ == "__main__":
    main()
