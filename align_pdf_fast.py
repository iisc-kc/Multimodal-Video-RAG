#!/usr/bin/env python3
"""Fast PDF-to-Frame alignment using frame sampling."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logger import log
from src.vector_store.milvus_client import MultimodalVectorStore
from src.embeddings.siglip_embedder import SigLIPEmbedder
from PIL import Image
import fitz
import numpy as np
import json
from tqdm import tqdm

def pdf_to_images(pdf_path):
    """Convert PDF pages to images."""
    doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images

def compare_images(img1, img2, size=(224, 224)):
    """Fast image comparison using MSE."""
    arr1 = np.array(img1.resize(size).convert('L'))
    arr2 = np.array(img2.resize(size).convert('L'))
    mse = np.mean((arr1.astype(float) - arr2.astype(float)) ** 2)
    return 1.0 / (1.0 + mse / 10000.0)  # Similarity score

def main():
    log.info("=" * 80)
    log.info("FAST PDF-FRAME ALIGNMENT & INDEXING")
    log.info("=" * 80)
    
    # Load vision embedder
    log.info("Loading vision model...")
    vision_embedder = SigLIPEmbedder()
    
    # Connect to Milvus
    log.info("Connecting to Milvus...")
    vector_store = MultimodalVectorStore()
    
    from pymilvus import Collection
    slide_collection = Collection("lecture_slides", using=vector_store.alias)
    
    # Get PDFs and processed data
    pdf_dir = Path("data/slides")
    processed_dir = Path("data/processed")
    
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    log.info(f"Found {len(pdf_files)} PDFs to process\n")
    
    total_indexed = 0
    
    for pdf_file in pdf_files:
        lecture_name = pdf_file.stem
        log.info(f"{'='*60}")
        log.info(f"Processing: {lecture_name}")
        
        # Find matching processed directory
        matching_dirs = [d for d in processed_dir.iterdir() 
                        if d.is_dir() and lecture_name.replace('-', '').replace('_', '').lower() 
                        in d.name.replace('-', '').replace('_', '').lower()]
        
        if not matching_dirs:
            log.warning(f"  No processed data found for {lecture_name}, indexing PDF only")
            lecture_dir = None
        else:
            lecture_dir = matching_dirs[0]
            log.info(f"  Matched to: {lecture_dir.name}")
        
        # Convert PDF to images
        log.info(f"  Converting PDF to images...")
        pdf_pages = pdf_to_images(pdf_file)
        log.info(f"  Extracted {len(pdf_pages)} pages")
        
        # If we have processed data, try to align
        if lecture_dir and (lecture_dir / "frames_info.json").exists():
            log.info(f"  Aligning with video frames...")
            
            with open(lecture_dir / "frames_info.json") as f:
                frames_info = json.load(f)
            
            # Sample frames every 30 seconds for matching
            sampled_frames = frames_info[::30]  # Every 30th frame
            log.info(f"  Sampling {len(sampled_frames)} frames for alignment")
            
            # For each PDF page, find best matching frame
            page_to_timestamp = {}
            
            for page_num, pdf_img in enumerate(tqdm(pdf_pages, desc="  Matching pages")):
                best_similarity = 0
                best_timestamp = page_num * 60  # Default: ~1 min per slide
                
                for frame_info in sampled_frames:
                    frame_path = Path(frame_info['path'])
                    if frame_path.exists():
                        frame_img = Image.open(frame_path)
                        similarity = compare_images(pdf_img, frame_img)
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_timestamp = frame_info['timestamp']
                
                page_to_timestamp[page_num] = {
                    'timestamp': best_timestamp,
                    'similarity': best_similarity
                }
                
                if page_num < 3 or page_num % 10 == 0:
                    log.info(f"    Page {page_num+1}: matched to {best_timestamp:.0f}s (sim={best_similarity:.3f})")
        else:
            # No video data, use sequential timestamps
            page_to_timestamp = {i: {'timestamp': i * 60, 'similarity': 0.0} 
                               for i in range(len(pdf_pages))}
        
        # Embed and index PDF pages
        log.info(f"  Embedding and indexing {len(pdf_pages)} pages...")
        
        ids = []
        lecture_ids = []
        slide_paths = []
        timestamps = []
        slide_indices = []
        ocr_texts = []
        modalities = []
        embeddings = []
        
        for page_num, pdf_img in enumerate(tqdm(pdf_pages, desc="  Embedding")):
            embedding = vision_embedder.embed_image(pdf_img)
            
            timestamp_info = page_to_timestamp[page_num]
            
            ids.append(f"{lecture_name}_pdf_{page_num}")
            lecture_ids.append(lecture_name)
            slide_paths.append(f"{pdf_file}#page={page_num}")
            timestamps.append(timestamp_info['timestamp'])
            slide_indices.append(page_num)
            ocr_texts.append(f"PDF Page {page_num+1}")
            modalities.append("slide")
            embeddings.append(embedding.tolist() if hasattr(embedding, 'tolist') else embedding)
        
        # Insert to Milvus
        data = [ids, lecture_ids, slide_paths, timestamps, slide_indices, 
               ocr_texts, modalities, embeddings]
        slide_collection.insert(data)
        slide_collection.flush()
        
        total_indexed += len(pdf_pages)
        log.info(f"  ✅ Indexed {len(pdf_pages)} PDF slides")
    
    log.info("\n" + "=" * 80)
    log.info("ALIGNMENT & INDEXING COMPLETE")
    log.info("=" * 80)
    log.info(f"Total PDF slides indexed: {total_indexed}")
    
    slide_collection.load()
    log.info(f"Total slides in collection: {slide_collection.num_entities}")
    log.info("=" * 80)

if __name__ == "__main__":
    main()
