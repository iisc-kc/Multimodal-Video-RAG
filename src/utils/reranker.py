"""Reranking utilities for improving search results."""

from typing import List, Dict
from pathlib import Path

class SimpleReranker:
    """Simple reranking without external dependencies."""
    
    def __init__(self):
        """Initialize reranker."""
        self.model = None
        self.use_cross_encoder = False
        
        # Try to load cross-encoder if available
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            self.use_cross_encoder = True
            print("✅ Loaded CrossEncoder for reranking")
        except ImportError:
            print("⚠️  CrossEncoder not available, using score-based reranking")
        except Exception as e:
            print(f"⚠️  Failed to load CrossEncoder: {e}, using score-based reranking")
    
    def rerank(
        self,
        query: str,
        results: List[Dict],
        top_k: int = None
    ) -> List[Dict]:
        """Rerank search results.
        
        Args:
            query: User query
            results: List of search results
            top_k: Number of top results to return
            
        Returns:
            Reranked results
        """
        if not results:
            return results
        
        if self.use_cross_encoder and self.model:
            return self._rerank_with_cross_encoder(query, results, top_k)
        else:
            return self._rerank_simple(query, results, top_k)
    
    def _rerank_with_cross_encoder(
        self,
        query: str,
        results: List[Dict],
        top_k: int = None
    ) -> List[Dict]:
        """Rerank using cross-encoder model.
        
        Args:
            query: User query
            results: Search results
            top_k: Top K results
            
        Returns:
            Reranked results
        """
        # Prepare query-document pairs
        pairs = []
        for result in results:
            payload = result.get("payload", {})
            content = payload.get("content", "")
            ocr_text = payload.get("ocr_text", "")
            
            # Use content or OCR text
            doc_text = content if content else ocr_text
            if doc_text:
                pairs.append([query, doc_text[:512]])  # Limit length
            else:
                pairs.append([query, f"Visual content at {payload.get('timestamp', 0):.1f}s"])
        
        # Get cross-encoder scores
        if pairs:
            scores = self.model.predict(pairs)
            
            # Add rerank scores to results (normalize to 0-1 range)
            if len(scores) > 0:
                min_score = float(min(scores))
                max_score = float(max(scores))
                score_range = max_score - min_score if max_score > min_score else 1.0
                
                for i, result in enumerate(results):
                    # Normalize to 0-1 range
                    normalized_score = (float(scores[i]) - min_score) / score_range
                    result["rerank_score"] = normalized_score
            else:
                for i, result in enumerate(results):
                    result["rerank_score"] = float(scores[i])
            
            # Sort by rerank score
            results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results
    
    def _rerank_simple(
        self,
        query: str,
        results: List[Dict],
        top_k: int = None
    ) -> List[Dict]:
        """Simple reranking based on multiple factors.
        
        Args:
            query: User query
            results: Search results
            top_k: Top K results
            
        Returns:
            Reranked results
        """
        query_lower = query.lower()
        query_terms = set(query_lower.split())
        
        for result in results:
            payload = result.get("payload", {})
            content = payload.get("content", "").lower()
            ocr_text = payload.get("ocr_text", "").lower()
            
            # Calculate rerank score based on multiple factors
            score = result.get("score", 0.5)
            
            # Boost if exact phrase match
            if query_lower in content or query_lower in ocr_text:
                score *= 1.5
            
            # Boost based on term overlap
            content_terms = set(content.split()) if content else set()
            ocr_terms = set(ocr_text.split()) if ocr_text else set()
            all_terms = content_terms.union(ocr_terms)
            
            if all_terms:
                overlap = len(query_terms.intersection(all_terms))
                overlap_ratio = overlap / len(query_terms)
                score *= (1.0 + overlap_ratio)
            
            # Boost slides (often contain key information)
            if "slide" in result.get("modality", "").lower():
                score *= 1.2
            
            # Penalty for very short content
            if content and len(content) < 20:
                score *= 0.8
            
            result["rerank_score"] = score
        
        # Normalize all scores to 0-1 range
        if results:
            max_score = max(r.get("rerank_score", 0) for r in results)
            if max_score > 0:
                for result in results:
                    result["rerank_score"] = result.get("rerank_score", 0) / max_score
        
        # Sort by rerank score
        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results
    
    def rerank_multimodal(
        self,
        query: str,
        retrieved_data: Dict,
        top_k_per_modality: int = 5
    ) -> Dict:
        """Rerank results across all modalities.
        
        Args:
            query: User query
            retrieved_data: Dictionary with modality results
            top_k_per_modality: Top K per modality
            
        Returns:
            Reranked retrieved_data
        """
        for modality in ["text", "visual", "slides"]:
            if modality in retrieved_data and retrieved_data[modality]:
                retrieved_data[modality] = self.rerank(
                    query,
                    retrieved_data[modality],
                    top_k=top_k_per_modality
                )
        
        return retrieved_data
