"""Simplified agentic RAG orchestrator with enhancements."""

from typing import Dict, List, Optional, Generator
from pathlib import Path
import re
import json

from ..vector_store.milvus_client import MultimodalVectorStore
from ..embeddings.text_embedder import TextEmbedder
from ..embeddings.siglip_embedder import SigLIPEmbedder
from ..inference.ollama_client import OllamaClient
from ..inference.vision_llm import VisionLLM
from ..agent.tools import (
    MultimodalRetriever,
    TemporalRetriever,
    VisualAnalyzer,
    CrossModalLinker
)
from ..agent.prompts import (
    QUERY_ANALYSIS_PROMPT,
    SYNTHESIS_PROMPT,
    TEMPORAL_REASONING_PROMPT,
    CHAT_CONTEXT_PROMPT
)
from ..vector_store.schemas import ModalityType
from ..utils.logger import log
from ..utils.config import settings
from ..utils.query_enhancement import QueryEnhancer
from ..utils.reranker import SimpleReranker


class MultimodalRAGAgent:
    """Agentic multimodal RAG system with enhancements."""
    
    def __init__(self):
        """Initialize the agent and all components."""
        log.info("Initializing Multimodal RAG Agent")
        
        # Initialize components
        self.vector_store = MultimodalVectorStore()
        self.text_embedder = TextEmbedder()
        self.clip_embedder = SigLIPEmbedder()
        self.llm = OllamaClient()
        self.vision_llm = VisionLLM()
        
        # Initialize tools
        self.retriever = MultimodalRetriever(
            self.vector_store,
            self.text_embedder,
            self.clip_embedder
        )
        self.temporal_retriever = TemporalRetriever(self.vector_store)
        self.visual_analyzer = VisualAnalyzer(self.vision_llm)
        self.cross_modal_linker = CrossModalLinker(self.vector_store)
        
        # NEW: Initialize enhancement tools
        self.query_enhancer = QueryEnhancer()
        self.reranker = SimpleReranker()
        
        # Chat history for conversation
        self.chat_history = []
        
        log.info("Agent initialized successfully")
    
    def query(
        self,
        query: str,
        lecture_id: Optional[str] = None,
        verbose: bool = None,
        stream: bool = False
    ) -> Dict:
        """Process a user query through the agentic pipeline.
        
        Args:
            query: User question
            lecture_id: Optional lecture filter
            verbose: Show reasoning steps
            stream: Stream the response
            
        Returns:
            Dictionary with answer and metadata (or generator if streaming)
        """
        if stream:
            return self._query_streaming(query, lecture_id, verbose)
        
        verbose = verbose if verbose is not None else settings.verbose_logging
        
        log.info(f"\n{'='*60}\nProcessing query: {query}\n{'='*60}")
        
        # NEW: Enhance query
        enhanced_query, expansions = self.query_enhancer.enhance_query(query)
        if expansions:
            log.info(f"Query enhanced with: {expansions[:3]}")
        
        # Step 1: Analyze query to determine modalities and approach
        analysis = self._analyze_query(enhanced_query)
        
        if verbose:
            log.info(f"Query Analysis:\n{analysis}")
        
        # Step 2: Retrieve from appropriate modalities
        retrieved_data = self._retrieve_multimodal(
            enhanced_query,  # Use enhanced query
            analysis,
            lecture_id
        )
        
        # NEW: Rerank results
        retrieved_data = self.reranker.rerank_multimodal(
            query,  # Use original query for reranking
            retrieved_data,
            top_k_per_modality=5
        )
        log.info("Applied reranking to results")
        
        # Step 3: Enhance with visual analysis if needed
        if analysis.get("visual_analysis", False):
            retrieved_data = self._enhance_with_visual_analysis(
                retrieved_data,
                query
            )
        
        # Step 4: Apply temporal reasoning only if needed
        if analysis.get("temporal", False):
            retrieved_data = self._apply_temporal_reasoning(retrieved_data)
        
        # Step 5: Link modalities if needed
        if analysis.get("cross_modal", False):
            retrieved_data = self._link_cross_modal(retrieved_data)
        
        # Step 6: Synthesize final answer
        answer = self._synthesize_answer(
            query,
            retrieved_data
        )
        
        # Store in chat history
        self.chat_history.append({
            "query": query,
            "answer": answer,
            "timestamp": None  # Could add actual timestamp
        })
        
        # Keep only last 5 exchanges
        if len(self.chat_history) > 5:
            self.chat_history = self.chat_history[-5:]
        
        return {
            "query": query,
            "enhanced_query": enhanced_query,
            "expansions": expansions,
            "answer": answer,
            "sources": self._format_sources(retrieved_data),
            "analysis": analysis,
            "retrieved_data": retrieved_data
        }
    
    def _query_streaming(
        self,
        query: str,
        lecture_id: Optional[str],
        verbose: bool
    ) -> Generator[Dict, None, None]:
        """Stream the query processing with progress updates.
        
        Args:
            query: User question
            lecture_id: Optional lecture filter
            verbose: Show reasoning
            
        Yields:
            Progress updates and final result
        """
        verbose = verbose if verbose is not None else settings.verbose_logging
        
        # Stage 1: Query enhancement
        yield {
            "stage": "enhancing",
            "message": "🔍 Enhancing query...",
            "progress": 10
        }
        
        enhanced_query, expansions = self.query_enhancer.enhance_query(query)
        
        # Stage 2: Query analysis
        yield {
            "stage": "analyzing",
            "message": "🧠 Analyzing query...",
            "progress": 20
        }
        
        analysis = self._analyze_query(enhanced_query)
        
        # Stage 3: Retrieval
        yield {
            "stage": "retrieving",
            "message": f"📚 Searching {len(analysis.get('modalities', []))} modalities...",
            "progress": 40
        }
        
        retrieved_data = self._retrieve_multimodal(
            enhanced_query,
            analysis,
            lecture_id
        )
        
        # Stage 4: Reranking
        yield {
            "stage": "reranking",
            "message": "🎯 Reranking results...",
            "progress": 60
        }
        
        retrieved_data = self.reranker.rerank_multimodal(
            query,
            retrieved_data,
            top_k_per_modality=5
        )
        
        # Stage 5: Visual analysis if needed
        if analysis.get("visual_analysis", False):
            yield {
                "stage": "visual_analysis",
                "message": "👁️ Analyzing visuals...",
                "progress": 70
            }
            retrieved_data = self._enhance_with_visual_analysis(retrieved_data, query)
        
        # Stage 6: Synthesis
        yield {
            "stage": "synthesizing",
            "message": "✍️ Generating answer...",
            "progress": 80
        }
        
        answer = self._synthesize_answer(query, retrieved_data)
        
        # Final result
        yield {
            "stage": "complete",
            "message": "✅ Done!",
            "progress": 100,
            "result": {
                "query": query,
                "enhanced_query": enhanced_query,
                "expansions": expansions,
                "answer": answer,
                "sources": self._format_sources(retrieved_data),
                "analysis": analysis,
                "retrieved_data": retrieved_data
            }
        }
    
    def get_chat_history(self) -> List[Dict]:
        """Get conversation history.
        
        Returns:
            List of previous exchanges
        """
        return self.chat_history
    
    def clear_chat_history(self):
        """Clear conversation history."""
        self.chat_history = []
        log.info("Chat history cleared")
    
    def _analyze_query(self, query: str) -> Dict:
        """Analyze query to determine retrieval strategy.
        
        Args:
            query: User query
            
        Returns:
            Analysis dictionary
        """
        # Use LLM for query analysis with JSON output
        prompt = QUERY_ANALYSIS_PROMPT.format(query=query)
        
        try:
            response = self.llm.generate(
                prompt,
                temperature=0.3,
                max_tokens=500
            )
            
            # Try to parse JSON response
            # Clean up response (sometimes LLM adds markdown code blocks)
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            analysis = json.loads(response)
            
            # Validate and convert modalities to ModalityType
            modality_map = {
                "text": ModalityType.TEXT,
                "visual": ModalityType.VISUAL,
                "slides": ModalityType.SLIDE,
                "slide": ModalityType.SLIDE
            }
            
            modalities = []
            for mod in analysis.get("modalities", []):
                if mod.lower() in modality_map:
                    modalities.append(modality_map[mod.lower()])
            
            # Fallback: if no valid modalities, search all
            if not modalities:
                modalities = [ModalityType.TEXT, ModalityType.VISUAL, ModalityType.SLIDE]
            
            # Enhancement: Always include slides when searching text for better context
            if ModalityType.TEXT in modalities and ModalityType.SLIDE not in modalities:
                modalities.append(ModalityType.SLIDE)
                log.info("Added slides to retrieval for comprehensive context")
            
            return {
                "modalities": modalities,
                "temporal": analysis.get("temporal", False),
                "visual_analysis": analysis.get("visual_analysis", False),
                "cross_modal": analysis.get("cross_modal", False),
                "reasoning": analysis.get("reasoning", "")
            }
            
        except (json.JSONDecodeError, KeyError, Exception) as e:
            log.warning(f"Failed to parse LLM analysis as JSON: {e}. Falling back to regex parsing.")
            
            # Fallback to regex parsing (legacy behavior)
            analysis = {
                "modalities": [],
                "temporal": False,
                "visual_analysis": False,
                "cross_modal": False,
                "reasoning": ""
            }
            
            if "MODALITIES:" in response:
                modalities_line = re.search(r"MODALITIES:\s*\[(.*?)\]", response)
                if modalities_line:
                    modalities_text = modalities_line.group(1)
                    if "text" in modalities_text.lower():
                        analysis["modalities"].append(ModalityType.TEXT)
                    if "visual" in modalities_text.lower():
                        analysis["modalities"].append(ModalityType.VISUAL)
                    if "slide" in modalities_text.lower():
                        analysis["modalities"].append(ModalityType.SLIDE)
            
            # Fallback: if no modalities detected, use all
            if not analysis["modalities"]:
                analysis["modalities"] = [ModalityType.TEXT, ModalityType.VISUAL, ModalityType.SLIDE]
            
            analysis["temporal"] = "TEMPORAL: yes" in response
            analysis["visual_analysis"] = "VISUAL_ANALYSIS: yes" in response
            analysis["cross_modal"] = "CROSS_MODAL: yes" in response
            
            reasoning_match = re.search(r"REASONING:\s*(.+)", response, re.DOTALL)
            if reasoning_match:
                analysis["reasoning"] = reasoning_match.group(1).strip()
            
            return analysis
    
    def _retrieve_multimodal(
        self,
        query: str,
        analysis: Dict,
        lecture_id: Optional[str]
    ) -> Dict:
        """Retrieve from multiple modalities.
        
        Args:
            query: Search query
            analysis: Query analysis
            lecture_id: Lecture filter
            
        Returns:
            Retrieved data from all modalities
        """
        results = {
            "text": [],
            "visual": [],
            "slides": []
        }
        
        modalities = analysis.get("modalities", [])
        
        if ModalityType.TEXT in modalities:
            results["text"] = self.retriever.retrieve_text(
                query,
                limit=settings.top_k_retrieval,
                lecture_id=lecture_id
            )
            log.info(f"Retrieved {len(results['text'])} text results")
        
        if ModalityType.VISUAL in modalities:
            results["visual"] = self.retriever.retrieve_visual(
                query,
                limit=settings.top_k_retrieval,
                lecture_id=lecture_id
            )
            log.info(f"Retrieved {len(results['visual'])} visual results")
        
        if ModalityType.SLIDE in modalities:
            results["slides"] = self.retriever.retrieve_slides(
                query,
                limit=settings.top_k_retrieval,
                lecture_id=lecture_id
            )
            log.info(f"Retrieved {len(results['slides'])} slide results")
        
        return results
    
    def _enhance_with_visual_analysis(
        self,
        retrieved_data: Dict,
        query: str
    ) -> Dict:
        """Enhance results with VLM analysis.
        
        Args:
            retrieved_data: Retrieved documents
            query: User query
            
        Returns:
            Enhanced data with visual analysis
        """
        visual_analyses = []
        
        # Analyze top visual results
        for result in retrieved_data.get("visual", [])[:2]:
            frame_path = result.get("payload", {}).get("frame_path")
            if frame_path:
                frame_path = Path(frame_path)
                if not frame_path.exists():
                    log.warning(f"Frame path not found: {frame_path}")
                    continue
                    
                try:
                    analysis = self.visual_analyzer.analyze_frame(
                        frame_path,
                        query
                    )
                    visual_analyses.append({
                        "frame_path": str(frame_path),
                        "timestamp": result.get("payload", {}).get("timestamp"),
                        "analysis": analysis
                    })
                except Exception as e:
                    log.error(f"Error analyzing frame {frame_path}: {e}")
        
        # Analyze top slides
        for result in retrieved_data.get("slides", [])[:2]:
            slide_path = result.get("payload", {}).get("slide_path")
            if slide_path:
                slide_path = Path(slide_path)
                if not slide_path.exists():
                    log.warning(f"Slide path not found: {slide_path}")
                    continue
                    
                try:
                    analysis = self.visual_analyzer.analyze_frame(
                        slide_path,
                        query
                    )
                    visual_analyses.append({
                        "slide_path": str(slide_path),
                        "timestamp": result.get("payload", {}).get("timestamp"),
                        "analysis": analysis
                    })
                except Exception as e:
                    log.error(f"Error analyzing slide {slide_path}: {e}")
        
        retrieved_data["visual_analysis"] = visual_analyses
        return retrieved_data
    
    def _apply_temporal_reasoning(
        self,
        retrieved_data: Dict
    ) -> Dict:
        """Apply temporal ordering and reasoning.
        
        Args:
            retrieved_data: Retrieved documents
            
        Returns:
            Data with temporal ordering
        """
        # Combine all results and sort by timestamp
        all_results = []
        
        for modality in ["text", "visual", "slides"]:
            for result in retrieved_data.get(modality, []):
                timestamp = result.get("payload", {}).get("timestamp")
                if timestamp is not None:
                    all_results.append(result)
        
        if not all_results:
            log.debug("No results with timestamps for temporal ordering")
            return retrieved_data
        
        # Sort by timestamp
        all_results.sort(key=lambda x: x.get("payload", {}).get("timestamp", 0))
        
        retrieved_data["temporal_order"] = all_results
        log.debug(f"Applied temporal ordering to {len(all_results)} results")
        return retrieved_data
    
    def _link_cross_modal(
        self,
        retrieved_data: Dict
    ) -> Dict:
        """Link content across modalities.
        
        Args:
            retrieved_data: Retrieved documents
            
        Returns:
            Data with cross-modal links
        """
        links = []
        
        try:
            # For each text result, find related visual
            for text_result in retrieved_data.get("text", [])[:3]:
                try:
                    visual = self.cross_modal_linker.link_text_to_visual(text_result)
                    if visual:
                        links.append({
                            "text": text_result,
                            "visual": visual,
                            "type": "text_to_visual"
                        })
                except Exception as e:
                    log.warning(f"Failed to link text to visual: {e}")
                    continue
            
            retrieved_data["cross_modal_links"] = links
            log.debug(f"Created {len(links)} cross-modal links")
        
        except Exception as e:
            log.error(f"Error in cross-modal linking: {e}")
            retrieved_data["cross_modal_links"] = []
        
        return retrieved_data
    
    def _synthesize_answer(
        self,
        query: str,
        retrieved_data: Dict
    ) -> str:
        """Synthesize final answer from all retrieved data.
        
        Args:
            query: User query
            retrieved_data: All retrieved and processed data
            
        Returns:
            Final answer
        """
        # Check if we have any results
        total_results = (len(retrieved_data.get("text", [])) + 
                        len(retrieved_data.get("visual", [])) + 
                        len(retrieved_data.get("slides", [])))
        
        if total_results == 0:
            # Get collection stats for debugging
            try:
                stats = self.vector_store.get_collection_stats()
                stats_msg = "\n\n📊 **Collection Status:**\n"
                for coll, info in stats.items():
                    count = info.get('points_count', 0)
                    stats_msg += f"  - {coll}: {count} documents\n"
            except:
                stats_msg = ""
            
            return (
                "I couldn't find any relevant information in the indexed lecture materials "
                "to answer your question.\n\n"
                "**Possible reasons:**\n"
                "1. The topic wasn't covered in the indexed lectures\n"
                "2. Try rephrasing with different keywords or broader terms\n"
                "3. The lectures may not be fully indexed yet\n"
                "4. Lower the similarity threshold in .env (current: "
                f"{settings.similarity_threshold})\n\n"
                "**Tips:**\n"
                "• Use simpler, more general terms\n"
                "• Ask about specific lecture topics you know exist\n"
                "• Check if the video preprocessing completed successfully"
                f"{stats_msg}"
            )
        
        # Format retrieved data for prompt
        text_results = self._format_results(retrieved_data.get("text", []))
        visual_results = self._format_results(retrieved_data.get("visual", []))
        slide_results = self._format_results(retrieved_data.get("slides", []))
        visual_analysis = self._format_visual_analysis(
            retrieved_data.get("visual_analysis", [])
        )
        
        prompt = SYNTHESIS_PROMPT.format(
            query=query,
            text_results=text_results,
            visual_results=visual_results,
            slide_results=slide_results,
            visual_analysis=visual_analysis
        )
        
        answer = self.llm.generate(
            prompt,
            temperature=0.5,
            max_tokens=1200
        )
        
        return answer
    
    def _format_results(self, results: List[Dict]) -> str:
        """Format results for prompt."""
        if not results:
            return "No results found."
        
        formatted = []
        for i, result in enumerate(results[:5], 1):
            payload = result.get("payload", {})
            score = result.get("score", 0)
            rerank_score = result.get("rerank_score", score)
            timestamp = payload.get("timestamp", 0)
            content = payload.get("content", "")
            lecture_id = payload.get("lecture_id", "unknown")
            
            # Format time
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            
            # Include FULL content
            content_display = content[:1500] if len(content) > 1500 else content
            
            formatted.append(
                f"{i}. **{lecture_id}** [{time_str}] (relevance: {rerank_score:.3f})\n   {content_display}"
            )
        
        return "\n\n".join(formatted)
    
    def _format_visual_analysis(self, analyses: List[Dict]) -> str:
        """Format visual analysis for prompt."""
        if not analyses:
            return "No visual analysis available."
        
        formatted = []
        for analysis in analyses:
            timestamp = analysis.get("timestamp", 0)
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            text = analysis.get("analysis", "")
            formatted.append(f"[{time_str}]\n{text}")
        
        return "\n\n".join(formatted)
    
    def _format_sources(self, retrieved_data: Dict) -> List[Dict]:
        """Format sources for output with image paths."""
        sources = []
        
        for modality in ["text", "visual", "slides"]:
            for result in retrieved_data.get(modality, [])[:5]:
                payload = result.get("payload", {})
                
                source_info = {
                    "modality": modality,
                    "timestamp": payload.get("timestamp"),
                    "score": result.get("score"),
                    "rerank_score": result.get("rerank_score", result.get("score")),
                    "lecture_id": payload.get("lecture_id"),
                    "content": payload.get("content", "")[:200]  # Preview
                }
                
                # Add image paths for visual content
                if modality == "visual":
                    source_info["image_path"] = payload.get("frame_path")
                elif modality == "slides":
                    source_info["image_path"] = payload.get("slide_path")
                    source_info["ocr_text"] = payload.get("ocr_text", "")[:200]
                
                sources.append(source_info)
        
        return sources
