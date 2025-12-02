"""
Enhanced Gradio Web UI for Multimodal Video RAG System
with Streaming, Chat History, Thumbnails, and Color-coded Scores
"""

import gradio as gr
import sys
from pathlib import Path
import base64
from typing import List, Tuple, Optional
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.graph import MultimodalRAGAgent
from src.utils.logger import log
from src.utils.config import settings


class EnhancedGradioApp:
    def __init__(self):
        """Initialize the enhanced Gradio app with RAG agent."""
        self.agent = None
        self.chat_messages = []
        self.initialize_agent()
    
    def initialize_agent(self):
        """Initialize the RAG agent."""
        try:
            log.info("Initializing Multimodal RAG Agent for Gradio UI")
            self.agent = MultimodalRAGAgent()
            log.info("Agent initialized successfully")
            return True
        except Exception as e:
            log.error(f"Failed to initialize agent: {e}")
            return False
    
    def get_confidence_badge(self, score: float) -> str:
        """Get color-coded confidence badge.
        
        Args:
            score: Confidence score (0-1)
            
        Returns:
            HTML badge with color
        """
        if score >= 0.8:
            color = "#22c55e"  # Green
            label = "High"
        elif score >= 0.6:
            color = "#eab308"  # Yellow
            label = "Medium"
        else:
            color = "#ef4444"  # Red
            label = "Low"
        
        return f'<span style="background-color: {color}; color: white; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;">{label} {score:.2f}</span>'
    
    def format_sources_with_thumbnails(self, sources: List[dict]) -> str:
        """Format sources with thumbnails and color-coded scores.
        
        Args:
            sources: List of source dictionaries
            
        Returns:
            HTML formatted sources
        """
        if not sources:
            return "No sources found."
        
        html_parts = []
        html_parts.append('<div style="display: flex; flex-direction: column; gap: 15px;">')
        
        for i, source in enumerate(sources[:8], 1):  # Show up to 8 sources
            timestamp = source.get("timestamp", 0)
            modality = source.get("modality", "unknown")
            score = source.get("rerank_score", source.get("score", 0))
            lecture = source.get("lecture_id", "unknown")
            image_path = source.get("image_path")
            content_preview = source.get("content", "")[:200]
            ocr_text = source.get("ocr_text", "")
            
            # Format time as MM:SS
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            
            # Get confidence badge
            confidence_badge = self.get_confidence_badge(score)
            
            # Modality emoji
            modality_emoji = {"text": "📝", "visual": "🖼️", "slides": "📊"}.get(modality, "📄")
            
            # Build source card
            html_parts.append(f"""
            <div style="border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; background: #f9fafb;">
                <div style="display: flex; gap: 12px;">
            """)
            
            # Thumbnail if available - use base64 encoding for proper display
            if image_path and Path(image_path).exists():
                try:
                    # Read and encode image as base64
                    with open(image_path, 'rb') as img_file:
                        img_data = base64.b64encode(img_file.read()).decode('utf-8')
                        img_ext = Path(image_path).suffix.lower().replace('.', '')
                        if img_ext == 'jpg':
                            img_ext = 'jpeg'
                        
                        # Create base64 data URI
                        data_uri = f"data:image/{img_ext};base64,{img_data}"
                        
                        html_parts.append(f"""
                    <div style="flex-shrink: 0;">
                        <a href="{data_uri}" target="_blank" style="display: block; text-decoration: none;">
                            <div style="cursor: pointer; border: 2px solid #d1d5db; border-radius: 4px; transition: border-color 0.2s;"
                                 onmouseover="this.style.borderColor='#3b82f6'" 
                                 onmouseout="this.style.borderColor='#d1d5db'"
                                 title="Click to view full image">
                                <img src="{data_uri}" 
                                     style="width: 140px; height: 100px; object-fit: contain; background: white; display: block;" />
                            </div>
                        </a>
                    </div>
                        """)
                except Exception as e:
                    # Fallback if image can't be loaded
                    html_parts.append(f"""
                    <div style="flex-shrink: 0; width: 140px; height: 100px; background: #e5e7eb; border-radius: 4px; display: flex; align-items: center; justify-content: center; font-size: 11px; color: #6b7280;">
                        Image unavailable
                    </div>
                    """)
            
            # Source details
            html_parts.append(f"""
                    <div style="flex: 1;">
                        <div style="margin-bottom: 6px;">
                            <strong>{i}. {modality_emoji} {modality.upper()}</strong>
                            {confidence_badge}
                        </div>
                        <div style="font-size: 13px; color: #6b7280; margin-bottom: 6px;">
                            <code style="background: #e5e7eb; padding: 2px 6px; border-radius: 3px;">{lecture}</code>
                            <span style="margin-left: 8px;">⏱️ <strong>{time_str}</strong></span>
                            <span style="margin-left: 8px; font-size: 11px; color: #6b7280;">({int(timestamp)}s)</span>
                        </div>
            """)
            
            # Show content or OCR text
            if content_preview:
                html_parts.append(f"""
                        <div style="font-size: 12px; color: #4b5563; line-height: 1.4; margin-bottom: 6px;">
                            <strong>Content:</strong> {content_preview}{"..." if len(content_preview) == 200 else ""}
                        </div>
                """)
            
            if ocr_text and modality == "slides":
                ocr_preview = ocr_text[:150]
                html_parts.append(f"""
                        <div style="font-size: 11px; color: #6b7280; line-height: 1.3; font-style: italic; background: #f3f4f6; padding: 4px 8px; border-radius: 3px;">
                            <strong>Slide Text:</strong> {ocr_preview}{"..." if len(ocr_text) > 150 else ""}
                        </div>
                """)
            
            html_parts.append("""
                    </div>
                </div>
            </div>
            """)
        
        html_parts.append('</div>')
        return "".join(html_parts)
    
    def process_query_chat(
        self,
        message: str,
        chat_history: List[Tuple[str, str]],
        lecture_filter: str,
        verbose: bool
    ):
        """Process query in chat mode with history.
        
        Args:
            message: User message
            chat_history: Previous chat exchanges
            lecture_filter: Optional lecture filter
            verbose: Show detailed analysis
            
        Returns:
            Updated chat history and other outputs
        """
        if not self.agent:
            error_msg = "❌ Error: Agent not initialized. Please restart the application."
            chat_history.append((message, error_msg))
            return chat_history, "", ""
        
        if not message.strip():
            return chat_history, "", ""
        
        try:
            # Process query
            result = self.agent.query(
                message,
                lecture_id=lecture_filter if lecture_filter else None,
                verbose=True,
                stream=False
            )
            
            # Format answer
            answer = result["answer"]
            
            # Add query enhancements info if available
            if result.get("expansions"):
                expansions_text = ", ".join(result["expansions"][:3])
                answer = f"*🔍 Query enhanced with: {expansions_text}*\n\n{answer}"
            
            # Update chat history
            chat_history.append((message, answer))
            
            # Format sources with thumbnails
            sources_html = self.format_sources_with_thumbnails(result["sources"])
            
            # Format analysis if verbose
            analysis_text = ""
            if verbose and result.get("analysis"):
                analysis = result["analysis"]
                analysis_text = "🧠 **Query Analysis:**\n\n"
                modalities = [m.value for m in analysis.get("modalities", [])]
                analysis_text += f"• **Modalities:** {modalities}\n"
                analysis_text += f"• **Temporal Reasoning:** {analysis.get('temporal', False)}\n"
                analysis_text += f"• **Visual Analysis:** {analysis.get('visual_analysis', False)}\n"
                analysis_text += f"• **Cross-Modal Linking:** {analysis.get('cross_modal', False)}\n"
                reasoning = analysis.get('reasoning')
                if reasoning:
                    analysis_text += f"\n**Reasoning:** {reasoning}\n"
            
            return chat_history, sources_html, analysis_text
            
        except Exception as e:
            log.error(f"Error processing query: {e}")
            error_msg = f"❌ Error: {str(e)}"
            chat_history.append((message, error_msg))
            return chat_history, "", ""
    
    def clear_chat(self):
        """Clear chat history."""
        if self.agent:
            self.agent.clear_chat_history()
        return [], "", ""


def create_app():
    """Create and configure the enhanced Gradio interface."""
    
    app_instance = EnhancedGradioApp()
    
    # Custom CSS
    custom_css = """
    .main-container {max-width: 1400px; margin: auto;}
    .chatbot {height: 600px !important;}
    .source-card {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
        background: #f9fafb;
    }
    """
    
    with gr.Blocks(
        title="🎥 Enhanced Multimodal Video RAG",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray",
        ),
        css=custom_css
    ) as demo:
        
        gr.Markdown("""
        # 🎥 Enhanced Multimodal Video RAG System
        
        ### Features:
        - 💬 **Chat Interface** with conversation memory
        - 🖼️ **Visual Thumbnails** from slides and frames
        - 🎨 **Color-coded Confidence** scores (🟢 High, 🟡 Medium, 🔴 Low)
        - 🔍 **Smart Query Enhancement** with acronym expansion
        - 🎯 **Advanced Reranking** for better results
        - 📝 **Structured Answers** with citations
        
        Ask questions about lecture videos. The system searches across:
        - 📝 **Text transcripts** (audio transcription)
        - 🖼️ **Visual frames** (key frames from videos)
        - 📊 **Slides** (extracted presentation slides)
        """)
        
        with gr.Row():
            with gr.Column(scale=3):
                # Chat interface
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=600,
                    show_label=True,
                    elem_classes=["chatbot"]
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask anything about the lectures... (e.g., What is RAG? Explain prompt engineering)",
                        lines=2,
                        scale=4
                    )
                    submit_btn = gr.Button("🔍 Send", variant="primary", scale=1)
                
                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear Chat", size="sm")
                    verbose_check = gr.Checkbox(label="Show analysis details", value=False, scale=1)
            
            with gr.Column(scale=1):
                lecture_filter = gr.Textbox(
                    label="📚 Filter by Lecture (Optional)",
                    placeholder="e.g., Lec_04",
                    lines=1
                )
                
                gr.Markdown("### 💡 Example Questions")
                example_buttons = [
                    ("📖 What is RAG?", "What is Retrieval Augmented Generation (RAG) and how does it work?"),
                    ("✍️ Prompt Engineering", "Explain prompt engineering techniques"),
                    ("🤖 Agentic AI", "What is agentic AI? Show me diagrams if available"),
                    ("🔧 Fine-tuning", "Explain LLM fine-tuning methods"),
                    ("🛡️ AI Safety", "What are AI safety concerns?"),
                    ("⚙️ LLMOps", "Explain LLMOps best practices"),
                    ("📊 Compare Concepts", "Compare attention mechanism in Lecture 2 vs Lecture 4"),
                ]
                
                for btn_label, example_query in example_buttons:
                    btn = gr.Button(btn_label, size="sm")
                    btn.click(
                        lambda q=example_query: q,
                        outputs=[msg]
                    )
        
        # Output sections below chat
        with gr.Accordion("📚 Sources & Thumbnails", open=True):
            sources_output = gr.HTML(label="Retrieved Sources")
            gr.Markdown("""
            💡 **Tip:** Click on any thumbnail to view the full-size image in a new tab
            """)
        
        with gr.Accordion("🧠 Query Analysis", open=False):
            analysis_output = gr.Markdown()
        
        # Event handlers
        submit_btn.click(
            fn=app_instance.process_query_chat,
            inputs=[msg, chatbot, lecture_filter, verbose_check],
            outputs=[chatbot, sources_output, analysis_output]
        ).then(
            lambda: "",
            outputs=[msg]
        )
        
        msg.submit(
            fn=app_instance.process_query_chat,
            inputs=[msg, chatbot, lecture_filter, verbose_check],
            outputs=[chatbot, sources_output, analysis_output]
        ).then(
            lambda: "",
            outputs=[msg]
        )
        
        clear_btn.click(
            fn=app_instance.clear_chat,
            outputs=[chatbot, sources_output, analysis_output]
        )
        
        # Footer
        gr.Markdown("""
        ---
        ### 🔧 System Status
        
        **Models:**
        - 🖼️ CLIP ViT-L/14 (vision embeddings)
        - 🎙️ Whisper Large-v3 (transcription)
        - 📝 Nomic Embed v1.5 (text embeddings)
        - 🤖 Llama 3.1/3.2 (reasoning & vision)
        
        **Infrastructure:**
        - ✅ Vector DB: Qdrant (localhost:6333)
        - ✅ LLM: Ollama (localhost:11434)
        - ✅ Reranking: Active
        - ✅ Query Enhancement: Active
        
        *Built with 100% open-source models | No API costs | Full privacy*
        """)
    
    return demo


def main():
    """Launch the enhanced Gradio app."""
    demo = create_app()
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=settings.gradio_port,
        share=settings.gradio_share,
        show_error=True
    )


if __name__ == "__main__":
    main()
