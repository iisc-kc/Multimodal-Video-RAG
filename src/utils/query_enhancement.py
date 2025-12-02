"""Query enhancement utilities for better retrieval."""

import re
from typing import List, Tuple

class QueryEnhancer:
    """Enhance queries with expansion and rewriting."""
    
    # Common AI/ML acronym expansions
    ACRONYM_EXPANSIONS = {
        "RAG": "Retrieval Augmented Generation",
        "LLM": "Large Language Model",
        "GPT": "Generative Pre-trained Transformer",
        "BERT": "Bidirectional Encoder Representations from Transformers",
        "NLP": "Natural Language Processing",
        "CV": "Computer Vision",
        "ML": "Machine Learning",
        "AI": "Artificial Intelligence",
        "RL": "Reinforcement Learning",
        "DL": "Deep Learning",
        "CNN": "Convolutional Neural Network",
        "RNN": "Recurrent Neural Network",
        "LSTM": "Long Short-Term Memory",
        "GAN": "Generative Adversarial Network",
        "VAE": "Variational Autoencoder",
        "ViT": "Vision Transformer",
        "CLIP": "Contrastive Language-Image Pre-training",
        "PEFT": "Parameter Efficient Fine-Tuning",
        "LoRA": "Low-Rank Adaptation",
        "API": "Application Programming Interface",
        "LLMOps": "Large Language Model Operations",
        "MLOps": "Machine Learning Operations",
        "RLHF": "Reinforcement Learning from Human Feedback",
        "PINN": "Physics-Informed Neural Network",
        "FL": "Federated Learning"
    }
    
    def enhance_query(self, query: str) -> Tuple[str, List[str]]:
        """Enhance query with expansions and alternatives.
        
        Args:
            query: Original query
            
        Returns:
            Tuple of (enhanced_query, expansion_terms)
        """
        enhanced = query
        expansions = []
        
        # Find and expand acronyms
        words = query.split()
        for word in words:
            # Remove punctuation for matching
            clean_word = re.sub(r'[^\w\s]', '', word).upper()
            if clean_word in self.ACRONYM_EXPANSIONS:
                expansion = self.ACRONYM_EXPANSIONS[clean_word]
                expansions.append(expansion)
                # Add expansion to query for better context
                enhanced += f" ({expansion})"
        
        # Add semantic variations
        variations = self._generate_variations(query)
        
        return enhanced, expansions + variations
    
    def _generate_variations(self, query: str) -> List[str]:
        """Generate semantic variations of the query.
        
        Args:
            query: Original query
            
        Returns:
            List of variations
        """
        variations = []
        query_lower = query.lower()
        
        # Common question variations
        if "what is" in query_lower or "what are" in query_lower:
            variations.extend([
                query.replace("what is", "define"),
                query.replace("what are", "define"),
                "definition of " + query.split("what is")[-1].strip() if "what is" in query_lower else ""
            ])
        
        if "how does" in query_lower or "how to" in query_lower:
            variations.extend([
                query.replace("how does", "explain"),
                query.replace("how to", "steps for")
            ])
        
        if "explain" in query_lower:
            variations.append(query.replace("explain", "describe"))
        
        # Remove empty strings
        variations = [v for v in variations if v.strip()]
        
        return variations[:3]  # Limit to top 3 variations
    
    def expand_acronyms_in_text(self, text: str) -> str:
        """Expand acronyms in a text string.
        
        Args:
            text: Input text
            
        Returns:
            Text with expanded acronyms
        """
        result = text
        for acronym, expansion in self.ACRONYM_EXPANSIONS.items():
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(acronym) + r'\b'
            result = re.sub(pattern, f"{acronym} ({expansion})", result, count=1)
        return result
