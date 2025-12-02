"""SigLIP vision embedder for image encoding."""

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from typing import Union, List
import numpy as np

from ..utils.logger import log
from ..utils.config import settings


class SigLIPEmbedder:
    """SigLIP vision model for image embeddings."""
    
    def __init__(self, model_name: str = None, device: str = "cuda"):
        """Initialize SigLIP embedder.
        
        Args:
            model_name: HuggingFace model name (default from settings)
            device: Device to run model on
        """
        self.model_name = model_name or settings.vision_embedding_model
        self.device = device if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load SigLIP model and processor."""
        log.info(f"Loading SigLIP model: {self.model_name} on {self.device}")
        
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            
            # Get embedding dimension
            with torch.no_grad():
                dummy_image = Image.new('RGB', (224, 224))
                inputs = self.processor(images=dummy_image, return_tensors="pt").to(self.device)
                outputs = self.model.get_image_features(**inputs)
                self.embedding_dim = outputs.shape[-1]
            
            log.info(f"SigLIP model loaded successfully, dimension: {self.embedding_dim}")
            
        except Exception as e:
            log.error(f"Failed to load SigLIP model: {e}")
            raise
    
    @torch.no_grad()
    def embed_image(self, image: Union[Image.Image, str]) -> np.ndarray:
        """Embed a single image."""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        image_features = self.model.get_image_features(**inputs)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()[0]
    
    @torch.no_grad()
    def embed_images(self, images: List[Union[Image.Image, str]], batch_size: int = 8) -> np.ndarray:
        """Embed multiple images in batches.
        
        Args:
            images: List of PIL Images or paths
            batch_size: Number of images per batch
            
        Returns:
            Array of embeddings
        """
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Load and convert images
            pil_images = []
            for img in batch:
                if isinstance(img, str):
                    pil_images.append(Image.open(img).convert('RGB'))
                else:
                    pil_images.append(img)
            
            # Process batch
            inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
            batch_features = self.model.get_image_features(**inputs)
            
            # Normalize
            batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
            
            embeddings.append(batch_features.cpu().numpy())
        
        return np.vstack(embeddings)
    
    @torch.no_grad()
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """Embed text using SigLIP's text encoder.
        
        Args:
            text: Single text string or list of strings
            
        Returns:
            Text embedding(s)
        """
        if isinstance(text, str):
            text = [text]
        
        inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        text_features = self.model.get_text_features(**inputs)
        
        # Normalize
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        embeddings = text_features.cpu().numpy()
        return embeddings[0] if len(text) == 1 else embeddings
