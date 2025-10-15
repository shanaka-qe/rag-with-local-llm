"""
Configuration for Local RAG Solution
"""

import os
from pathlib import Path
from utils.prompt_templates import (
    format_prompt,
    get_system_prompt,
    get_available_styles,
    add_custom_template,
    DEFAULT_PROMPT_STYLE
)


class Settings:
    """Simple settings for RAG system"""
    
    # Embedding model
    EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
    EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if you have GPU
    
    # ChromaDB settings
    CHROMA_DIR = "./data/chroma_db"
    COLLECTION_NAME = "rag_documents"
    
    # Document processing
    CHUNK_SIZE = 800  # Smaller chunks for better processing
    CHUNK_OVERLAP = 150
    
    # Local Llama model
    LLM_MODEL_PATH = "./models/llama"  # Path to your Llama model
    LLM_DEVICE = "cpu"
    LLM_TEMPERATURE = 0.7
    LLM_MAX_TOKENS = 512
    
    # Default prompt style (defined in config/prompt_templates.py)
    DEFAULT_PROMPT_STYLE = DEFAULT_PROMPT_STYLE
    
    # Query prompt for mxbai embedding
    QUERY_PROMPT = "Represent this sentence for searching relevant passages:"
    
    def __init__(self):
        # Create data directory
        Path("./data").mkdir(exist_ok=True)
        Path("./data/chroma_db").mkdir(exist_ok=True)
        Path("./data/documents").mkdir(exist_ok=True)
    
    def get_embedding_model(self):
        """Get embedding model name"""
        return self.EMBEDDING_MODEL
    
    def get_llm_model_path(self):
        """Get LLM model path"""
        return self.LLM_MODEL_PATH
    
    def format_query(self, query):
        """Format query for mxbai model"""
        return f"{self.QUERY_PROMPT} {query}"
    
    def format_rag_prompt(self, context, question, style="default"):
        """
        Format RAG prompt with specified style
        
        Args:
            context: Retrieved document context
            question: User's question
            style: Prompt style (default, formal, conversational, technical)
            
        Returns:
            Formatted prompt string
        """
        # Use the format_prompt function from prompt_templates module
        return format_prompt(context, question, style)
    
    def get_system_prompt(self, style="default"):
        """Get the system prompt for specified style"""
        # Use the get_system_prompt function from prompt_templates module
        return get_system_prompt(style)
    
    def get_available_styles(self):
        """Get list of available prompt styles"""
        # Use the get_available_styles function from prompt_templates module
        return get_available_styles()
    
    def add_custom_template(self, name, system_prompt, template):
        """
        Add a custom prompt template
        
        Args:
            name: Template name
            system_prompt: System prompt text
            template: Template string with {system_prompt}, {context}, {question} placeholders
        """
        # Use the add_custom_template function from prompt_templates module
        add_custom_template(name, system_prompt, template)


# Global settings instance
settings = Settings()