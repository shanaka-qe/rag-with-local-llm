"""
Simple LLM utilities for local Llama usage
"""

import sys
from pathlib import Path
import ollama

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings


def list_available_models():
    """
    Get list of all available Ollama models on your system
    
    Returns:
        List of model names
    """
    try:
        # Get all models from Ollama
        models_response = ollama.list()
        
        # Extract model names from the ListResponse object
        model_names = []
        if hasattr(models_response, 'models'):
            for model in models_response.models:
                # Each model object has a 'model' attribute with the name
                if hasattr(model, 'model'):
                    model_names.append(model.model)
        
        return model_names
    except Exception as e:
        print(f"⚠️  Could not list models: {e}")
        return []


def get_best_available_model():
    """
    Find the best available Llama model on your system
    
    Returns:
        Name of the best available model, or None if no models found
    """
    # Get all available models
    available_models = list_available_models()
    
    if not available_models:
        return None
    
    # Preferred models in order (best to worst)
    preferred_models = [
        'gemma3:12b',
        'gemma3:4b',
        'llama3:latest',
        'llama2:latest',
        'qwen3'
    ]
    
    # Check if any preferred model is available
    for preferred in preferred_models:
        for available in available_models:
            if preferred in available.lower():
                return available
    
    # If no preferred model found, return the first available one
    return available_models[0]


class LocalLLM:
    """Simple wrapper for local Llama model using Ollama"""
    
    def __init__(self, model_name: str = None):
        """
        Initialize the LLM with a model name
        
        Args:
            model_name: Name of the Ollama model to use (if None, auto-detect best model)
        """
        # If no model specified, find the best available one
        if model_name is None:
            model_name = get_best_available_model()
            if model_name:
                print(f"🤖 Thinking...")
            else:
                print("⚠️  No Ollama local models found!")
        
        self.model_name = model_name
    
    def generate_answer(self, context: str, question: str, prompt_style: str = "default") -> str:
        """
        Generate an answer from the context and question
        
        Args:
            context: The retrieved document text
            question: The user's question
            prompt_style: Style of prompt to use (default, formal, conversational, technical)
            
        Returns:
            The generated answer
        """
        # Check if we have a valid model
        if not self.model_name:
            return "Error: No Ollama model available. Install one with: ollama pull llama3.2"
        
        # Use the prompt template from settings
        prompt = settings.format_rag_prompt(context, question, style=prompt_style)
        
        try:
            # Call Ollama to generate answer
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                options={'temperature': 0.7, 'num_predict': 512}
            )
            
            # Get the response and clean it
            answer = response['response'].strip()
            
            # Quick fix: Remove common conversational starters
            starters_to_remove = [
                "Okay, ", "Okay ", "Okay",
                "Well, ", "Well ", "Well",
                "So, ", "So ", "So",
                "Alright, ", "Alright ", "Alright",
                "Sure, ", "Sure ", "Sure",
                "Right, ", "Right ", "Right"
            ]
            
            for starter in starters_to_remove:
                if answer.startswith(starter):
                    answer = answer[len(starter):].strip()
                    break
            
            return answer
            
        except Exception as e:
            # Return error if something fails
            return f"Error: {e}"
    
    def is_available(self) -> bool:
        """Check if Ollama and the model are available"""
        # Check if we have a model name
        if not self.model_name:
            return False
        
        try:
            # Test with a simple prompt
            ollama.generate(
                model=self.model_name,
                prompt="Test",
                options={'num_predict': 1}
            )
            return True
        except:
            return False


def create_llm(model_name: str = None) -> LocalLLM:
    """
    Create a new LLM instance
    
    Args:
        model_name: Name of the model to use (if None, auto-detect)
        
    Returns:
        LocalLLM instance
    """
    return LocalLLM(model_name=model_name)


def show_available_models():
    """Print all available models on the system"""
    print("\n📋 Available Ollama Models:")
    print("=" * 60)
    
    models = list_available_models()
    
    if not models:
        print("❌ No models found!")
        print("\n💡 Install a model with:")
        print("   ollama pull llama3.2")
    else:
        for i, model in enumerate(models, 1):
            print(f"  {i}. {model}")
    
    print("=" * 60)
