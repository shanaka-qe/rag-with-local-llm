"""
Simple LLM utilities for local Llama usage
"""

import ollama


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
        'llama3:latest',
        'llama2:latest',
        'qwen3',
        'deepseek-coder',
        'phi'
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
                print(f"🤖 Auto-detected model: {model_name}")
            else:
                print("⚠️  No Ollama models found!")
                print("💡 Install a model with: ollama pull llama3.2")
        
        self.model_name = model_name
    
    def generate_answer(self, context: str, question: str) -> str:
        """
        Generate an answer from the context and question
        
        Args:
            context: The retrieved document text
            question: The user's question
            
        Returns:
            The generated answer
        """
        # Check if we have a valid model
        if not self.model_name:
            return "Error: No Ollama model available. Install one with: ollama pull llama3.2"
        
        # Build the prompt
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        
        try:
            # Call Ollama to generate answer
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                options={'temperature': 0.7, 'num_predict': 512}
            )
            
            # Return the answer
            return response['response'].strip()
            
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
        print("   ollama pull llama3.1")
        print("   ollama pull mistral")
    else:
        for i, model in enumerate(models, 1):
            print(f"  {i}. {model}")
    
    print("=" * 60)
