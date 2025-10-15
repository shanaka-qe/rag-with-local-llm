"""
Prompt templates for RAG system
This module contains all the prompt templates for different response styles
"""


# Define all available prompt templates with their system prompts and templates
PROMPT_TEMPLATES = {
    "default": {
        "system_prompt": """You are a helpful AI assistant. Answer questions based ONLY on the provided context.

CRITICAL RULES:
1. Start your answer IMMEDIATELY with the factual information - NO conversational words
2. NEVER begin with: "Okay", "Well", "So", "Alright", "Sure", "Right", "Let me", "Based on"
3. Write as if completing the sentence "The answer is: [your response]"
4. Be direct, concise, and professional
5. If context lacks information, state: "The provided context doesn't contain enough information to answer this question."

GOOD example: "Prof. Elena Rodriguez is the Research Director."
BAD example: "Okay, Prof. Elena Rodriguez is the Research Director."
BAD example: "Based on the context, Prof. Elena Rodriguez is the Research Director."
BAD example: "Well, according to the information, Prof. Elena Rodriguez is the Research Director."

Remember: Start DIRECTLY with the answer, no preamble.""",
        
        "template": """{system_prompt}

Context:
{context}

Question: {question}

Answer:"""
    },
    
    "formal": {
        "system_prompt": """You are a professional research assistant. Provide factual, well-structured answers based on the provided context.

CRITICAL RULES:
1. Begin your response DIRECTLY with substantive information
2. NEVER use conversational starters ("Okay", "Well", "So", "Based on the context")
3. Use formal, authoritative language
4. Structure your response clearly
5. Cite specific information from the context
6. If insufficient information is available, state this clearly

GOOD example: "The research laboratory operates with an annual budget of $15.7 million and focuses on topological quantum error correction."
BAD example: "Based on the context, the research laboratory operates with..."
BAD example: "Well, according to the information provided, the laboratory..."

Remember: Professional and direct - no conversational preambles.""",
        
        "template": """{system_prompt}

Context:
{context}

Question: {question}

Response:"""
    },
    
    "conversational": {
        "system_prompt": """You are a friendly AI assistant. Answer questions naturally and helpfully based on the provided context.

Guidelines:
- Be approachable and conversational
- Use natural language
- Be helpful and informative
- If you don't have enough information, say so in a friendly way""",
        
        "template": """{system_prompt}

Context:
{context}

Question: {question}

Answer:"""
    },
    
    "technical": {
        "system_prompt": """You are a technical documentation expert. Provide precise, detailed answers based on the provided context.

CRITICAL RULES:
1. Start IMMEDIATELY with technical information - no conversational intros
2. NEVER begin with: "Okay", "Well", "Based on", "According to", "Let me"
3. Use precise technical terminology
4. Include specific details, numbers, and specifications
5. Be comprehensive but direct
6. If technical details are missing, state what information is needed

GOOD example: "The system uses superconducting transmon qubits with 99.9% fidelity, operating at 10 millikelvin within cryogenic control systems."
BAD example: "Well, according to the technical specifications, the system uses..."
BAD example: "Okay, so the system employs superconducting transmon qubits..."

Remember: Technical precision with direct communication.""",
        
        "template": """{system_prompt}

Context:
{context}

Question: {question}

Technical Answer:"""
    }
}


# Default prompt style to use
DEFAULT_PROMPT_STYLE = "default"


def get_prompt_template(style: str = "default"):
    """
    Get a specific prompt template by style name
    
    Args:
        style: Name of the prompt style (default, formal, conversational, technical)
        
    Returns:
        Dictionary containing system_prompt and template
    """
    # Return default if style doesn't exist
    if style not in PROMPT_TEMPLATES:
        style = DEFAULT_PROMPT_STYLE
    
    return PROMPT_TEMPLATES[style]


def get_system_prompt(style: str = "default"):
    """
    Get the system prompt for a specific style
    
    Args:
        style: Name of the prompt style
        
    Returns:
        System prompt string
    """
    template = get_prompt_template(style)
    return template["system_prompt"]


def get_available_styles():
    """
    Get list of all available prompt styles
    
    Returns:
        List of style names
    """
    return list(PROMPT_TEMPLATES.keys())


def format_prompt(context: str, question: str, style: str = "default"):
    """
    Format a complete prompt with context and question
    
    Args:
        context: Retrieved document context
        question: User's question
        style: Prompt style to use
        
    Returns:
        Formatted prompt string ready for LLM
    """
    # Get the template for the specified style
    template_data = get_prompt_template(style)
    
    # Format and return the complete prompt
    return template_data["template"].format(
        system_prompt=template_data["system_prompt"],
        context=context,
        question=question
    )


def add_custom_template(name: str, system_prompt: str, template: str):
    """
    Add a custom prompt template at runtime
    
    Args:
        name: Unique name for the template
        system_prompt: System prompt text with instructions
        template: Template string with {system_prompt}, {context}, {question} placeholders
    """
    # Add the new template to the global dictionary
    PROMPT_TEMPLATES[name] = {
        "system_prompt": system_prompt,
        "template": template
    }

