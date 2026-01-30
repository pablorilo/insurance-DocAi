# src/extraction/llm_client.py
"""
Cliente LLM unificado que soporta OpenAI y Anthropic.
"""

import os
from enum import Enum
from typing import Optional
from langchain_core.language_models import BaseChatModel


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


# Modelos disponibles por proveedor
AVAILABLE_MODELS = {
    LLMProvider.OPENAI: [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
    ],
    LLMProvider.ANTHROPIC: [
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-3-opus-20240229",
    ],
}

# Modelo por defecto para cada proveedor
DEFAULT_MODELS = {
    LLMProvider.OPENAI: "gpt-4o-mini",
    LLMProvider.ANTHROPIC: "claude-sonnet-4-20250514",
}


def get_llm_client(
    provider: Optional[LLMProvider] = None,
    model: Optional[str] = None,
    temperature: float = 0,
) -> BaseChatModel:
    """
    Obtiene un cliente LLM según el proveedor especificado.
    
    Si no se especifica proveedor, detecta automáticamente según
    las API keys disponibles en el entorno.
    
    Args:
        provider: Proveedor a usar (openai/anthropic)
        model: Modelo específico (opcional, usa default si no se especifica)
        temperature: Temperatura para generación (default 0 para extracción)
    
    Returns:
        Cliente LLM de LangChain
    
    Raises:
        ValueError: Si no hay API key configurada
    
    Ejemplo:
        # Auto-detectar proveedor
        llm = get_llm_client()
        
        # Usar Anthropic específicamente
        llm = get_llm_client(provider=LLMProvider.ANTHROPIC)
        
        # Usar modelo específico
        llm = get_llm_client(
            provider=LLMProvider.ANTHROPIC, 
            model="claude-3-5-haiku-20241022"
        )
    """
    # Auto-detectar proveedor si no se especifica
    if provider is None:
        provider = _detect_provider()
    
    # Obtener modelo por defecto si no se especifica
    if model is None:
        model = DEFAULT_MODELS[provider]
    
    # Crear cliente según proveedor
    if provider == LLMProvider.OPENAI:
        return _get_openai_client(model, temperature)
    elif provider == LLMProvider.ANTHROPIC:
        return _get_anthropic_client(model, temperature)
    else:
        raise ValueError(f"Proveedor no soportado: {provider}")


def _detect_provider() -> LLMProvider:
    """Detecta el proveedor según las API keys disponibles."""
    # Prioridad: Anthropic > OpenAI (Claude es mejor para extracción)
    if os.getenv("ANTHROPIC_API_KEY"):
        return LLMProvider.ANTHROPIC
    elif os.getenv("OPENAI_API_KEY"):
        return LLMProvider.OPENAI
    else:
        raise ValueError(
            "No se encontró API key. Configura ANTHROPIC_API_KEY o OPENAI_API_KEY"
        )


def _get_openai_client(model: str, temperature: float) -> BaseChatModel:
    """Crea cliente de OpenAI."""
    from langchain_openai import ChatOpenAI
    
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY no configurada")
    
    return ChatOpenAI(
        model=model,
        temperature=temperature,
    )


def _get_anthropic_client(model: str, temperature: float) -> BaseChatModel:
    """Crea cliente de Anthropic."""
    from langchain_anthropic import ChatAnthropic
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ValueError("ANTHROPIC_API_KEY no configurada")
    
    return ChatAnthropic(
        model=model,
        temperature=temperature,
    )


def get_available_providers() -> list[LLMProvider]:
    """Retorna los proveedores disponibles según las API keys configuradas."""
    providers = []
    
    if os.getenv("OPENAI_API_KEY"):
        providers.append(LLMProvider.OPENAI)
    if os.getenv("ANTHROPIC_API_KEY"):
        providers.append(LLMProvider.ANTHROPIC)
    
    return providers


def get_provider_info() -> dict:
    """Retorna información sobre los proveedores configurados."""
    return {
        "available_providers": [p.value for p in get_available_providers()],
        "default_models": {k.value: v for k, v in DEFAULT_MODELS.items()},
        "all_models": {k.value: v for k, v in AVAILABLE_MODELS.items()},
    }


