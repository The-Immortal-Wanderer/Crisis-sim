from typing import Dict, Any, Optional
import json


_llm_interactions: list = []


def log_llm_interaction(prompt: str, response: str, parsed_plan: Dict[str, Any]):
    """Log an LLM interaction for debugging/display."""
    _llm_interactions.append(
        {"prompt": prompt, "response": response, "plan": parsed_plan}
    )
    # Keep only last 10 interactions
    if len(_llm_interactions) > 10:
        _llm_interactions.pop(0)


def get_last_interaction() -> Optional[Dict[str, Any]]:
    """Get the most recent LLM interaction."""
    if _llm_interactions:
        return _llm_interactions[-1]
    return None


def clear_interactions():
    """Clear LLM interaction history."""
    _llm_interactions.clear()
