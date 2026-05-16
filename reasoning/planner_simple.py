# planner.py - Agent planning system with strategy integration

import json
import logging

# Set up logging for planner
logging.basicConfig(level=logging.INFO)
planner_logger = logging.getLogger('Planner')

def make_plan(context, strategy="react", scratchpad=""):
    """
    Create a plan using the specified strategy.
    
    Args:
        context: Current world state/context
        strategy: Strategy to use ("react", "reflexion", "cot")
        scratchpad: Previous conversation history for context
        
    Returns:
        dict: Plan containing "commands" list
    """
    try:
        if strategy == "react":
            from reasoning.react import react_plan
            kind, payload = react_plan(context, scratchpad=scratchpad)
        elif strategy == "reflexion":
            from reasoning.reflexion import reflexion_plan
            kind, payload = reflexion_plan(context, scratchpad=scratchpad)
        elif strategy == "cot" or strategy == "chain_of_thought":
            from reasoning.cot import cot_plan
            kind, payload = cot_plan(context, scratchpad=scratchpad)
        else:
            # Default to ReAct for backward compatibility
            planner_logger.warning(f"Unknown strategy '{strategy}', defaulting to ReAct")
            from reasoning.react import react_plan
            kind, payload = react_plan(context, scratchpad=scratchpad)
        
        if kind == "final":
            try:
                return json.loads(payload)
            except Exception as e:
                planner_logger.error(f"Failed to parse strategy response: {e}")
                return {"commands": []}
        else:
            # For future extension with multi-step planning
            planner_logger.warning(f"Non-final plan kind '{kind}' not yet supported")
            return {"commands": []}
            
    except Exception as e:
        planner_logger.error(f"Strategy {strategy} failed: {e}")
        return {"commands": []}
