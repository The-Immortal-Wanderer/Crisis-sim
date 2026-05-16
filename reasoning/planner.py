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
    
    planner_logger.info(f"🎯 MAKING PLAN with {strategy.upper()} strategy")
    planner_logger.info(f"📝 CONTEXT SUMMARY:")
    planner_logger.info(f"   - Agents: {len(context.get('agents', []))}")
    planner_logger.info(f"   - Survivors: {len(context.get('survivors', []))}")
    planner_logger.info(f"   - Fires: {len(context.get('fires', []))}")
    planner_logger.info(f"   - Rubble: {len(context.get('rubble', []))}")
    planner_logger.info(f"   - Tick: {context.get('tick', 'unknown')}")
    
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
        
        planner_logger.info(f"🔍 STRATEGY RESPONSE - Kind: {kind}")
        
        if kind == "final":
            try:
                plan = json.loads(payload)
                planner_logger.info(f"✅ PARSED PLAN:")
                planner_logger.info(f"   - Commands: {len(plan.get('commands', []))}")
                for i, cmd in enumerate(plan.get('commands', [])[:5]):  # Show first 5 commands
                    planner_logger.info(f"   - Cmd {i+1}: {cmd}")
                if len(plan.get('commands', [])) > 5:
                    planner_logger.info(f"   - ... and {len(plan.get('commands', [])) - 5} more")
                return plan
            except Exception as e:
                planner_logger.error(f"❌ Failed to parse strategy response: {e}")
                planner_logger.error(f"   Raw payload: {payload[:200]}...")
                return {"commands": []}
        else:
            # For future extension with multi-step planning
            planner_logger.warning(f"Non-final plan kind '{kind}' not yet supported")
            return {"commands": []}
            
    except Exception as e:
        planner_logger.error(f"❌ Strategy {strategy} failed: {e}")
        return {"commands": []}
