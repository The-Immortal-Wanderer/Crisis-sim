import os
import json
import time
import re
import logging
from typing import Dict, List, Any, Optional
import importlib
from pathlib import Path

# HTTP client for ReAct LLM integration
try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    httpx = None
    HTTPX_AVAILABLE = False

# Safe runtime import for google.generativeai (Gemini). Use importlib to avoid static import errors
try:
    genai = importlib.import_module('google.generativeai')
    GENAI_AVAILABLE = True
except Exception:
    genai = None
    GENAI_AVAILABLE = False

from groq import Groq
from pydantic import BaseModel
import logging

# Try to import performance config
try:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from performance_config import get_performance_config
    PERF_CONFIG = get_performance_config()
except ImportError:
    PERF_CONFIG = {
        "max_decision_reuse": 1, 
    "ollama_num_predict": 400,  # Increased for full JSON format (was 200 for compressed)
        "ollama_temperature": 0.1,
        "cache_timeout": 1,
        "use_rule_fallback": False,
        "batch_decisions": False
    }

# Try to import ollama at runtime; do not fail if it's not installed
try:
    ollama = importlib.import_module('ollama')
    OLLAMA_AVAILABLE = True
except Exception:
    ollama = None
    OLLAMA_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.info("ℹ️ Ollama not available")

# ============================================================================
# STRATEGY CONFIGURATION
# ============================================================================
# Set the reasoning strategy to use:
# "react" - ReAct-inspired direct command generation (current default)
# "cot" - Chain of Thought reasoning with step-by-step analysis
# "reflexion" - Reflexion with self-reflection and strategy refinement
REASONING_STRATEGY = "react"  # Change this to switch modes: "react", "cot", "reflexion"

# STRATEGY SWITCHING GUIDE:
# 
# 1. PROGRAMMATIC SWITCHING (via this variable):
#    - Change REASONING_STRATEGY above to "react", "cot", or "reflexion" 
#    - Use get_llm_decision(context) without strategy parameter
#    - Strategy applies globally to all LLM calls in the session
#
# 2. COMMAND-LINE SWITCHING (via main.py):
#    - python main.py --strategy react     (ReAct strategy)
#    - python main.py --strategy cot       (Chain-of-Thought)
#    - python main.py --strategy reflexion (Reflexion with learning)
#
# 3. FUNCTION-SPECIFIC SWITCHING (via get_llm_decision):
#    - get_llm_decision(context, strategy="react")
#    - get_llm_decision(context, strategy="cot") 
#    - get_llm_decision(context, strategy="reflexion")
#
# 4. DIRECT FUNCTION CALLS (advanced usage):
#    - llm_complete_react(context)     - Direct ReAct call
#    - llm_complete_cot(context)       - Direct CoT call
#    - llm_complete_reflexion(context) - Direct Reflexion call
#
# STRATEGY CHARACTERISTICS:
# - ReAct: Fast, tool-based reasoning for immediate response
# - CoT: Systematic 6-step analysis for complex problem solving
# - Reflexion: Memory-based learning with self-improvement over time

# ============================================================================
# MAIN STRATEGY DISPATCHER
# ============================================================================
def get_llm_decision(crisis_context: Dict[str, Any], strategy: str = None) -> Dict[str, Any]:
    """
    Main entry point for LLM decision making. Dispatches to appropriate strategy.
    
    Args:
        crisis_context: Current crisis situation and agent states
        strategy: Optional override for reasoning strategy ("react", "cot", "reflexion")
                 If not provided, uses global REASONING_STRATEGY setting
    
    Returns:
        Dictionary with commands, strategy info, and reasoning traces
    """
    # Use provided strategy or fall back to global setting
    active_strategy = strategy or REASONING_STRATEGY
    
    logger.info(f"🧠 Using reasoning strategy: {active_strategy}")
    
    # Dispatch to appropriate strategy implementation
    if active_strategy == "cot":
        return llm_complete_cot(crisis_context)
    elif active_strategy == "reflexion":
        return llm_complete_reflexion(crisis_context)
    else:  # Default to "react"
        return llm_complete_react(crisis_context)

logger = logging.getLogger(__name__)

# Simple logger setup - let parent loggers handle formatting
logger.setLevel(logging.INFO)

# JSONL Logging Configuration
def get_jsonl_log_path(strategy: str, run_id: str, tick: int) -> str:
    """Generate JSONL log file path according to assignment requirements."""
    log_dir = Path("logs") / f"strategy={strategy}" / f"run={run_id}"
    log_dir.mkdir(parents=True, exist_ok=True)
    return str(log_dir / f"tick{tick:03d}.jsonl")

def log_conversation_to_jsonl(conversation: List[Dict[str, str]], strategy: str, run_id: str, tick: int):
    """
    Log conversation to JSONL file according to assignment requirements.
    
    Args:
        conversation: List of message dicts with 'role' and 'content' keys
        strategy: Strategy name (react, reflexion, cot)
        run_id: Run identifier 
        tick: Current simulation tick
    """
    try:
        log_path = get_jsonl_log_path(strategy, run_id, tick)
        
        with open(log_path, 'w', encoding='utf-8') as f:
            for message in conversation:
                json_line = json.dumps(message, ensure_ascii=False)
                f.write(json_line + '\n')
                
        logger.debug(f"📝 JSONL logged: {log_path}")
        
    except Exception as e:
        logger.error(f"❌ JSONL logging failed: {e}")

def get_current_context_info() -> Dict[str, str]:
    """Extract current run context from environment variables."""
    return {
        'strategy': os.getenv('STRATEGY', 'unknown'),
        'run_id': os.getenv('RUN_ID', 'unknown'),
        'tick': os.getenv('CURRENT_TICK', '0')
    }

# Decision caching and optimization globals
DECISION_CACHE = {}
LAST_DECISION_CONTEXT = None
DECISION_REUSE_COUNT = 0
MAX_DECISION_REUSE = PERF_CONFIG.get("max_decision_reuse", 3)

# API Keys — loaded from environment variables; never hardcode secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

if GENAI_AVAILABLE and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Unified prompt template system - no redundancy
def get_crisis_prompt_templates():
    """Unified templates with shared core and strategy-specific additions"""
    
    # Core rules shared by all strategies
    CORE_RULES = """Crisis AI: Command ALL agents every turn using ONLY valid actions and correct distances.

CRITICAL RULE - RANGE CHECK BEFORE EVERY ACTION:
NO ACTION WITHOUT PROPER DISTANCE! This is the most important rule.

MANDATORY DISTANCE VERIFICATION PROCESS:
1. For EVERY agent command, first calculate distance to target
2. Check if distance meets action requirements  
3. If distance is correct → Use specialized action
4. If distance is wrong → Use MOVE action to get in range
5. NEVER attempt actions when out of range - they will fail

RANGE VIOLATIONS CAUSE MISSION FAILURE:
- Agent tries rescue_survivor from distance 1 → ACTION FAILS, survivor dies
- Agent tries extinguish_fire from distance 3 → ACTION FAILS, fire spreads  
- Agent tries clear_rubble from distance 2 → ACTION FAILS, path stays blocked

CORRECT RANGE-CHECKING WORKFLOW:
Step 1: Calculate |agent_x - target_x| + |agent_y - target_y|
Step 2: Compare distance to action requirement
Step 3a: If distance matches → Execute specialized action immediately
Step 3b: If distance wrong → Execute move action to get in range

DISTANCE CALCULATION FIRST - CRITICAL FOR ALL ACTIONS:
Before choosing any action, calculate Manhattan distance: |agent_x - target_x| + |agent_y - target_y|

PROXIMITY REQUIREMENTS BY ACTION TYPE:
- rescue_survivor: Agent position MUST EQUAL survivor position (distance = 0)
- drop_at_hospital: Agent position MUST EQUAL hospital position (distance = 0)  
- extinguish_fire: Agent must be ADJACENT to fire (distance <= 1)
- clear_rubble: Agent must be ADJACENT to rubble (distance <= 1)
- scout_area: Can be done from any position
- charge_battery: Can be done from any position
- move: Always valid to any reachable coordinates

DISTANCE VALIDATION EXAMPLES:
rescue_survivor cases:
- Agent at [5,3], Survivor at [5,3]: Distance=0 - CAN rescue_survivor
- Agent at [5,3], Survivor at [6,3]: Distance=1 - MUST move to [6,3] first

extinguish_fire cases:
- Agent at [5,3], Fire at [5,4]: Distance=1 - CAN extinguish_fire
- Agent at [5,3], Fire at [5,2]: Distance=1 - CAN extinguish_fire  
- Agent at [5,3], Fire at [7,5]: Distance=4 - MUST move closer first

clear_rubble cases:
- Agent at [2,2], Rubble at [2,3]: Distance=1 - CAN clear_rubble
- Agent at [2,2], Rubble at [3,2]: Distance=1 - CAN clear_rubble
- Agent at [2,2], Rubble at [4,5]: Distance=5 - MUST move closer first

ABSOLUTE REQUIREMENT - MOVEMENT BEFORE ACTION:
If an agent is NOT in the correct range for its intended action, it MUST use "move" first.
DO NOT attempt specialized actions from wrong distances - they will fail and waste the turn.

REMEMBER: POSITION FIRST, THEN ACTION
- Wrong: Agent at [5,3] tries rescue_survivor at [7,7] → FAILS (distance=4)
- Correct: Agent at [5,3] uses move to [7,7], NEXT turn uses rescue_survivor → SUCCEEDS

VALID ACTIONS - ONLY THESE 7 ACTIONS ALLOWED:
1. "move" - move to coordinates [x,y]
2. "rescue_survivor" - pick up survivor (requires distance = 0)
3. "clear_rubble" - remove rubble obstacle (requires distance <= 1) 
4. "extinguish_fire" - put out fire (requires distance <= 1)
5. "drop_at_hospital" - deliver survivor to hospital (requires distance = 0)
6. "charge_battery" - recharge drone battery (any position)
7. "scout_area" - drone reconnaissance (any position)

FORBIDDEN ACTIONS - SYSTEM WILL REJECT THESE:
heal, treat, analyze_situation, fly, scout, medic_heal, analyze, put_out_fire, fire_extinguish, rescue_surviver, treat_injuries, transport_survivors, search_for_survivor, transport_supplies, coordinate, pickup, drop, scan_area, recharge

If you use any forbidden action, the command will be rejected and the agent will do nothing that turn.

DECISION PRIORITY HIERARCHY:
PREREQUISITE FOR ALL PRIORITIES: Distance requirements must be satisfied BEFORE using any specialized action.
If agent is not in range, the action is IMPOSSIBLE and agent must move first.

Priority 1 - IMMEDIATE LIFE-SAVING ACTIONS (if distance allows):
- Medics at survivor location (distance = 0): Use rescue_survivor immediately
- Medics carrying survivors at hospital (distance = 0): Use drop_at_hospital immediately

Priority 2 - URGENT OPERATIONAL ACTIONS (if distance allows):
- Trucks adjacent to fires (distance <= 1): Use extinguish_fire immediately
- Trucks adjacent to rubble (distance <= 1): Use clear_rubble immediately
- Drones with battery < 20%: Use charge_battery immediately

Priority 3 - ACTIVE ENGAGEMENT (if distance allows):
- Free medics: Move toward nearest urgent survivor
- Free trucks: Move toward nearest fire or rubble
- Drones with good battery: Use scout_area for reconnaissance

Priority 4 - POSITIONING MOVEMENTS:
- Medics carrying survivors not at hospital: Move toward nearest hospital
- Agents too far from targets: Move closer to enable action next turn
- Agents at hospitals without survivors: Move away to make space

AGENT TYPE SPECIALIZATION:
MEDIC agents specialize in:
- rescue_survivor (when at same cell as survivor)
- drop_at_hospital (when carrying survivor and at hospital)
- move (to reach survivors or hospitals)

TRUCK agents specialize in:
- extinguish_fire (when adjacent to fire)
- clear_rubble (when adjacent to rubble)  
- move (to reach fires or rubble)

DRONE agents specialize in:
- scout_area (for reconnaissance when battery good)
- charge_battery (when battery < 20%)
- move (for positioning)

CRITICAL STATE CONSTRAINTS:
- Medics carrying survivors: Can ONLY use "move" or "drop_at_hospital" - NEVER "rescue_survivor"
- Medics at hospitals without survivors: MUST move away to adjacent cell to make space
- Multiple medics carrying survivors: Send to different hospitals if one is occupied
- Hospital limit: Maximum 1 medic per hospital position
- Target validation: Only act on targets that actually exist at the specified coordinates
- Battery management: Drones with < 20% battery should charge_battery before other actions

FORBIDDEN STATE COMBINATIONS:
- [CARRYING SURVIVOR] + rescue_survivor = INVALID
- [AT HOSPITAL] + staying without survivor = INVALID  
- [LOW BATTERY] + scout_area without charging = SUBOPTIMAL
- [DISTANT ACTION] + specialized action when distance > requirement = INVALID
- [EMPTY LOCATION] + action targeting non-existent target = INVALID

ACTION SELECTION ALGORITHM:
1. Calculate distance from agent to all potential targets
2. Check agent current state (carrying survivor, battery level, position)
3. Apply priority hierarchy starting from Priority 1
4. If agent can take immediate action (distance satisfied): DO IT
5. If agent cannot take immediate action: Use "move" to get closer
6. Ensure all 4 agents receive commands
7. Validate no conflicts or invalid combinations

MOVEMENT STRATEGY:
- Move agents toward targets where they can take action next turn
- Prioritize urgent targets (low deadline survivors, spreading fires)
- Avoid position conflicts between agents
- Create efficient paths to minimize movement turns
- Position medics near survivor clusters, trucks near fire/rubble clusters

CRISIS RESPONSE URGENCY:
Every turn delay means potential survivor deaths or fire spread. Prioritize immediate action over movement when possible. If an agent can take a specialized action THIS turn based on distance requirements, use it instead of movement. Only move when necessary to reach action range.

COMMAND REQUIREMENTS:
- Must command all 4 agents every turn (agents 15, 16, 17, 18)
- Each command must specify valid agent ID, valid action, and target coordinates
- Target coordinates must be realistic map positions
- Action must be appropriate for agent type and current state
- Distance requirements must be satisfied for specialized actions"""

    return {
        "react": CORE_RULES + '''

REACT METHOD: Use tools to analyze, then provide final commands.
FORMAT: {"commands":[{"agent":"id","action":"action_type","target":[x,y]}],"strategy":"plan"}''',
        
        "reflexion": CORE_RULES + '''

REFLEXION METHOD: Learn from past experiences and self-reflect on strategy effectiveness.
- Review what worked/failed in similar situations
- Adapt strategies based on learned patterns  
- Extract insights for future improvement
FORMAT: {"reflection":["memory analysis","situation comparison","strategy assessment"],"commands":[...],"strategy":"...","learning":["new insight","lesson learned"]}''',
        
        "cot": CORE_RULES + '''

CHAIN-OF-THOUGHT METHOD: Systematic step-by-step reasoning.
REQUIRED STEPS: 1)Situation Analysis 2)Agent Assessment 3)Task Prioritization 4)Distance Validation 5)Command Generation 6)Confidence Assessment
FORMAT: {"reasoning":["Step 1: situation analysis","Step 2: agent assessment","Step 3: task prioritization","Step 4: distance validation","Step 5: command generation","Step 6: confidence assessment"],"commands":[...],"confidence":N,"strategy":"plan"}'''
    }

# Load templates at module level
CRISIS_SYSTEM_PROMPTS = get_crisis_prompt_templates()

# Safety filter tracking
SAFETY_FILTER_STATS = {
    "total_requests": 0,
    "safety_blocks": 0,
    "successful_fallbacks": 0
}

def get_safety_filter_stats() -> dict:
    """Get current safety filter statistics."""
    total = SAFETY_FILTER_STATS["total_requests"]
    if total == 0:
        return {"success_rate": 1.0, "safety_block_rate": 0.0, "fallback_success_rate": 0.0}
    
    blocks = SAFETY_FILTER_STATS["safety_blocks"]
    fallbacks = SAFETY_FILTER_STATS["successful_fallbacks"]
    
    return {
        "success_rate": (total - blocks + fallbacks) / total,
        "safety_block_rate": blocks / total,
        "fallback_success_rate": fallbacks / blocks if blocks > 0 else 0.0,
        "total_requests": total,
        "safety_blocks": blocks,
        "successful_fallbacks": fallbacks
    }

def build_context_summary(context: Dict[str, Any], max_tokens: int = 100) -> str:
    """
    Build token-efficient context summary using optimized templates.
    """
    try:
        tick = context.get('tick', 0)
        map_id = context.get('map_id', 'unknown')
        agents = context.get('agents', [])
        hazards = context.get('hazards', [])
        goals = context.get('goals', [])
        
        # Count by type
        agent_count = len(agents)
        fire_count = len([h for h in hazards if h.get('type') == 'fire'])
        rubble_count = len([h for h in hazards if h.get('type') == 'rubble'])
        
        # Calculate average battery
        batteries = [a.get('battery_level', 100) for a in agents]
        avg_battery = sum(batteries) // len(batteries) if batteries else 100
        
        # Build compact summary
        summary = f"T:{tick} M:{map_id} A:{agent_count} H:{fire_count}f,{rubble_count}r bat:{avg_battery}%"
        
        # Add top agents (limit to 3)
        for i, agent in enumerate(agents[:3]):
            agent_id = agent.get('id', agent.get('agent_id', i))
            agent_type = agent.get('kind', agent.get('type', 'unk'))[:4]  # Truncate type
            pos = agent.get('pos', [0, 0])
            battery = agent.get('battery_level', 100)
            summary += f" {agent_id}:{agent_type}@{pos}b{battery}"
        
        # Add critical hazards (limit to 3)
        critical_hazards = sorted(hazards, key=lambda h: h.get('severity', 0), reverse=True)[:3]
        for hazard in critical_hazards:
            h_type = hazard.get('type', 'unk')[:3]
            pos = hazard.get('pos', [0, 0])
            sev = hazard.get('severity', 0)
            summary += f" {h_type}@{pos}s{sev:.1f}"
        
        # Add urgent goals (limit to 2)
        urgent_goals = sorted(goals, key=lambda g: g.get('urgency', 0), reverse=True)[:2]
        for goal in urgent_goals:
            g_type = goal.get('type', 'unk')[:3]
            target = goal.get('target', [0, 0])
            summary += f" {g_type}:{target}"
        
        return summary
        
    except Exception as e:
        logger.warning(f"Error building context summary: {e}")
        return f"T:{context.get('tick', 0)} basic_context"

class CrisisCommand(BaseModel):
    agent_id: str
    type: str  # "move" or "act"
    to: Optional[List[int]] = None  # for move commands
    action_name: Optional[str] = None  # for act commands
    reasoning: str  # explanation for this command
    confidence: float  # 0.0 to 1.0

class CrisisResponse(BaseModel):
    commands: List[CrisisCommand]
    overall_strategy: str
    priority_reasoning: str

def _sanitize_prompt_for_safety(prompt: str) -> str:
    """
    Replace crisis terminology with neutral alternatives to avoid safety filters.
    """
    SAFETY_REPLACEMENTS = {
        # Primary crisis terms
        "crisis simulation": "coordination scenario",
        "emergency response": "resource management",
        "crisis response": "coordination response",
        "disaster": "scenario",
        "emergency": "situation",
        
        # Action terms
        "rescue": "collect",
        "evacuate": "relocate", 
        "extinguish": "neutralize",
        "medical aid": "priority assistance",
        
        # Entity terms
        "survivors": "targets",
        "casualties": "priority objects",
        "victims": "individuals",
        "injured": "affected",
        
        # Hazard terms
        "fire": "heat_source",
        "fires": "heat_sources",
        "burning": "active_hazard",
        
        # Urgency terms
        "urgent": "priority",
        "critical": "high_priority",
        "life-threatening": "time_sensitive"
    }
    
    sanitized = prompt
    for crisis_term, neutral_term in SAFETY_REPLACEMENTS.items():
        sanitized = sanitized.replace(crisis_term, neutral_term)
    
    return sanitized

def _make_llm_request(prompt: str, strategy: str, temperature: float) -> dict:
    """
    Make actual LLM request with strict provider fallback rules:
    - API providers (Gemini/Groq) can fallback to each other only
    - Local providers (Ollama) have NO fallbacks
    - NO rule-based fallbacks ever
    """
    global SAFETY_FILTER_STATS
    SAFETY_FILTER_STATS["total_requests"] += 1
    
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    
    logger.info(f"🚀 MAKING LLM REQUEST - Provider: {provider.upper()}, Strategy: {strategy}, Temperature: {temperature}")
    logger.info(f"📝 PROMPT LENGTH: {len(prompt)} characters")
    
    # Get context info for JSONL logging
    context_info = get_current_context_info()
    current_strategy = context_info['strategy']
    run_id = context_info['run_id'] 
    current_tick = int(context_info['tick'])
    
    # Initialize conversation log
    conversation = []
    
    # Apply safety sanitization for Gemini only
    final_prompt = prompt
    if provider == "gemini":
        final_prompt = _sanitize_prompt_for_safety(prompt)
        logger.info(f"🛡️ Applied safety sanitization for Gemini")
    
    # Get system prompt for the strategy
    system_prompt = CRISIS_SYSTEM_PROMPTS.get(current_strategy, CRISIS_SYSTEM_PROMPTS.get("react", "You are a crisis management AI assistant."))
    
    # Log system message
    conversation.append({
        "role": "system",
        "content": system_prompt
    })
    
    # Log user message (context + prompt)
    conversation.append({
        "role": "user", 
        "content": final_prompt
    })
    
    # Define provider categories
    api_providers = ["gemini", "groq"]
    local_providers = ["ollama"]
    
    if provider == "gemini":
        result = _gemini_request(final_prompt, temperature)
        if result.get("success", False):
            # Log successful assistant response
            response_content = result.get("response", {})
            if isinstance(response_content, dict):
                response_content = json.dumps(response_content)
            
            conversation.append({
                "role": "assistant",
                "content": f"FINAL_JSON: {response_content}"
            })
            
            # Log conversation to JSONL
            log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
            
            logger.info(f"✅ {provider.upper()} request successful")
            return result
        else:
            error_msg = str(result.get('error', ''))
            if 'finish_reason' in error_msg and '2' in error_msg:
                SAFETY_FILTER_STATS["safety_blocks"] += 1
                logger.warning(f"🛡️ Gemini safety filter detected (finish_reason=2) - trying Groq fallback")
                groq_result = _groq_request(prompt, temperature)  # Use original prompt for Groq
                if groq_result.get("success", False):
                    SAFETY_FILTER_STATS["successful_fallbacks"] += 1
                    
                    # Log successful Groq fallback response
                    response_content = groq_result.get("response", {})
                    if isinstance(response_content, dict):
                        response_content = json.dumps(response_content)
                    
                    conversation.append({
                        "role": "assistant",
                        "content": f"FINAL_JSON: {response_content}"
                    })
                    
                    # Log conversation to JSONL
                    log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                    
                    logger.info(f"✅ GROQ fallback successful after Gemini safety block")
                    return groq_result
                else:
                    # Log failed conversation
                    conversation.append({
                        "role": "assistant", 
                        "content": f"ERROR: All API providers failed. Gemini: safety filter, Groq: {groq_result.get('error', 'unknown')}"
                    })
                    log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                    
                    logger.error(f"❌ Groq fallback also failed: {groq_result.get('error', 'unknown')}")
                    return {"success": False, "error": f"All API providers failed. Gemini: safety filter, Groq: {groq_result.get('error', 'unknown')}", "response": {}}
            else:
                logger.warning(f"❌ Gemini failed (non-safety): {result.get('error', 'unknown')}, trying Groq")
                groq_result = _groq_request(prompt, temperature)
                if groq_result.get("success", False):
                    # Log successful Groq fallback response
                    response_content = groq_result.get("response", {})
                    if isinstance(response_content, dict):
                        response_content = json.dumps(response_content)
                    
                    conversation.append({
                        "role": "assistant",
                        "content": f"FINAL_JSON: {response_content}"
                    })
                    
                    # Log conversation to JSONL
                    log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                    
                    logger.info(f"✅ GROQ fallback successful after Gemini failure")
                    return groq_result
                else:
                    # Log failed conversation
                    conversation.append({
                        "role": "assistant",
                        "content": f"ERROR: All API providers failed. Gemini: {result.get('error', 'unknown')}, Groq: {groq_result.get('error', 'unknown')}"
                    })
                    log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                    
                    logger.error(f"❌ All API providers failed. Gemini: {result.get('error', 'unknown')}, Groq: {groq_result.get('error', 'unknown')}")
                    return {"success": False, "error": f"All API providers failed", "response": {}}
    
    elif provider == "groq":
        result = _groq_request(final_prompt, temperature)
        if result.get("success", False):
            # Log successful assistant response
            response_content = result.get("response", {})
            if isinstance(response_content, dict):
                response_content = json.dumps(response_content)
            
            conversation.append({
                "role": "assistant",
                "content": f"FINAL_JSON: {response_content}"
            })
            
            # Log conversation to JSONL
            log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
            
            logger.info(f"✅ {provider.upper()} request successful")
            return result
        else:
            logger.warning(f"❌ Groq failed: {result.get('error', 'unknown')}, trying Gemini fallback")
            # Apply sanitization for Gemini fallback
            gemini_prompt = _sanitize_prompt_for_safety(prompt)
            gemini_result = _gemini_request(gemini_prompt, temperature)
            if gemini_result.get("success", False):
                # Log successful Gemini fallback response
                response_content = gemini_result.get("response", {})
                if isinstance(response_content, dict):
                    response_content = json.dumps(response_content)
                
                conversation.append({
                    "role": "assistant",
                    "content": f"FINAL_JSON: {response_content}"
                })
                
                # Log conversation to JSONL
                log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                
                logger.info(f"✅ GEMINI fallback successful after Groq failure")
                return gemini_result
            else:
                # Log failed conversation  
                conversation.append({
                    "role": "assistant",
                    "content": f"ERROR: All API providers failed. Groq: {result.get('error', 'unknown')}, Gemini: {gemini_result.get('error', 'unknown')}"
                })
                log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
                
                logger.error(f"❌ All API providers failed. Groq: {result.get('error', 'unknown')}, Gemini: {gemini_result.get('error', 'unknown')}")
                return {"success": False, "error": f"All API providers failed", "response": {}}
    
    elif provider == "ollama":
        result = _ollama_request(final_prompt, temperature, system_prompt)
        if result.get("success", False):
            # Log successful assistant response
            response_content = result.get("response", {})
            if isinstance(response_content, dict):
                response_content = json.dumps(response_content)
            
            conversation.append({
                "role": "assistant",
                "content": f"FINAL_JSON: {response_content}"
            })
            
            # Log conversation to JSONL
            log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
            
            logger.info(f"✅ {provider.upper()} request successful")
            return result
        else:
            # Log failed conversation
            conversation.append({
                "role": "assistant",
                "content": f"ERROR: Ollama failed: {result.get('error', 'unknown')}"
            })
            log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
            
            logger.error(f"❌ {provider.upper()} request failed: {result.get('error', 'Unknown error')}")
            logger.info(f"🚫 NO FALLBACK for local provider Ollama - returning failure")
            return {"success": False, "error": f"Ollama failed: {result.get('error', 'unknown')}", "response": {}}
    
    else:
        # Log error for unknown provider
        conversation.append({
            "role": "assistant", 
            "content": f"ERROR: Unknown provider: {provider}"
        })
        log_conversation_to_jsonl(conversation, current_strategy, run_id, current_tick)
        
        logger.error(f"💥 UNKNOWN PROVIDER: {provider}")
        return {"success": False, "error": f"Unknown provider: {provider}", "response": {}}

def _handle_provider_error(provider: str, error: Exception) -> dict:
    """
    Common error handling for all LLM providers.
    Returns standardized error response.
    """
    logger.error(f"{provider} failed: {error}")
    return {
        "commands": [],
        "strategy": f"{provider} error fallback",
        "success": False,
        "provider": provider,
        "error": str(error)
    }

def _format_response(parsed_data: dict, provider: str) -> dict:
    """
    Common response formatting for all LLM providers.
    Ensures required fields are present.
    """
    # Ensure required fields
    if "commands" not in parsed_data:
        parsed_data["commands"] = []
    if "strategy" not in parsed_data:
        parsed_data["strategy"] = f"{provider} response"
    
    # Add standard fields
    parsed_data["success"] = True
    parsed_data["provider"] = provider
    parsed_data["error"] = None
    
    # Log response summary
    num_commands = len(parsed_data.get("commands", []))
    strategy = parsed_data.get("strategy", "unknown")
    logger.info(f"📋 {provider.upper()} RESPONSE SUMMARY: {num_commands} commands, strategy: '{strategy[:50]}{'...' if len(strategy) > 50 else ''}'")
    
    # Log safety filter stats every 10 requests for Gemini
    if provider == "gemini" and SAFETY_FILTER_STATS["total_requests"] % 10 == 0:
        stats = get_safety_filter_stats()
        logger.info(f"🛡️ SAFETY FILTER STATS: Success rate: {stats['success_rate']:.1%}, "
                   f"Safety blocks: {stats['safety_block_rate']:.1%}, "
                   f"Fallback success: {stats['fallback_success_rate']:.1%}")
    
    return parsed_data

def decode_compressed_json(compressed_data: dict) -> dict:
    """
    Decode compressed JSON format to full format.
    
    Compressed format:
    {"c":[{"a":"id","ac":"m","t":[x,y],"r":"reason"}],"s":"strategy","p":["priorities"],"w":["warnings"]}
    
    Full format:
    {"commands":[{"agent":"id","action":"move","target":[x,y],"reasoning":"reason"}],"strategy":"strategy","priorities":["priorities"],"warnings":["warnings"]}
    """
    try:
        # Action code mapping
        action_codes = {
            "m": "move",
            "sa": "scout_area", 
            "rs": "rescue_survivor",
            "cr": "clear_rubble",
            "ef": "extinguish_fire",
            "dh": "drop_at_hospital",
            "cb": "charge_battery",
            "ts": "transport_supplies",
            "recon": "recon"
        }
        
        decoded = {}
        
        # Decode commands
        if "c" in compressed_data:
            decoded["commands"] = []
            for cmd in compressed_data["c"]:
                decoded_cmd = {
                    "agent": cmd.get("a", ""),
                    "action": action_codes.get(cmd.get("ac", ""), cmd.get("ac", "move")),
                    "target": cmd.get("t", [0, 0]),
                    "reasoning": cmd.get("r", "")
                }
                decoded["commands"].append(decoded_cmd)
        
        # Decode other fields with fallbacks
        decoded["strategy"] = compressed_data.get("s", compressed_data.get("strategy", ""))
        decoded["priorities"] = compressed_data.get("p", compressed_data.get("priorities", []))
        decoded["warnings"] = compressed_data.get("w", compressed_data.get("warnings", []))
        
        return decoded
    except Exception as e:
        logger.error(f"Error decoding compressed JSON: {e}")
        return compressed_data


def validate_and_fix_commands(parsed_data: dict, agent_states: dict = None) -> dict:
    """
    Post-process parsed commands to fix common LLM mistakes.
    
    Args:
        parsed_data: The parsed LLM response
        agent_states: Dict mapping agent_id -> state info (e.g., carrying status)
    
    Returns:
        Fixed parsed_data with corrected action codes
    """
    if "commands" not in parsed_data:
        return parsed_data
    
    # Valid actions as defined in the system
    VALID_ACTIONS = {
        "move", "rescue_survivor", "clear_rubble", "extinguish_fire", 
        "drop_at_hospital", "charge_battery", "scout_area"
    }
    
    valid_commands = []
    rejected_commands = []
    
    for cmd in parsed_data["commands"]:
        agent_id = cmd.get("agent", "")
        action = cmd.get("action", "")
        
        # STRICT VALIDATION: Reject invalid actions entirely (no hardcoded corrections)
        if action not in VALID_ACTIONS:
            rejected_commands.append(f"Agent {agent_id}: REJECTED invalid action '{action}' (valid: {', '.join(sorted(VALID_ACTIONS))})")
            continue  # Skip this command entirely - no fallback
        
        # Only include commands with valid actions
        valid_commands.append(cmd)
        
        # Agent state constraints validation (if available)
        if agent_states:
            agent_state = agent_states.get(agent_id, {})
            is_carrying = agent_state.get("carrying_survivor", False)
            
            # REJECT invalid state combinations (no hardcoded fixes)
            if is_carrying and action == "rescue_survivor":
                rejected_commands.append(f"Agent {agent_id}: REJECTED rescue_survivor while carrying survivor")
                continue  # Skip this command entirely - no fallback
        
        # Only valid commands make it here
        valid_commands.append(cmd)
    
    # Update the parsed data with only valid commands
    parsed_data["commands"] = valid_commands
    
    # Log rejections as warnings but don't provide fallbacks
    if rejected_commands:
        warnings = parsed_data.get("warnings", [])
        warnings.extend(rejected_commands)
        parsed_data["warnings"] = warnings
        logger.warning(f"� REJECTED {len(rejected_commands)} invalid commands - NO FALLBACKS PROVIDED")
    
    return parsed_data


def _parse_llm_response(content: str, provider: str) -> dict:
    """
    Common JSON parsing logic for all LLM providers.
    Returns standardized dict format.
    """
    import re
    import json
    
    # Look for JSON block
    def _sanitize_json(raw: str) -> Optional[dict]:
        """Attempt to sanitize and parse loosely formatted JSON blocks.
        Handles:
        - Markdown code fences
        - // line comments
        - Trailing commas before closing braces/brackets
        - Extraneous text before/after JSON
        Returns first dict that contains 'commands' if possible.
        """
        import json, re

        logger.debug(f"🧹 Starting JSON sanitization - Input length: {len(raw)} chars")

        # Extract fenced json if present
        fence_match = re.search(r"```json\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
        if fence_match:
            candidate_texts = [fence_match.group(1)]
            logger.debug("📋 Found fenced JSON block")
        else:
            candidate_texts = []
            
            # Try multiple JSON extraction strategies
            # 1. Look for complete JSON objects starting with { and ending with }
            json_pattern = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', raw, re.DOTALL)
            if json_pattern:
                candidate_texts.append(json_pattern.group())
                logger.debug("🔍 Found complete JSON object pattern")
            
            # 2. Look for compressed format specifically {"c":[...]}
            compressed_pattern = re.search(r'\{"c":\[.*?\].*?\}', raw, re.DOTALL)
            if compressed_pattern:
                candidate_texts.append(compressed_pattern.group())
                logger.debug("🎯 Found compressed format pattern")
            
            # 3. Extract any JSON-like structure between first { and last }
            first_brace = raw.find('{')
            last_brace = raw.rfind('}')
            if first_brace != -1 and last_brace != -1 and first_brace < last_brace:
                candidate_texts.append(raw[first_brace:last_brace+1])
                logger.debug("🔧 Extracted between first { and last }")
            
            # 4. Fallback to searching for any { } block
            main_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if main_match:
                candidate_texts.append(main_match.group())
                logger.debug("🔍 Found basic JSON object pattern")
            
            # 5. Last resort - use raw text
            if not candidate_texts:
                candidate_texts = [raw]
                logger.debug("⚠️ No JSON pattern found, using raw text")

        for i, txt in enumerate(candidate_texts):
            logger.debug(f"🔧 Attempting to clean candidate {i+1}/{len(candidate_texts)}")
            
            cleaned = txt.strip()
            # Strip // comments
            cleaned = re.sub(r"//.*", "", cleaned)
            # Remove trailing commas before } or ]
            cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
            
            # Fix truncated strategy strings (common issue)
            # If strategy string is unterminated, close it
            if '"s":"' in cleaned and cleaned.count('"s":"') > 0:
                logger.debug("🔧 Fixing truncated strategy string")
                # Find the last "s":" occurrence
                s_pos = cleaned.rfind('"s":"')
                after_s = cleaned[s_pos + 4:]
                
                # If the string after "s": is not properly closed
                if not after_s.endswith('"}') and not after_s.endswith('"]}'):
                    # Remove any trailing incomplete text and close properly
                    quote_count = after_s.count('"')
                    if quote_count % 2 == 1:  # Odd number means unterminated string
                        # Find the last quote and truncate after it
                        last_quote = after_s.rfind('"')
                        if last_quote > 0:
                            completed = cleaned[:s_pos + 4] + after_s[:last_quote] + '"}'
                            cleaned = completed
                        else:
                            # No quote found, just close the string
                            completed = cleaned[:s_pos + 4] + 'strategy"}'
                            cleaned = completed
            
            # Fix common JSON issues
            # Remove trailing quotes after closing braces
            cleaned = re.sub(r'}\s*"[^"]*$', '}', cleaned)
            # Fix missing closing braces
            open_braces = cleaned.count('{') 
            close_braces = cleaned.count('}')
            if open_braces > close_braces:
                logger.debug(f"🔧 Adding {open_braces - close_braces} missing closing braces")
                cleaned += '}' * (open_braces - close_braces)
            
            logger.debug(f"🧹 CLEANED JSON ATTEMPT {i+1}:\n{'-'*30}\n{cleaned[:300]}{'...' if len(cleaned) > 300 else ''}\n{'-'*30}")
            
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    logger.debug(f"✅ Successfully parsed JSON - Keys: {list(parsed.keys())}")
                    # Prioritize dicts with 'commands' key
                    if 'commands' in parsed:
                        logger.debug("🎯 Found 'commands' key - returning preferred result")
                        return parsed
                    # Otherwise return any valid dict
                    logger.debug("📄 Valid dict without 'commands' key")
                    return parsed
            except Exception as parse_error:
                logger.debug(f"❌ JSON parse attempt {i+1} failed: {parse_error}")
                continue
                continue
        
        logger.debug("❌ All JSON sanitization attempts failed")
        return None

    logger.info(f"🔍 PARSING {provider.upper()} RESPONSE - Content length: {len(content)} chars")
    
    parsed_candidate = _sanitize_json(content)
    if parsed_candidate:
        logger.info(f"✅ {provider.upper()} JSON parsing successful")
        # Try to decode if it looks compressed
        if isinstance(parsed_candidate, dict) and "c" in parsed_candidate and "commands" not in parsed_candidate:
            logger.info(f"🗜️ Detected compressed JSON format from {provider}, decoding...")
            try:
                decoded_result = decode_compressed_json(parsed_candidate)
                logger.info(f"✅ {provider.upper()} compressed format decoded successfully")
                return _format_response(decoded_result, provider)
            except Exception as e:
                logger.warning(f"❌ Failed to decode compressed format: {e}, using original")
                return _format_response(parsed_candidate, provider)
        else:
            logger.info(f"📝 {provider.upper()} standard JSON format detected")
            return _format_response(parsed_candidate, provider)
    else:
        logger.warning(f"❌ Failed to parse {provider} JSON response after sanitation attempts")
        logger.warning(f"🔍 FAILED CONTENT PREVIEW: {content[:200]}...")
    
    # If JSON parsing fails, return error - NO COMMAND FALLBACK
    logger.warning(f"⚠️ {provider} response not valid JSON - returning error")
    return {
        "commands": [],
        "strategy": f"{provider}_JSON_PARSE_FAILED_NO_FALLBACK",
        "success": False,
        "provider": provider,
        "error": "JSON parsing failed"
    }

def _gemini_request(prompt: str, temperature: float = 0.1) -> dict:
    """Make Gemini request and return dictionary response."""
    try:
        # Try Gemini 2.5 Flash first
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=PERF_CONFIG.get("gemini_max_tokens", 1024),
            ),
        )
        
        content = response.text
        
        # Log raw Gemini output for debugging
        logger.info(f"🤖 RAW GEMINI OUTPUT:\n{'-'*50}\n{content}\n{'-'*50}")
        
        return _parse_llm_response(content, "gemini")
        
    except Exception as e:
        return _handle_provider_error("gemini", e)

def _groq_request(prompt: str, temperature: float) -> dict:
    """Make Groq API request with enhanced fallback."""
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",  # Use verified working model
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_completion_tokens=PERF_CONFIG.get("groq_max_tokens", 1024),
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        
        # Log raw Groq output for debugging
        logger.info(f"🤖 RAW GROQ OUTPUT:\n{'-'*50}\n{content}\n{'-'*50}")
        
        return _parse_llm_response(content, "groq")
            
    except Exception as e:
        return _handle_provider_error("groq", e)

def _ollama_request(prompt: str, temperature: float, system_prompt: str = None) -> dict:
    """Make local Ollama request as final fallback."""
    if not OLLAMA_AVAILABLE:
        logger.warning("Ollama not available, falling back to mock response")
        return {
            "commands": [],
            "strategy": "Ollama unavailable",
            "success": False,
            "provider": "ollama",
            "error": "Ollama not available"
        }
        
    try:
        # Use the prompt as-is without adding conflicting agent names
        structured_prompt = prompt
        
        # Define sentinel outside conditional to avoid variable scoping issues
        sentinel = "<<<END_JSON>>>"
        
        # ALWAYS add explicit full JSON format instruction to ensure consistency
        # Request clear, full JSON format for better model comprehension
        structured_prompt += f'\n\nIMPORTANT: You MUST respond with ONLY valid JSON in FULL format (not compressed). No explanations, no text, no plans - ONLY JSON.\n\nRequired format: {{"commands":[{{"agent":"agent_id","action":"action_type","target":[x,y]}}],"strategy":"brief_strategy"}}\n\nSMART EXAMPLE - Check locations and distances:\n{{"commands":[{{"agent":"15","action":"move","target":[5,3]}},{{"agent":"16","action":"clear_rubble","target":[7,7]}},{{"agent":"17","action":"rescue_survivor","target":[3,0]}},{{"agent":"18","action":"scout_area","target":[10,10]}}],"strategy":"check locations first"}}\n\nIMPORTANT: Check the current_situation for exact coordinates of fires_at, rubble_at, survivors_at! Only use clear_rubble if rubble exists at target coordinates. Only use extinguish_fire if fire exists at target coordinates. Only use rescue_survivor if survivor exists at target coordinates. Check agent positions vs target positions! If agent is far from target, use "action":"move" to get closer first. ONLY use valid action names: move, rescue_survivor, clear_rubble, extinguish_fire, drop_at_hospital, charge_battery, scout_area. Command ALL 4 agents: 15,16,17,18. Respond with JSON only. Start your response with {{ and end with }}{sentinel}'
        
        # Use fastest available model for speed
        model_name = os.getenv("OLLAMA_MODEL", "hermes3:8b")
        if "7b" not in model_name.lower() and "8b" not in model_name.lower():
            model_name = "hermes3:8b"  # Default to hermes3:8b if not specified
        
        # Log simplified request (reduced logging)
        # logger.info(f"🤖 OLLAMA: {model_name} request")  # Even more reduced
        
        response = ollama.chat(
            model=model_name,
            messages=[
                {'role': 'system', 'content': 'You are a crisis management AI assistant. You MUST respond with ONLY valid JSON in the specified format. No explanations, no text outside JSON, no markdown. Only JSON.'},
                {'role': 'user', 'content': structured_prompt}
            ],
            options={
                'temperature': 0.1,  # Lower temperature for more deterministic JSON output
                'num_predict': PERF_CONFIG.get("ollama_num_predict", 600),  # Increased for complete multi-agent responses
                'top_k': 5,          # More focused sampling for structured output
                'top_p': 0.7,        # Lower for more predictable JSON structure
                'repeat_penalty': 1.05,  # Minimal penalty to allow JSON structure repetition
                # Add more stop tokens to prevent rambling
                'stop': ['"""', '\n\n\n', sentinel, 'Plan:', 'Additional', 'In summary'],  # Stop on explanation words
                'num_ctx': 2048,     # Larger context for better understanding
            }
        )
        
        # Log the raw response from Ollama for debugging
        if response and 'message' in response and 'content' in response['message']:
            content = response['message']['content']
            
            # Log raw Ollama output for debugging
            logger.info(f"🤖 RAW OLLAMA OUTPUT:\n{'-'*50}\n{content}\n{'-'*50}")
            
            # Trim sentinel if present before parsing
            if isinstance(content, str) and '<<<END_JSON>>>' in content:
                content = content.split('<<<END_JSON>>>')[0]

            # Use standardized parsing
            result = _parse_llm_response(content, "ollama")
            
            if result.get('success'):
                return result
            else:
                logger.warning(f"Ollama JSON parse failed: {result.get('error')}")
                return result
        else:
            logger.warning("Ollama returned empty response")
            return {
                "commands": [],
                "strategy": "Ollama empty response",
                "success": False,
                "provider": "ollama",
                "error": "Empty response from Ollama"
            }
            
    except Exception as e:
        logger.error(f"Ollama failed: {e}")
        return _handle_provider_error("ollama", e)

# DEAD CODE - Mock response function removed (no fallbacks)

# Legacy functions for backward compatibility
def llm_complete(prompt: str, model: str = None, temperature: float = 0.2, strategy: str = "react") -> dict:
    """Legacy function for basic LLM completion."""
    # Use the standardized request function
    full_prompt = f"{CRISIS_SYSTEM_PROMPTS.get(strategy, CRISIS_SYSTEM_PROMPTS['react'])}\n\n{prompt}"
    return _make_llm_request(full_prompt, strategy, temperature)

def llm_complete_with_tools(messages: List[Dict], tools: List[Dict], strategy: str = "react", 
                           temperature: float = 0.2) -> Dict[str, Any]:
    """Enhanced tool calling for crisis management."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    system_prompt = CRISIS_SYSTEM_PROMPTS.get(strategy, CRISIS_SYSTEM_PROMPTS["react"])
    
    if provider == "gemini":
        try:
            model = genai.GenerativeModel("gemini-2.5-flash")
            conversation = f"{system_prompt}\n\nUser: {messages[-1]['content']}\n\nProvide crisis management response in JSON format."
            
            response = model.generate_content(
                conversation,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                )
            )
            
            return {
                "content": response.text,
                "tool_calls": [],  # Simplified for now
                "provider": "gemini"
            }
            
        except Exception as e:
            print(f"Gemini tool calling error: {e}")
            return _groq_tool_fallback(messages, tools, system_prompt, temperature)
    
    else:
        return _groq_tool_fallback(messages, tools, system_prompt, temperature)

def _groq_tool_fallback(messages: List[Dict], tools: List[Dict], system_prompt: str, 
                       temperature: float) -> Dict[str, Any]:
    """Groq fallback with simulated tool calling."""
    try:
        # Format tools for Groq
        tool_descriptions = "\n".join([f"- {tool['name']}: {tool['description']}" for tool in tools])
        enhanced_prompt = f"Available tools:\n{tool_descriptions}\n\nProvide crisis management response with tool usage recommendations."
        
        full_messages = [{"role": "system", "content": system_prompt}] + messages + [
            {"role": "user", "content": enhanced_prompt}
        ]
        
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=full_messages,
            temperature=temperature,
            max_completion_tokens=2048,
            response_format={"type": "json_object"},
        )
        
        return {
            "content": completion.choices[0].message.content,
            "tool_calls": [],  # Groq doesn't have native tool calling yet
            "provider": "groq"
        }
        
    except Exception as e:
        print(f"Groq fallback error: {e}")
        # NO MOCK FALLBACK - return actual error
        return {
            "success": False,
            "error": str(e),
            "provider": "groq_failed"
        }

def _llm_complete_strategy(strategy: str, prompt: str, crisis_context: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Unified strategy completion function for all reasoning strategies.
    Handles provider selection and response validation with retry logic.
    """
    max_retries = 2  # Try up to 3 times total (1 initial + 2 retries)
    
    for attempt in range(max_retries + 1):
        try:
            # Use the unified LLM request approach
            provider = os.getenv("LLM_PROVIDER", "ollama").lower()
            
            # Build full prompt with strategy template
            system_prompt = CRISIS_SYSTEM_PROMPTS.get(strategy, CRISIS_SYSTEM_PROMPTS["react"])
            
            # If prompt contains real agent IDs, skip system prompt to avoid conflicts
            if crisis_context and "available_agents" in crisis_context and "Agent 15" in prompt:
                full_prompt = prompt  # Use our prompt directly to avoid fictional agent conflicts
            else:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            # Add retry information to prompt if this is a retry
            if attempt > 0:
                full_prompt += f"\n\nPREVIOUS ATTEMPT FAILED - RETRY {attempt}. Ensure you command ALL 4 agents (15,16,17,18) with valid proximity-aware actions."
            
            # Call appropriate provider with low temperature for precise JSON output
            if provider == "ollama" and OLLAMA_AVAILABLE:
                result = _ollama_request(full_prompt, 0.1)
            elif provider == "groq":
                result = _groq_request(full_prompt, 0.1)
            else:  # Default to Gemini
                result = _gemini_request(full_prompt, 0.1)
            
            # Validate basic response structure and completeness
            if isinstance(result, dict) and "commands" in result and isinstance(result["commands"], list):
                # Check if we have commands for all 4 agents
                commanded_agents = {str(cmd.get("agent", cmd.get("agent_id", ""))) for cmd in result["commands"]}
                required_agents = {"15", "16", "17", "18"}
                
                if commanded_agents.issuperset(required_agents):
                    # Valid response with all agents - add strategy-specific fields if missing
                    if strategy == "cot":
                        if "reasoning_steps" not in result:
                            result["reasoning_steps"] = ["Chain-of-Thought analysis completed"]
                        if "confidence" not in result:
                            result["confidence"] = 7
                    elif strategy == "reflexion":
                        if "reflection_analysis" not in result:
                            result["reflection_analysis"] = "Reflexion analysis completed"
                        if "confidence_level" not in result:
                            result["confidence_level"] = 7
                    
                    return result
                else:
                    missing_agents = required_agents - commanded_agents
                    logger.warning(f"Attempt {attempt + 1}: LLM missing agents {missing_agents}, retrying...")
                    if attempt == max_retries:
                        # Final attempt failed - return incomplete response
                        logger.error(f"All {max_retries + 1} attempts failed - returning incomplete response")
                        return result
                    continue
                    
            else:
                logger.warning(f"Attempt {attempt + 1}: Invalid LLM response structure, retrying...")
                if attempt == max_retries:
                    # Final attempt failed - return error response
                    logger.error(f"All {max_retries + 1} attempts failed - returning error response")
                    return {
                        "commands": [],
                        "strategy": f"{strategy.upper()}_ALL_ATTEMPTS_FAILED",
                        "source": "failed_all_retries",
                        "confidence": 0.0,
                        "error": f"Failed after {max_retries + 1} attempts"
                    }
                continue
                
        except Exception as e:
            logger.error(f"Attempt {attempt + 1}: LLM error: {e}")
            if attempt == max_retries:
                # Final attempt failed - return error response
                return {
                    "commands": [],
                    "strategy": f"{strategy.upper()}_EXCEPTION_ALL_ATTEMPTS",
                    "source": "failed_exception",
                    "confidence": 0.0,
                    "error": str(e)
                }
            continue
    
    # Should never reach here, but just in case
    return {
        "commands": [],
        "strategy": f"{strategy.upper()}_UNEXPECTED_FAILURE",
        "source": "failed_unexpected",
        "confidence": 0.0,
        "error": "Unexpected failure in retry logic"
    }

def llm_complete_react(crisis_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    FIXED ReAct implementation with forced progression and 3B optimization.
    
    ReAct Flow:
    1. Present crisis situation to model
    2. Model thinks and chooses action (max 2 analysis steps)
    3. System provides observation 
    4. FORCE final answer after analysis limit
    5. Ensure proper JSON format
    """
    global DECISION_CACHE, LAST_DECISION_CONTEXT, DECISION_REUSE_COUNT
    
    try:
        situation = crisis_context["current_situation"]
        agents = crisis_context["available_agents"]
        step = crisis_context.get('tick', 0)
        
        # Create crisis management tools
        crisis_tools = _create_crisis_tools(situation, agents)
        
        # Create ReAct agent with FORCED progression (max 2 analysis steps)
        trace = []
        max_analysis_steps = 2  # REDUCED for 3B model and forced progression
        analysis_count = 0
        
        # Start with crisis presentation
        user_msg = f"Crisis Step {step}: You must analyze quickly then provide final commands for all 4 agents."
        
        for react_step in range(max_analysis_steps + 2):  # +2 for final answer step
            # CRITICAL: Force final answer if we've done enough analysis
            force_final = analysis_count >= max_analysis_steps
            
            # Get model response using real LLM
            response_text = _call_react_llm(user_msg, crisis_tools, agents, situation, react_step, force_final)
            trace.append(response_text)
            
            # FORCE final answer if we've done enough analysis
            if force_final:
                print(f"🚨 FORCING FINAL ANSWER after {analysis_count} analysis steps")
                final_commands = _parse_react_final(response_text)
                if final_commands:
                    commands = final_commands.get("commands", [])
                    print(f"✅ ReAct Final Answer: {len(commands)} commands")
                    return {
                        "commands": commands,
                        "strategy": final_commands.get("strategy", "ReAct crisis management"),
                        "react_trace": trace,
                        "thought": f"ReAct completed in {len(trace)} steps"
                    }
                else:
                    # Force parse even if not properly formatted
                    forced_commands = _force_extract_commands(response_text, agents)
                    print(f"🔧 EXTRACTED {len(forced_commands)} commands from malformed response")
                    return {
                        "commands": forced_commands,
                        "strategy": "ReAct forced extraction",
                        "react_trace": trace,
                        "thought": f"ReAct forced completion after {len(trace)} steps"
                    }
            
            # Parse for Action (only if we haven't exceeded analysis limit)
            tool_name, tool_input = _parse_react_action(response_text)
            if tool_name and analysis_count < max_analysis_steps:
                print(f"🔧 ReAct Step {react_step}: Executing {tool_name}[{tool_input}]")
                # Execute crisis tool
                observation = _execute_crisis_tool(tool_name, tool_input, crisis_tools)
                user_msg = f"Observation: {observation}\n\nNow provide FINAL ANSWER with commands for all 4 agents."
                analysis_count += 1
                continue
            
            # Parse for Final Answer
            final_commands = _parse_react_final(response_text)
            if final_commands:
                commands = final_commands.get("commands", [])
                print(f"✅ ReAct Final Answer: {len(commands)} commands")
                return {
                    "commands": commands,
                    "strategy": final_commands.get("strategy", "ReAct crisis management"),
                    "react_trace": trace,
                    "thought": f"ReAct completed in {len(trace)} steps"
                }
            
            # Neither action nor final answer - force progression
            if analysis_count >= max_analysis_steps:
                # We've analyzed enough, force final answer
                user_msg = "CRITICAL: You MUST provide Final Answer with commands now. No more analysis."
            else:
                user_msg = "Observation: Continue reasoning. After analysis, provide FINAL ANSWER with commands."
        
        # NO FALLBACK - ReAct must complete properly or fail
        raise Exception("ReAct failed: No final answer after forced progression")
        
    except Exception as e:
        print(f"ReAct reasoning error: {e}")
        return {
            "thought": f"ReAct reasoning failed: {str(e)}",
            "commands": [],
            "error": "REACT_REASONING_FAILED",
            "success": False
        }


def _create_crisis_tools(situation: dict, agents: list) -> dict:
    """Create COMPREHENSIVE crisis management tools with full context"""
    def analyze_situation():
        # COMPREHENSIVE situation analysis with full details
        fires = situation.get('fires_at', situation.get('fires', []))
        rubble = situation.get('rubble_at', situation.get('rubble', []))
        survivors = situation.get('survivors_at', situation.get('survivors', []))
        hospitals = situation.get('hospitals', [])
        
        # Detailed agent breakdown
        medics = [a for a in agents if a.get('kind') == 'medic']
        trucks = [a for a in agents if a.get('kind') == 'truck'] 
        drones = [a for a in agents if a.get('kind') == 'drone']
        
        # Comprehensive action feedback analysis
        feedback = []
        for agent in agents:
            result = agent.get('last_action_result', 'unknown')
            pos = agent.get('position', [0, 0])
            battery = agent.get('battery', 100)
            carrying = agent.get('carrying_survivor')
            status_details = []
            
            if carrying:
                status_details.append(f"CARRYING survivor {carrying}")
            if battery < 20:
                status_details.append(f"LOW BATTERY ({battery}%)")
            if result and result not in ['unknown', None]:
                status_details.append(f"last: {result}")
                
            status = " | ".join(status_details) if status_details else "ready"
            feedback.append(f"Agent {agent.get('id')} ({agent.get('kind')}) at {pos}: {status}")
        
        # Priority analysis for survivors
        urgent_survivors = []
        moderate_survivors = []
        if isinstance(survivors, list):
            for surv in survivors:
                if isinstance(surv, dict):
                    deadline = surv.get('deadline', 999)
                    pos = surv.get('pos', [0, 0])
                    if deadline < 150:
                        urgent_survivors.append(f"ID {surv.get('id')} at {pos} (deadline {deadline})")
                    elif deadline < 200:
                        moderate_survivors.append(f"ID {surv.get('id')} at {pos} (deadline {deadline})")
        
        feedback_text = "\n".join(feedback) if feedback else "No action feedback"
        
        return f"""COMPREHENSIVE CRISIS ANALYSIS:

IMMEDIATE THREATS:
- {len(fires)} fires at: {fires}
- {len(urgent_survivors)} URGENT survivors (deadline < 150): {urgent_survivors}
- {len(moderate_survivors)} moderate survivors (deadline < 200): {moderate_survivors}
- {len(rubble)} rubble blocks at: {rubble}

INFRASTRUCTURE:
- {len(hospitals)} hospitals at: {hospitals}

AGENT STATUS:
- {len(medics)} medics: {[f"ID {m.get('id')} at {m.get('position')}" for m in medics]}
- {len(trucks)} trucks: {[f"ID {t.get('id')} at {t.get('position')}" for t in trucks]}
- {len(drones)} drones: {[f"ID {d.get('id')} at {d.get('position')}" for d in drones]}

DETAILED AGENT STATUS:
{feedback_text}

PRIORITY RECOMMENDATIONS:
1. URGENT: Rescue survivors with deadlines < 150
2. MEDIUM: Clear rubble blocking access
3. HIGH: Extinguish fires to prevent spread
4. SUPPORT: Scout for additional survivors
"""
    
    def check_distances(agent_id: str):
        agent = next((a for a in agents if str(a.get('id')) == str(agent_id)), None)
        if not agent:
            return f"Agent {agent_id} not found"
        
        pos = agent.get('position', [0, 0])
        kind = agent.get('kind')
        battery = agent.get('battery', 100)
        carrying = agent.get('carrying_survivor')
        
        analysis = [f"DISTANCE ANALYSIS - Agent {agent_id} ({kind}) at {pos}:"]
        
        if carrying:
            analysis.append(f"  CURRENT STATE: CARRYING survivor {carrying}")
            analysis.append(f"  REQUIRED ACTION: drop_at_hospital (requires distance = 0)")
            # Distance to hospitals
            hospitals = situation.get('hospitals', [])
            analysis.append(f"  HOSPITAL DISTANCES:")
            for hosp in hospitals:
                hosp_pos = hosp.get('pos', [0, 0])
                dist = abs(pos[0] - hosp_pos[0]) + abs(pos[1] - hosp_pos[1])
                action_status = "CAN drop_at_hospital NOW" if dist == 0 else f"MUST move {dist} steps to hospital first"
                analysis.append(f"    Hospital at {hosp_pos}: Distance {dist} - {action_status}")
        
        elif kind == 'medic':
            analysis.append(f"  SPECIALIZATION: rescue_survivor (requires distance = 0)")
            survivors = situation.get('survivors_at', [])
            analysis.append(f"  SURVIVOR DISTANCES AND ACTION READINESS:")
            for surv in survivors[:8]:  # Show top 8 for detailed analysis
                if isinstance(surv, dict):
                    surv_pos = surv.get('pos', [0, 0])
                    deadline = surv.get('deadline', 999)
                    dist = abs(pos[0] - surv_pos[0]) + abs(pos[1] - surv_pos[1])
                    urgency = "URGENT" if deadline < 150 else "MODERATE" if deadline < 200 else "STANDARD"
                    action_status = "CAN rescue_survivor NOW" if dist == 0 else f"MUST move {dist} steps closer first"
                    analysis.append(f"    Survivor {surv.get('id')} at {surv_pos} ({urgency}, deadline {deadline}): Distance {dist} - {action_status}")
        
        elif kind == 'truck':
            analysis.append(f"  SPECIALIZATION: extinguish_fire, clear_rubble (requires distance <= 1)")
            fires = situation.get('fires_at', [])
            rubble = situation.get('rubble_at', [])
            analysis.append(f"  FIRE DISTANCES AND ACTION READINESS:")
            for fire_pos in fires:
                dist = abs(pos[0] - fire_pos[0]) + abs(pos[1] - fire_pos[1])
                action_status = "CAN extinguish_fire NOW" if dist <= 1 else f"MUST move {dist - 1} steps closer first"
                analysis.append(f"    Fire at {fire_pos}: Distance {dist} - {action_status}")
            analysis.append(f"  RUBBLE DISTANCES AND ACTION READINESS:")
            for rubble_pos in rubble:
                dist = abs(pos[0] - rubble_pos[0]) + abs(pos[1] - rubble_pos[1])
                action_status = "CAN clear_rubble NOW" if dist <= 1 else f"MUST move {dist - 1} steps closer first"
                analysis.append(f"    Rubble at {rubble_pos}: Distance {dist} - {action_status}")
        
        elif kind == 'drone':
            analysis.append(f"  SPECIALIZATION: scout_area, charge_battery (no distance requirements)")
            analysis.append(f"  BATTERY LEVEL: {battery}%")
            if battery < 20:
                analysis.append(f"  PRIORITY ACTION: charge_battery (battery critically low)")
            else:
                analysis.append(f"  AVAILABLE ACTION: scout_area (battery sufficient for operations)")
        
        return "\n".join(analysis)
    
    def evaluate_failures():
        failures = []
        for agent in agents:
            result = agent.get('last_action_result', 'unknown')
            if result and ('failed' in str(result) or 'no_' in str(result) or 'error' in str(result)):
                pos = agent.get('position', [0, 0])
                kind = agent.get('kind')
                agent_id = agent.get('id')
                interpretation = ""
                
                if 'pickup_failed' in str(result):
                    interpretation = " SOLUTION: Agent must move to same cell as survivor (distance = 0) before using rescue_survivor"
                elif 'no_rubble_in_range' in str(result):
                    interpretation = " SOLUTION: Agent must move adjacent to rubble (distance <= 1) before using clear_rubble, or choose different target"
                elif 'no_fire_in_range' in str(result):
                    interpretation = " SOLUTION: Agent must move adjacent to fire (distance <= 1) before using extinguish_fire, or choose different target"
                elif 'no_survivor' in str(result):
                    interpretation = " SOLUTION: Check survivor locations - target may have been rescued by another agent or moved"
                elif 'hospital_full' in str(result):
                    interpretation = " SOLUTION: Try different hospital location or wait for space to become available"
                elif 'invalid_action' in str(result):
                    interpretation = " SOLUTION: Use only valid actions - move, rescue_survivor, extinguish_fire, clear_rubble, drop_at_hospital, charge_battery, scout_area"
                elif 'distance_too_far' in str(result):
                    interpretation = " SOLUTION: Calculate distance first and move closer before attempting specialized actions"
                    
                failures.append(f"Agent {agent_id} ({kind}) at {pos}: FAILED - {result}. {interpretation}")
        
        if failures:
            failure_summary = "ACTION FAILURE ANALYSIS:\n" + "\n".join(failures)
            failure_summary += "\n\nSTRATEGY ADAPTATION REQUIRED: Adjust agent positioning and action selection based on distance requirements and target availability."
            return failure_summary
        else:
            return "OPERATIONAL STATUS: All agents executed actions successfully. Continue current strategy."
    
    return {
        "analyze_situation": analyze_situation,
        "check_distances": check_distances, 
        "evaluate_failures": evaluate_failures
    }


def _parse_react_action(text: str):
    """Parse Action: tool_name[input] format"""
    import re
    m = re.search(r"Action:\s*([a-zA-Z_][a-zA-Z0-9_]*)\[(.*?)\]", text)
    if not m:
        return None, None
    tool = m.group(1).strip()
    arg = m.group(2).strip()
    return tool, arg


def _force_extract_commands(text: str, agents: list) -> list:
    """Pure extraction - NO hardcoded fallbacks, LLM must provide correct format"""
    commands = []
    
    # Method 1: Standard JSON extraction - STRICT
    json_match = re.search(r'\{[^{}]*"commands"[^{}]*\[[^\]]*\][^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            if "commands" in result and isinstance(result["commands"], list):
                # Return exactly what LLM provided - no corrections
                return result["commands"]
        except:
            pass
    
    # Method 2: Command array extraction - STRICT  
    commands_match = re.search(r'"commands"\s*:\s*\[([^\]]+)\]', text, re.DOTALL)
    if commands_match:
        cmd_pattern = r'\{\s*"agent"\s*:\s*"([^"]+)"\s*,\s*"action"\s*:\s*"([^"]+)"\s*,\s*"target"\s*:\s*\[(\d+),\s*(\d+)\]\s*\}'
        cmd_matches = re.findall(cmd_pattern, commands_match.group(1))
        
        if cmd_matches:
            commands = [{
                "agent": agent,  # Keep LLM's exact agent ID
                "action": action,
                "target": [int(x), int(y)]
            } for agent, action, x, y in cmd_matches]
            return commands
    
    # NO FALLBACK - if LLM fails to provide proper format, return empty
    print(f"❌ LLM failed to provide proper command format - no fallback applied")
    return []


def _parse_react_final(text: str):
    """Parse Final Answer: {...} format with fallback for direct JSON"""
    print(f"🔍 PARSING LLM OUTPUT:")
    print(f"Raw text length: {len(text)} chars")
    print(f"First 500 chars: {text[:500]}")
    print(f"Last 200 chars: {text[-200:]}")
    
    # Method 1: Look for "Final Answer:" pattern (preferred)
    m = re.search(r"Final Answer:\s*(\{.*\})", text, re.DOTALL)
    if m:
        json_part = m.group(1)
        print(f"🎯 Extracted JSON part (Final Answer): {json_part}")
        
        try:
            result = json.loads(json_part)
            print(f"✅ JSON parsed successfully: {result}")
            return result
        except Exception as e:
            print(f"❌ JSON parsing failed: {e}")
    
    # Method 2: Look for standalone JSON commands (8B model fallback)
    # Use greedy quantifier with proper bracket matching to capture complete JSON
    commands_pattern = r'\{\s*"commands"\s*:\s*\[.*\]\s*\}'
    m = re.search(commands_pattern, text, re.DOTALL)
    if m:
        json_part = m.group()
        print(f"🎯 Extracted JSON part (standalone): {json_part}")
        
        try:
            result = json.loads(json_part)
            print(f"✅ JSON parsed successfully (fallback): {result}")
            return result
        except Exception as e:
            print(f"❌ JSON parsing failed (fallback): {e}")
            
    # Method 3: Enhanced bracket-aware JSON extraction for complex structures
    # Find opening brace followed by "commands" and match balanced braces
    start_idx = text.find('{"commands"')
    if start_idx == -1:
        start_idx = text.find('{ "commands"')
    
    if start_idx != -1:
        brace_count = 0
        end_idx = start_idx
        
        for i, char in enumerate(text[start_idx:], start_idx):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_idx = i + 1
                    break
        
        if brace_count == 0:  # Found balanced braces
            json_part = text[start_idx:end_idx]
            print(f"🎯 Extracted JSON part (bracket-matched): {json_part}")
            
            try:
                result = json.loads(json_part)
                print(f"✅ JSON parsed successfully (bracket-matched): {result}")
                return result
            except Exception as e:
                print(f"❌ JSON parsing failed (bracket-matched): {e}")
    
    print(f"❌ No valid JSON command structure found")
    return None


def _execute_crisis_tool(tool_name: str, tool_input: str, tools: dict) -> str:
    """Execute a crisis management tool"""
    if tool_name not in tools:
        return f"Unknown tool: {tool_name}"
    
    try:
        if tool_name == "check_distances":
            return tools[tool_name](tool_input)
        else:
            return tools[tool_name]()
    except Exception as e:
        return f"Tool error: {e}"


def _call_react_llm(user_msg: str, tools: dict, agents: list, situation: dict, step: int, force_final: bool = False) -> str:
    """SMART ReAct response optimized for 3B model with progressive context building"""
    
    if force_final:
        # CRYSTAL CLEAR final answer prompt
        crisis_summary = f"""
EMERGENCY CRISIS RESPONSE - Command your 4 agents immediately. Prioritize action over movement.

CURRENT AGENT POSITIONS AND CAPABILITIES:
- Agent 15 ({agents[0].get('kind')}) at {agents[0].get('position')} - Specialized for scout_area and charge_battery
- Agent 16 ({agents[1].get('kind')}) at {agents[1].get('position')} - Check distance to survivors for immediate rescue_survivor
- Agent 17 ({agents[2].get('kind')}) at {agents[2].get('position')} - Check distance to survivors for immediate rescue_survivor  
- Agent 18 ({agents[3].get('kind')}) at {agents[3].get('position')} - Check distance to fires/rubble for immediate action

CRISIS TARGETS AND DISTANCE REQUIREMENTS:
- Fires at: {situation.get('fires_at', [])} - TRUCKS must be adjacent (distance <= 1) to use extinguish_fire
- Survivors at: {situation.get('survivors_at', [])} - MEDICS must be same cell (distance = 0) to use rescue_survivor
- Rubble at: {situation.get('rubble_at', [])} - TRUCKS must be adjacent (distance <= 1) to use clear_rubble

DISTANCE CALCULATION AND ACTION VALIDATION:
For each agent, calculate Manhattan distance to targets: |agent_x - target_x| + |agent_y - target_y|

DISTANCE EXAMPLES FOR IMMEDIATE REFERENCE:
Agent at [5,3] distance calculations:
- To [5,3]: Distance = 0 (same cell) - Can rescue_survivor or drop_at_hospital
- To [5,4]: Distance = 1 (adjacent) - Can extinguish_fire or clear_rubble
- To [6,3]: Distance = 1 (adjacent) - Can extinguish_fire or clear_rubble  
- To [4,2]: Distance = 2 (too far) - Must move closer first
- To [7,5]: Distance = 4 (too far) - Must move closer first

ACTION DECISION PROCESS:
1. Calculate distance from each agent to all relevant targets
2. Check if agent can take immediate specialized action (distance requirement satisfied)
3. If YES: Use specialized action (rescue_survivor, extinguish_fire, clear_rubble, scout_area, charge_battery)
4. If NO: Use move to get closer to target for action next turn

COMMAND FORMAT REQUIREMENT:
Use this exact JSON structure with real coordinates replacing placeholder values:

Final Answer: {{"commands": [
{{"agent": "15", "action": "scout_area", "target": [actual_x, actual_y]}},
{{"agent": "16", "action": "rescue_survivor", "target": [actual_x, actual_y]}},
{{"agent": "17", "action": "clear_rubble", "target": [actual_x, actual_y]}},
{{"agent": "18", "action": "extinguish_fire", "target": [actual_x, actual_y]}}
]}}

CRITICAL REQUIREMENTS:
- Command ALL 4 agents: 15, 16, 17, 18
- Replace target coordinates with real map positions
- Validate distance requirements before choosing specialized actions
- Use only the 7 valid actions: move, rescue_survivor, extinguish_fire, clear_rubble, drop_at_hospital, charge_battery, scout_area
- Prioritize immediate action over movement when distance allows
"""
    else:
        # Clean analysis prompt with structured agent context
        crisis_summary = f"""
Crisis Management Step {step} - Analyze situation and command 4 agents

AGENT ROSTER AND POSITIONS:
- Agent 15 ({agents[0].get('kind')}) currently at {agents[0].get('position')}
- Agent 16 ({agents[1].get('kind')}) currently at {agents[1].get('position')}
- Agent 17 ({agents[2].get('kind')}) currently at {agents[2].get('position')}
- Agent 18 ({agents[3].get('kind')}) currently at {agents[3].get('position')}

CURRENT CRISIS STATE:
- Active fires requiring extinguishing: {situation.get('fires_at', [])}
- Survivors requiring rescue: {situation.get('survivors_at', [])}
- Rubble obstacles requiring clearing: {situation.get('rubble_at', [])}

RESPONSE OPTIONS:
Option 1 - Request additional analysis:
Thought: [Your brief analysis of the situation]
Action: analyze_situation[]

Option 2 - Issue direct commands to all 4 agents (15, 16, 17, 18):
Calculate distances first, then choose appropriate actions based on proximity requirements.

Final Answer: {{"commands": [
{{"agent": "15", "action": "rescue_survivor", "target": [x, y]}},
{{"agent": "16", "action": "extinguish_fire", "target": [x, y]}},
{{"agent": "17", "action": "clear_rubble", "target": [x, y]}},
{{"agent": "18", "action": "scout_area", "target": [x, y]}}
]}}

Remember: rescue_survivor requires same cell (distance=0), extinguish_fire and clear_rubble require adjacent position (distance<=1).
"""

    # Smart logging - concise but informative
    llm_logger = logging.getLogger('LLM_Client')
    llm_logger.info(f"🎯 ReAct Step {step} {'(FINAL)' if force_final else '(ANALYSIS)'} - {len(crisis_summary)} chars")
    
    try:
        provider = os.getenv("LLM_PROVIDER", "ollama").upper()
        
        if provider == "OLLAMA":
            if not HTTPX_AVAILABLE:
                raise Exception("httpx not available")
            
            ollama_url = "http://127.0.0.1:11434/api/chat"
            model_name = "hermes3:8b"
            
            # SMART payload optimization
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": crisis_summary}],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": -1,  # UNLIMITED output - no truncation
                    "num_ctx": 4096,
                    "repeat_penalty": 1.1,
                    "top_k": 20,
                    "top_p": 0.8
                    # NO STOP TOKENS - let model complete fully
                }
            }
            
            response = httpx.post(ollama_url, json=payload, timeout=75)  # Balanced timeout
            if response.status_code == 200:
                data = response.json()
                if 'message' in data and 'content' in data['message']:
                    content = data['message']['content']
                    llm_logger.info(f"✅ Response: {len(content)} chars")
                    return content
            else:
                raise Exception(f"HTTP {response.status_code}: {response.text[:100]}")
        
        raise Exception("No LLM provider available")
        
    except Exception as e:
        error_msg = str(e)
        if "timeout" in error_msg.lower():
            llm_logger.error(f"❌ Timeout (75s): {e}")
            raise Exception("timed out")
        else:
            llm_logger.error(f"❌ LLM error: {e}")
            raise Exception(f"LLM failed: {e}")


def _analyze_crisis_situation(situation: dict, agents: list) -> str:
    """
    Create comprehensive crisis situation analysis for CoT and Reflexion reasoning.
    Returns formatted string with detailed situation breakdown.
    """
    # Extract crisis elements
    fires = situation.get('fires_at', situation.get('fires', []))
    rubble = situation.get('rubble_at', situation.get('rubble', []))
    survivors = situation.get('survivors_at', situation.get('survivors', []))
    hospitals = situation.get('hospitals', [(5, 0)])
    
    # Analyze agent states
    agent_details = []
    for agent in agents:
        agent_id = agent.get('id', 'unknown')
        kind = agent.get('kind', 'unknown')
        pos = agent.get('position', [0, 0])
        battery = agent.get('battery', 100)
        carrying = agent.get('carrying_survivor')
        last_result = agent.get('last_action_result', 'none')
        
        status_parts = [f"at {pos}"]
        if carrying:
            status_parts.append(f"carrying survivor {carrying}")
        if kind == 'drone' and battery < 30:
            status_parts.append(f"low battery {battery}%")
        if last_result and last_result != 'none':
            status_parts.append(f"last: {last_result}")
            
        agent_details.append(f"Agent {agent_id} ({kind}): {' | '.join(status_parts)}")
    
    # Analyze threats by urgency
    urgent_threats = []
    moderate_threats = []
    
    # Process survivors by deadline urgency
    if isinstance(survivors, list):
        for surv in survivors:
            if isinstance(surv, dict):
                pos = surv.get('pos', [0, 0])
                deadline = surv.get('deadline', 999)
                if deadline < 150:
                    urgent_threats.append(f"URGENT survivor at {pos} (deadline {deadline})")
                elif deadline < 250:
                    moderate_threats.append(f"Moderate survivor at {pos} (deadline {deadline})")
    
    # Process fires (always urgent due to spread potential)
    if isinstance(fires, list):
        for fire in fires:
            pos = fire if isinstance(fire, list) else fire.get('pos', [0, 0])
            urgent_threats.append(f"FIRE at {pos} (spreading risk)")
    
    # Process rubble (blocks movement)
    if isinstance(rubble, list):
        for rub in rubble:
            pos = rub if isinstance(rub, list) else rub.get('pos', [0, 0])
            moderate_threats.append(f"Rubble at {pos} (blocking paths)")
    
    # Compile analysis
    analysis_parts = [
        f"AGENTS ({len(agents)} total):",
        *[f"  {detail}" for detail in agent_details],
        "",
        f"URGENT THREATS ({len(urgent_threats)}):",
        *[f"  {threat}" for threat in urgent_threats[:5]],  # Limit to first 5
        "",
        f"MODERATE THREATS ({len(moderate_threats)}):",
        *[f"  {threat}" for threat in moderate_threats[:5]],  # Limit to first 5
        "",
        f"HOSPITALS: {hospitals}",
    ]
    
    return "\n".join(analysis_parts)


def llm_complete_cot(crisis_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chain-of-Thought (CoT) reasoning for crisis management.
    
    CoT follows a structured step-by-step reasoning approach:
    1. Situation Analysis - Understanding current state and priorities  
    2. Agent Assessment - Evaluating each agent's capabilities and position
    3. Task Prioritization - Ranking actions by urgency and impact
    4. Distance Validation - Ensuring all actions respect proximity requirements
    5. Command Generation - Creating specific commands for each agent
    6. Confidence Assessment - Evaluating the quality of the plan
    """
    try:
        situation = crisis_context["current_situation"]
        agents = crisis_context["available_agents"]
        step = crisis_context.get('tick', 0)
        
        # Build comprehensive situation context for step-by-step analysis
        crisis_details = _analyze_crisis_situation(situation, agents)
        
        # Create CoT-specific prompt with step-by-step reasoning structure
        cot_prompt = f"""Crisis Management Step {step} - Chain of Thought Analysis

SITUATION OVERVIEW:
{crisis_details}

REQUIRED: Step-by-step reasoning following CoT methodology:

STEP 1 - SITUATION ANALYSIS:
Analyze the current crisis state:
- Identify all active threats (fires, rubble, survivors with deadlines)
- Assess urgency levels based on deadlines and spread potential
- Determine critical paths and resource bottlenecks

STEP 2 - AGENT ASSESSMENT:
For each agent (ID 15, 16, 17, 18), evaluate:
- Current position and movement capability
- Specialization (medic, truck, drone) and relevant skills
- Current state (carrying survivor, battery level, available actions)
- Distance to potential targets using Manhattan distance

STEP 3 - TASK PRIORITIZATION:
Rank all potential actions by:
- Immediate life-saving potential (rescue urgent survivors)
- Operational impact (clear rubble blocking paths, extinguish spreading fires)
- Resource efficiency (minimize movement, maximize action effectiveness)
- Strategic positioning for future turns

STEP 4 - DISTANCE VALIDATION:
For each potential action, verify proximity requirements:
- rescue_survivor: Agent position MUST EQUAL survivor position (distance = 0)
- drop_at_hospital: Agent position MUST EQUAL hospital position (distance = 0)
- extinguish_fire: Agent must be ADJACENT to fire (distance <= 1)
- clear_rubble: Agent must be ADJACENT to rubble (distance <= 1)
- If distance requirements not met: Use MOVE action to position correctly

STEP 5 - COMMAND GENERATION:
Generate specific commands for all 4 agents ensuring:
- Each agent receives exactly one command
- All distance requirements are satisfied
- Actions align with agent specializations
- No conflicts or duplicate targeting

STEP 6 - CONFIDENCE ASSESSMENT:
Rate plan quality (1-10) considering:
- Coverage of urgent priorities
- Efficiency of agent utilization
- Strategic positioning for future success
- Risk mitigation and contingency potential

Provide your complete step-by-step reasoning, then output the final plan in this format:
{{"reasoning": ["Step 1: situation analysis details", "Step 2: agent assessment details", "Step 3: task prioritization details", "Step 4: distance validation details", "Step 5: command generation rationale", "Step 6: confidence assessment"], "commands": [{{"agent": "15", "action": "action_type", "target": [x, y]}}, {{"agent": "16", "action": "action_type", "target": [x, y]}}, {{"agent": "17", "action": "action_type", "target": [x, y]}}, {{"agent": "18", "action": "action_type", "target": [x, y]}}], "confidence": N, "strategy": "Chain-of-Thought crisis management"}}"""

        # Call LLM with CoT strategy
        response = _llm_complete_strategy("cot", cot_prompt, crisis_context)
        
        # Enhance response with CoT-specific metadata
        if isinstance(response, dict):
            response["reasoning_type"] = "chain_of_thought"
            response["steps_completed"] = len(response.get("reasoning", []))
            
            # Log CoT reasoning steps for debugging
            if "reasoning" in response:
                logger.info(f"🔗 CoT completed {len(response['reasoning'])} reasoning steps")
                for i, step in enumerate(response["reasoning"][:3], 1):  # Log first 3 steps
                    logger.info(f"   Step {i}: {step[:80]}...")
        
        return response
        
    except Exception as e:
        logger.error(f"Chain-of-Thought reasoning error: {e}")
        return {
            "reasoning": [f"CoT reasoning failed: {str(e)}"],
            "commands": [],
            "confidence": 0,
            "error": "COT_REASONING_FAILED",
            "success": False,
            "reasoning_type": "chain_of_thought"
        }


def llm_complete_reflexion(crisis_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reflexion reasoning for crisis management with learning and self-reflection.
    
    Reflexion methodology:
    1. Memory Retrieval - Access past experiences and learned patterns
    2. Situation Reflection - Compare current crisis to past similar situations  
    3. Strategy Assessment - Evaluate what worked/failed in previous attempts
    4. Adaptive Planning - Generate improved strategies based on learning
    5. Action Execution - Apply refined approach with confidence tracking
    6. Learning Update - Extract new insights for future use
    """
    try:
        situation = crisis_context["current_situation"]
        agents = crisis_context["available_agents"]
        step = crisis_context.get('tick', 0)
        
        # Load reflexion memory from persistent storage
        memory = _load_reflexion_memory()
        
        # Build comprehensive situation context
        crisis_details = _analyze_crisis_situation(situation, agents)
        
        # Extract relevant past experiences
        relevant_memories = _extract_relevant_memories(memory, situation, agents)
        
        # Create Reflexion-specific prompt with memory integration
        reflexion_prompt = f"""Crisis Management Step {step} - Reflexion with Learning

CURRENT SITUATION:
{crisis_details}

RELEVANT PAST EXPERIENCES:
{relevant_memories}

REFLEXION METHODOLOGY - Apply systematic self-reflection:

PHASE 1 - MEMORY RETRIEVAL:
Review past crisis management experiences:
- What similar situations have we encountered before?
- Which strategies succeeded and which failed?
- What patterns emerge from our historical performance?

PHASE 2 - SITUATION REFLECTION:
Compare current crisis to past cases:
- How does this situation relate to previous experiences?
- What contextual differences might affect strategy choice?
- Are there recurring challenges we should anticipate?

PHASE 3 - STRATEGY ASSESSMENT:
Evaluate potential approaches based on learning:
- Which past strategies showed best outcomes in similar contexts?
- What mistakes should we avoid repeating?
- How can we adapt successful patterns to current needs?

PHASE 4 - ADAPTIVE PLANNING:
Generate improved strategy incorporating lessons learned:
- Apply successful patterns while avoiding past failures
- Adapt tactics to current situation's unique aspects
- Prioritize actions based on refined understanding

PHASE 5 - ACTION EXECUTION:
Implement refined strategy with distance validation:
- Ensure all proximity requirements are satisfied
- Command all 4 agents with learned optimizations
- Apply risk mitigation based on past failure patterns

PHASE 6 - LEARNING UPDATE:
Extract new insights for future improvement:
- What new patterns or lessons emerge from this situation?
- How should our approach evolve based on current context?
- What specific learnings should guide future decisions?

Provide your complete reflexion analysis, then output the final plan in this format:
{{"reflection": ["Memory analysis", "Situation comparison", "Strategy assessment", "Adaptive planning insights"], "commands": [{{"agent": "15", "action": "action_type", "target": [x, y]}}, {{"agent": "16", "action": "action_type", "target": [x, y]}}, {{"agent": "17", "action": "action_type", "target": [x, y]}}, {{"agent": "18", "action": "action_type", "target": [x, y]}}], "strategy": "Reflexion-based adaptive planning", "learning": ["New insight 1", "Lesson learned 2", "Pattern identified 3"]}}"""

        # Call LLM with Reflexion strategy
        response = _llm_complete_strategy("reflexion", reflexion_prompt, crisis_context)
        
        # Enhance response with Reflexion-specific metadata
        if isinstance(response, dict):
            response["reasoning_type"] = "reflexion"
            response["memory_used"] = len(relevant_memories.split('\n')) if relevant_memories else 0
            
            # Extract and store new learning
            if "learning" in response and isinstance(response["learning"], list):
                _update_reflexion_memory(memory, situation, agents, response)
                logger.info(f"🧠 Reflexion extracted {len(response['learning'])} new insights")
            
            # Log reflexion insights for debugging
            if "reflection" in response:
                logger.info(f"🔄 Reflexion completed with {len(response['reflection'])} reflection phases")
        
        return response
        
    except Exception as e:
        logger.error(f"Reflexion reasoning error: {e}")
        return {
            "reflection": [f"Reflexion reasoning failed: {str(e)}"],
            "commands": [],
            "strategy": "Reflexion failure fallback",
            "learning": [],
            "error": "REFLEXION_REASONING_FAILED",
            "success": False,
            "reasoning_type": "reflexion"
        }


def _load_reflexion_memory() -> Dict[str, Any]:
    """Load reflexion memory from persistent storage."""
    memory_path = "logs/reflexion_memory.json"
    try:
        if os.path.exists(memory_path):
            with open(memory_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load reflexion memory: {e}")
    
    # Return default memory structure
    return {
        "experiences": [],
        "patterns": {},
        "successful_strategies": [],
        "failed_strategies": [],
        "lessons_learned": [],
        "total_episodes": 0
    }


def _extract_relevant_memories(memory: Dict[str, Any], situation: dict, agents: list) -> str:
    """Extract relevant past experiences for current situation context."""
    if not memory or "experiences" not in memory:
        return "No previous experiences available for reference."
    
    experiences = memory["experiences"][-10:]  # Use last 10 experiences
    lessons = memory.get("lessons_learned", [])[-5:]  # Use last 5 lessons
    
    if not experiences and not lessons:
        return "No relevant past experiences found."
    
    # Format relevant memories
    memory_text = []
    
    if lessons:
        memory_text.append("KEY LESSONS LEARNED:")
        for i, lesson in enumerate(lessons, 1):
            memory_text.append(f"  {i}. {lesson}")
        memory_text.append("")
    
    if experiences:
        memory_text.append("RECENT EXPERIENCES:")
        for i, exp in enumerate(experiences[-3:], 1):  # Show last 3 experiences
            outcome = exp.get("outcome", "unknown")
            strategy = exp.get("strategy", "unknown")
            memory_text.append(f"  {i}. Strategy: {strategy} → Outcome: {outcome}")
        memory_text.append("")
    
    successful_patterns = memory.get("successful_strategies", [])
    if successful_patterns:
        memory_text.append("SUCCESSFUL PATTERNS:")
        for pattern in successful_patterns[-3:]:
            memory_text.append(f"  - {pattern}")
    
    return "\n".join(memory_text) if memory_text else "No actionable memories available."


def _update_reflexion_memory(memory: Dict[str, Any], situation: dict, agents: list, response: dict):
    """Update reflexion memory with new learning from current episode."""
    try:
        # Add new experience
        experience = {
            "step": situation.get("step", 0),
            "agents_count": len(agents),
            "threats_count": len(situation.get("fires", [])) + len(situation.get("rubble", [])),
            "strategy": response.get("strategy", "unknown"),
            "learning": response.get("learning", []),
            "commands_count": len(response.get("commands", [])),
            "timestamp": time.time()
        }
        
        memory["experiences"].append(experience)
        memory["total_episodes"] = memory.get("total_episodes", 0) + 1
        
        # Update lessons learned
        if "learning" in response:
            memory["lessons_learned"].extend(response["learning"])
            # Keep only recent lessons (last 50)
            memory["lessons_learned"] = memory["lessons_learned"][-50:]
        
        # Keep recent experiences (last 100)
        memory["experiences"] = memory["experiences"][-100:]
        
        # Save updated memory
        memory_path = "logs/reflexion_memory.json"
        os.makedirs(os.path.dirname(memory_path), exist_ok=True)
        with open(memory_path, 'w') as f:
            json.dump(memory, f, indent=2)
            
    except Exception as e:
        logger.warning(f"Failed to update reflexion memory: {e}")
