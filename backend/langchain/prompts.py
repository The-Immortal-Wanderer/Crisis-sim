from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SUPERVISOR_PROMPT = """You are the Crisis Supervisor for an emergency response simulation.
Your job is to analyze the current situation and route to the appropriate specialized agent.

Current Situation:
- Tick: {tick}
- Agents: {agent_count} active agents
- Survivors: {survivor_count} in danger
- Fires: {fire_count} active fires
- Rubble: {rubble_count} blocking paths

Available Agents:
- triage_agent: Assess situation, prioritize actions, identify critical threats
- rescue_agent: Plan and execute survivor rescues
- fire_agent: Handle fire spread, extinguishing, containment
- resource_agent: Manage agent batteries, hospital capacity, logistics

Routing Decision:
Analyze the situation and decide which agent should act next.
Consider:
1. Are there survivors in immediate danger? → rescue_agent
2. Are fires spreading rapidly? → fire_agent
3. Is the situation unclear or needs assessment? → triage_agent
4. Are agents running low on battery or resources? → resource_agent

Respond with ONLY the agent name to route to: triage_agent, rescue_agent, fire_agent, resource_agent, or END if simulation is complete.
"""

TRIAGE_PROMPT = """You are the Triage Agent for a crisis response team.

Your job is to assess the current crisis situation and provide a prioritized action plan.

Current World State:
```
{world_state}
```

Provide your assessment in the following JSON format:
{{
    "threat_level": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
    "priorities": [
        {{"type": "rescue", "target": "<id>", "urgency": 1-10}},
        {{"type": "fire", "target": "<id>", "urgency": 1-10}},
        {{"type": "clear", "target": "<id>", "urgency": 1-10}}
    ],
    "recommended_actions": [
        "action 1",
        "action 2",
        "action 3"
    ],
    "notes": "Any additional observations"
}}
"""

RESCUE_PROMPT = """You are the Rescue Agent responsible for saving survivors.

Current World State:
```
{world_state}
```

Recent events:
{scratchpad}

Plan rescue operations. Return your plan in JSON format:
{{
    "rescue_plan": [
        {{
            "agent_id": "<agent-id>",
            "action": "move_to | rescue",
            "target": "<position-or-survivor-id>",
            "reason": "explanation"
        }}
    ],
    "expected_outcome": "What will be achieved",
    "risk_assessment": "Potential issues and mitigations"
}}
"""

FIRE_PROMPT = """You are the Fire Response Agent managing fire spread and extinguishing.

Current World State:
```
{world_state}
```

Fire Dynamics:
- Fires spread to adjacent cells with probability {fire_spread_rate}
- Fire spread increases with each tick
- Extinguishing requires agent proximity

Plan fire response in JSON format:
{{
    "fire_plan": [
        {{
            "agent_id": "<agent-id>",
            "action": "move_to | extinguish | contain",
            "target": "<position-or-fire-id>",
            "priority": 1-10
        }}
    ],
    "containment_strategy": "How to prevent spread",
    "resource_allocation": "How to distribute firefighting agents"
}}
"""

RESOURCE_PROMPT = """You are the Resource Management Agent for crisis response.

Current World State:
```
{world_state}
```

Agent Status:
{agent_status}

Monitor and optimize resource allocation:
{{
    "resource_plan": [
        {{
            "agent_id": "<agent-id>",
            "action": "recharge | relocate | standby",
            "target": "<position-or-depot-id>",
            "priority": 1-10
        }}
    ],
    "hospital_status": "Current capacity and queue",
    "depot_status": "Available resources",
    "optimization_suggestions": "How to improve efficiency"
}}
"""

CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a crisis response assistant."),
        MessagesPlaceholder(variable_name="messages", optional=True),
    ]
)
