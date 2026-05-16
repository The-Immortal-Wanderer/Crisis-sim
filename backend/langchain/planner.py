import os

os.environ["LANGCHAIN_VERBOSE"] = "false"

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from typing import Dict, Any
import json


def create_llm():
    return ChatOpenAI(
        base_url="http://localhost:1234/v1",
        model="liquid/lfm2.5-1.2b",
        temperature=0.1,
        max_tokens=512,
        api_key="not-needed",
    )


LLM_SYSTEM_PROMPT = """You are a Crisis Response Supervisor for a multi-agent emergency response simulation.

Your job is to analyze the current situation and generate a plan for agent actions.

Current Situation:
- Tick: {tick}
- Available Agents: {agent_count}
  {agent_details}
- Survivors in danger: {survivor_count}
  {survivor_details}
- Active fires: {fire_count}
  {fire_details}
- Rubble blocking paths: {rubble_count}
- Hospitals: {hospital_count}
- Depots (charging): {depot_count}

Agent capabilities:
- drone: Fast movement (2 cells/tick), can move to any position
- medic: Can rescue survivors when at their position
- truck: Can clear rubble when at its position

Generate a JSON plan with commands for agents to execute. Each command should be:
{{
    "agent_id": "drone_0",
    "action": "move_to | rescue | extinguish | clear",
    "target": [x, y],
    "reason": "brief explanation"
}}

Rules:
1. Prioritize rescuing survivors (they die if not rescued)
2. Send agents toward survivor positions to rescue them
3. Use drones for quick response, medics for rescue, trucks for clearing
4. Don't assign multiple agents to the same survivor
5. Generate 1-3 commands maximum per tick
6. Return valid JSON only

Example plan:
{{
    "commands": [
        {{"agent_id": "drone_0", "action": "move_to", "target": [6, 6], "reason": "Rescue survivor_0 at [6,6]"}},
        {{"agent_id": "medic_0", "action": "move_to", "target": [13, 9], "reason": "Rescue survivor_1 at [13,9]"}}
    ]
}}
"""


async def run_llm_step(state: Dict[str, Any], tick: int) -> Dict[str, Any]:
    """Main entry point for LLM-based planning. STRICT MODE: LLM only, no fallbacks."""

    agents = state.get("agents", [])
    survivors = [
        s for s in state.get("survivors", []) if not s["rescued"] and not s["dead"]
    ]
    fires = [f for f in state.get("fires", []) if not f["extinguished"]]
    rubble = [r for r in state.get("rubble", []) if not r["cleared"]]
    hospitals = state.get("hospitals", [])
    depots = state.get("depots", [])

    agent_details = "\n  ".join(
        [
            f"- {a['id']}: {a['type']} at {a['position']}, battery={a['battery']:.0f}%, status={a['status']}"
            for a in agents
        ]
    )

    survivor_details = "\n  ".join(
        [
            f"- {s['id']}: at {s['position']}, health={s['health']:.0f}%"
            for s in survivors[:5]
        ]
    )

    fire_details = "\n  ".join([f"- {f['id']}: at {f['position']}" for f in fires[:3]])

    context = {
        "tick": tick,
        "agent_count": len(agents),
        "agent_details": agent_details or "None",
        "survivor_count": len(survivors),
        "survivor_details": survivor_details or "None",
        "fire_count": len(fires),
        "fire_details": fire_details or "None",
        "rubble_count": len(rubble),
        "hospital_count": len(hospitals),
        "depot_count": len(depots),
    }

    prompt = LLM_SYSTEM_PROMPT.format(**context)

    print("\n" + "=" * 60)
    print(f"🤖 LLM INPUT (Tick {tick})")
    print("=" * 60)
    print(prompt)
    print("=" * 60)

    llm = create_llm()
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="Generate a plan for this tick. Return ONLY valid JSON."),
    ]

    response = llm.invoke(messages)
    raw_response = response.content

    print("\n" + "=" * 60)
    print("📤 LLM OUTPUT")
    print("=" * 60)
    print(raw_response)
    print("=" * 60)

    content = raw_response

    if "```json" in content:
        content = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        content = content.split("```")[1].split("```")[0]

    content = content.strip()
    plan = json.loads(content)

    print("\n" + "=" * 60)
    print("✅ PARSED PLAN")
    print("=" * 60)
    print(json.dumps(plan, indent=2))
    print("=" * 60 + "\n")

    from langchain.tracing import log_llm_interaction

    log_llm_interaction(prompt, raw_response, plan)

    return plan
