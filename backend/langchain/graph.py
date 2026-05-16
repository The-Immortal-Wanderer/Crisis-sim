from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END, Command
from langgraph.prebuilt import create_react_agent
from langchain.llm import get_supervisor_llm, get_tool_llm
from langchain.prompts import (
    SUPERVISOR_PROMPT,
    TRIAGE_PROMPT,
    RESCUE_PROMPT,
    FIRE_PROMPT,
    RESOURCE_PROMPT,
)
from tools import (
    calculate_route,
    assess_crisis_situation,
    prioritize_survivors,
    get_hospital_status,
    get_nearest_hospital,
    get_resource_status,
    plan_recharge,
)
import json


class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], lambda x, y: x + y]
    tick: int
    world_state: Dict[str, Any]
    current_agent: str
    scratchpad: str
    plan: Dict[str, Any]
    metrics: Dict[str, int]
    last_action: Dict[str, Any]


TOOLS = [
    calculate_route,
    assess_crisis_situation,
    prioritize_survivors,
    get_hospital_status,
    get_nearest_hospital,
    get_resource_status,
    plan_recharge,
]


def create_specialized_agent(name: str, system_prompt: str):
    llm = get_tool_llm()
    return create_react_agent(llm, TOOLS, prompt=system_prompt)


def supervisor_node(state: AgentState) -> Command:
    llm = get_supervisor_llm()

    ws = state["world_state"]
    context = {
        "tick": state["tick"],
        "agent_count": len(ws.get("agents", [])),
        "survivor_count": len(ws.get("survivors", [])),
        "fire_count": len(ws.get("fires", [])),
        "rubble_count": len(ws.get("rubble", [])),
    }

    response = llm.invoke(
        [
            SystemMessage(content=SUPERVISOR_PROMPT.format(**context)),
            HumanMessage(content=f"What should be done next? Tick: {state['tick']}"),
        ]
    )

    content = response.content.lower()

    if "triage" in content:
        goto = "triage_agent"
    elif "rescue" in content:
        goto = "rescue_agent"
    elif "fire" in content:
        goto = "fire_agent"
    elif "resource" in content:
        goto = "resource_agent"
    elif "end" in content or "complete" in content:
        goto = END
    else:
        goto = "triage_agent"

    return Command(goto=goto, update={"messages": [response], "current_agent": goto})


def extract_plan_from_result(result: Dict[str, Any]) -> Dict[str, Any]:
    messages = result.get("messages", [])

    for msg in reversed(messages):
        if hasattr(msg, "content"):
            content = msg.content
            if isinstance(content, str):
                try:
                    return json.loads(content)
                except:
                    pass
            elif isinstance(content, dict):
                return content

    return {}


def create_agent_node(agent_name: str, prompt_template: str):
    agent = create_specialized_agent(agent_name, prompt_template)

    def node(state: AgentState):
        messages = state.get("messages", [])

        context = {
            "world_state": json.dumps(state["world_state"], indent=2),
            "scratchpad": state.get("scratchpad", ""),
            "tick": state["tick"],
        }

        result = agent.invoke({"messages": messages, **context})

        plan = extract_plan_from_result(result)

        return {
            "messages": result.get("messages", []),
            "plan": plan,
            "current_agent": agent_name,
        }

    return node


triage_node = create_agent_node("triage_agent", TRIAGE_PROMPT)
rescue_node = create_agent_node("rescue_agent", RESCUE_PROMPT)
fire_node = create_agent_node("fire_agent", FIRE_PROMPT)
resource_node = create_agent_node("resource_agent", RESOURCE_PROMPT)


def build_workflow() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("triage_agent", triage_node)
    workflow.add_node("rescue_agent", rescue_node)
    workflow.add_node("fire_agent", fire_node)
    workflow.add_node("resource_agent", resource_node)

    workflow.add_edge("supervisor", "triage_agent")
    workflow.add_edge("supervisor", "rescue_agent")
    workflow.add_edge("supervisor", "fire_agent")
    workflow.add_edge("supervisor", "resource_agent")

    workflow.add_edge("triage_agent", "supervisor")
    workflow.add_edge("rescue_agent", "supervisor")
    workflow.add_edge("fire_agent", "supervisor")
    workflow.add_edge("resource_agent", "supervisor")

    workflow.set_entry_point("supervisor")

    return workflow


_workflow: Optional[StateGraph] = None


def get_workflow() -> StateGraph:
    global _workflow
    if _workflow is None:
        _workflow = build_workflow()
    return _workflow


async def run_workflow(
    tick: int, world_state: Dict[str, Any], max_steps: int = 50
) -> Dict[str, Any]:
    workflow = get_workflow()
    compiled = workflow.compile()

    initial_state = {
        "messages": [],
        "tick": tick,
        "world_state": world_state,
        "current_agent": "supervisor",
        "scratchpad": "",
        "plan": {},
        "metrics": {"tool_calls": 0, "replans": 0},
        "last_action": None,
    }

    result = await compiled.ainvoke(initial_state, {"recursion_limit": max_steps})

    return {
        "plan": result.get("plan", {}),
        "final_agent": result.get("current_agent"),
        "metrics": result.get("metrics", {}),
    }
