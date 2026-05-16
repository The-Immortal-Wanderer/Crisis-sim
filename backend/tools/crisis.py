from langchain_core.tools import tool
from typing import Dict, List, Any


@tool
def assess_crisis_situation(
    tick: int,
    agent_count: int,
    survivor_count: int,
    fire_count: int,
    rubble_count: int,
    agents: List[Dict[str, Any]],
) -> Dict[str, Any]:
    fire_threat = fire_count * 2
    survivor_threat = survivor_count * 3
    rubble_threat = rubble_count * 1.5

    total_threat = fire_threat + survivor_threat + rubble_threat

    available_agents = len(
        [
            a
            for a in agents
            if a.get("battery", 100) > 20 and a.get("status") != "recharging"
        ]
    )
    capacity_ratio = available_agents / max(1, agent_count)

    if total_threat >= 15:
        threat_level = "CRITICAL"
    elif total_threat >= 10:
        threat_level = "HIGH"
    elif total_threat >= 5:
        threat_level = "MEDIUM"
    else:
        threat_level = "LOW"

    priorities = []
    if survivor_count > 0:
        priorities.append(
            {
                "type": "rescue",
                "count": survivor_count,
                "urgency": min(10, 5 + survivor_count),
                "message": f"{survivor_count} survivors need immediate rescue",
            }
        )
    if fire_count > 0:
        priorities.append(
            {
                "type": "fire",
                "count": fire_count,
                "urgency": min(10, 3 + fire_count),
                "message": f"{fire_count} fires spreading",
            }
        )
    if rubble_count > 0:
        priorities.append(
            {
                "type": "clear",
                "count": rubble_count,
                "urgency": 5,
                "message": f"{rubble_count} rubble blocking access",
            }
        )

    priorities.sort(key=lambda x: x["urgency"], reverse=True)

    return {
        "threat_level": threat_level,
        "total_threat_score": total_threat,
        "priorities": priorities,
        "available_agents": available_agents,
        "agent_capacity": capacity_ratio,
        "recommended_strategy": (
            "rescue_first"
            if survivor_count > 0
            else "fire_first"
            if fire_count > rubble_count
            else "clear_first"
        ),
        "estimated_response_time": (
            survivor_count * 2 + fire_count * 1.5 + rubble_count
        ),
    }


@tool
def prioritize_survivors(survivors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    prioritized = []

    for survivor in survivors:
        if survivor.get("rescued") or survivor.get("dead"):
            continue

        health = survivor.get("health", 100)
        priority_score = (100 - health) * 2
        priority_score += survivor.get("nearby_fires", 0) * 5

        prioritized.append(
            {**survivor, "priority_score": priority_score, "priority_rank": 0}
        )

    prioritized.sort(key=lambda x: x["priority_score"], reverse=True)

    for i, s in enumerate(prioritized):
        s["priority_rank"] = i + 1

    return prioritized
