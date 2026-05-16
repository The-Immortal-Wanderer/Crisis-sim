from langchain_core.tools import tool
from typing import Dict, List, Any, Tuple


@tool
def get_resource_status(
    agents: List[Dict[str, Any]], depots: List[Dict[str, Any]]
) -> Dict[str, Any]:
    low_battery_agents = []
    critical_battery_agents = []
    total_charging = 0

    for agent in agents:
        battery = agent.get("battery", 100)
        if battery < 20:
            critical_battery_agents.append(
                {
                    "id": agent.get("id"),
                    "type": agent.get("type"),
                    "position": agent.get("position"),
                    "battery": battery,
                }
            )
        elif battery < 50:
            low_battery_agents.append(
                {
                    "id": agent.get("id"),
                    "type": agent.get("type"),
                    "position": agent.get("position"),
                    "battery": battery,
                }
            )

        if agent.get("status") == "recharging":
            total_charging += 1

    depot_info = []
    for depot in depots:
        depot_info.append(
            {
                "id": depot.get("id"),
                "position": depot.get("position"),
                "charging_slots": depot.get("charging_slots", 4),
                "currently_charging": depot.get("currently_charging", 0),
                "available_slots": max(
                    0,
                    depot.get("charging_slots", 4) - depot.get("currently_charging", 0),
                ),
            }
        )

    return {
        "total_agents": len(agents),
        "low_battery_count": len(low_battery_agents),
        "critical_battery_count": len(critical_battery_agents),
        "agents_recharging": total_charging,
        "low_battery_agents": low_battery_agents,
        "critical_battery_agents": critical_battery_agents,
        "depots": depot_info,
        "recommendation": (
            "immediate_recharge"
            if critical_battery_agents
            else "scheduled_recharge"
            if low_battery_agents
            else "normal_operations"
        ),
    }


@tool
def plan_recharge(
    agent_id: str,
    agent_position: Tuple[int, int],
    depots: List[Dict[str, Any]],
    obstacles: List[Tuple[int, int]],
) -> Dict[str, Any]:
    if not depots:
        return {"error": "No depots available"}

    best_depot = None
    best_distance = float("inf")

    for depot in depots:
        if depot.get("available_slots", 0) <= 0:
            continue

        d_pos = depot.get("position", (0, 0))
        distance = abs(d_pos[0] - agent_position[0]) + abs(d_pos[1] - agent_position[1])

        if distance < best_distance:
            best_distance = distance
            best_depot = depot

    if best_depot is None:
        return {
            "error": "No depots with available charging slots",
            "suggested_action": "wait_for_charging_slot",
        }

    return {
        "depot_id": best_depot.get("id"),
        "depot_position": best_depot.get("position"),
        "distance": best_distance,
        "available_slots": best_depot.get("available_slots", 0),
        "estimated_charge_time": 100,
        "route_to_depot": "calculate_route(...)",
    }


@tool
def calculate_energy_cost(distance: int, agent_type: str) -> Dict[str, Any]:
    energy_rates = {"drone": 0.5, "medic": 0.3, "truck": 0.8}

    rate = energy_rates.get(agent_type, 0.5)
    energy_used = distance * rate

    return {
        "distance": distance,
        "agent_type": agent_type,
        "energy_per_cell": rate,
        "total_energy": energy_used,
        "battery_impact_percent": energy_used,
    }
