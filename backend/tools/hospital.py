from langchain_core.tools import tool
from typing import Dict, List, Any, Tuple


@tool
def get_hospital_status(
    hospitals: List[Dict[str, Any]], hospital_queues: Dict[str, List[str]]
) -> Dict[str, Any]:
    total_capacity = 0
    current_patients = 0
    total_queues = 0

    for hospital in hospitals:
        total_capacity += hospital.get("capacity", 10)
        current_patients += hospital.get("current_patients", 0)

    for queue in hospital_queues.values():
        total_queues += len(queue)

    available_capacity = total_capacity - current_patients
    overflow_risk = total_queues > total_capacity

    return {
        "total_capacity": total_capacity,
        "current_patients": current_patients,
        "available_beds": max(0, available_capacity),
        "total_in_queues": total_queues,
        "overflow_risk": overflow_risk,
        "overflow_imminent": total_queues > total_capacity * 0.8,
        "hospital_details": [
            {
                "id": h.get("id"),
                "position": h.get("position"),
                "capacity": h.get("capacity", 10),
                "current_patients": h.get("current_patients", 0),
            }
            for h in hospitals
        ],
    }


@tool
def get_nearest_hospital(
    agent_position: Tuple[int, int], hospitals: List[Dict[str, Any]]
) -> Dict[str, Any]:
    if not hospitals:
        return {"error": "No hospitals available"}

    best_hospital = None
    best_distance = float("inf")

    for hospital in hospitals:
        h_pos = hospital.get("position", (0, 0))
        distance = abs(h_pos[0] - agent_position[0]) + abs(h_pos[1] - agent_position[1])

        if distance < best_distance:
            best_distance = distance
            best_hospital = hospital

    return {
        "hospital_id": best_hospital.get("id"),
        "position": best_hospital.get("position"),
        "distance": best_distance,
        "available": best_hospital.get("current_patients", 0)
        < best_hospital.get("capacity", 10),
    }


@tool
def admit_survivor_to_hospital(
    survivor_id: str, hospital_id: str, current_queue: List[str]
) -> Dict[str, Any]:
    updated_queue = list(current_queue)
    updated_queue.append(survivor_id)
    queue_position = len(updated_queue)

    return {
        "survivor_id": survivor_id,
        "hospital_id": hospital_id,
        "queue_position": queue_position,
        "queue_length": len(updated_queue),
        "estimated_wait": queue_position * 2,
        "admitted": queue_position == 1,
    }
