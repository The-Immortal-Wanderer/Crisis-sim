from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
import asyncio
import json
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("CrisisSim")

app = FastAPI(title="CrisisSim API", version="0.1.0")

_simulation = None
_websocket_connections: List[WebSocket] = []


class StartRequest(BaseModel):
    map_name: str = "small"
    seed: int = 42
    max_ticks: int = 200
    provider: str = "lm_studio"
    strategy: str = "supervisor"


@app.on_event("startup")
async def startup():
    logger.info("CrisisSim Backend starting...")
    logger.info("Make sure LM Studio is running at http://localhost:1234/v1")


@app.on_event("shutdown")
async def shutdown():
    for ws in _websocket_connections:
        await ws.close()


@app.post("/api/sim/start")
async def start_simulation(request: StartRequest) -> Dict[str, Any]:
    global _simulation

    from simulation.model import CrisisModel

    config = _load_map_config(request.map_name)
    config["seed"] = request.seed

    logger.info(f"Starting simulation with map={request.map_name}, seed={request.seed}")

    _simulation = CrisisModel(
        width=config.get("width", 20),
        height=config.get("height", 20),
        rng_seed=request.seed,
        map_config=config,
    )

    state = _simulation.get_state()
    logger.info(
        f"Simulation started with {len(state['agents'])} agents, {len(state['survivors'])} survivors, {len(state['fires'])} fires"
    )

    return {
        "status": "started",
        "config": {
            "map": request.map_name,
            "seed": request.seed,
            "max_ticks": request.max_ticks,
        },
        "state": state,
    }


@app.get("/api/sim/state")
async def get_state() -> Dict[str, Any]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    return _simulation.get_state()


@app.post("/api/sim/step")
async def step_simulation(execute_plan: bool = True) -> Dict[str, Any]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    if not _simulation.running:
        return {
            "status": "completed",
            "tick": _simulation.tick,
            "message": "Simulation has ended",
        }

    plan = {}
    execution_result = {"executed": 0, "results": []}

    if execute_plan:
        state = _simulation.get_state()

        # Use LLM-based planning
        from langchain.planner import run_llm_step

        plan = await run_llm_step(state, _simulation.tick)

        logger.info(f"Plan generated: {len(plan.get('commands', []))} commands")
        logger.info(f"Plan: {json.dumps(plan, indent=2)}")

        execution_result = _simulation.apply_plan(plan)
        logger.info(f"Execution result: {json.dumps(execution_result, indent=2)}")

    logger.info(
        f"Tick {_simulation.tick}: Before step - Agents at: {[(a['id'], a['position']) for a in _simulation.agents]}"
    )

    _simulation.step()

    state = _simulation.get_state()
    logger.info(
        f"Tick {_simulation.tick}: After step - Agents at: {[(a['id'], a['position']) for a in state['agents']]}"
    )

    for ws in _websocket_connections:
        try:
            await ws.send_json(state)
        except:
            pass

    return {
        "status": "stepped",
        "tick": _simulation.tick,
        "plan": plan if execute_plan else {},
        "execution": execution_result,
        "metrics": state["metrics"],
    }


@app.post("/api/sim/reset")
async def reset_simulation(seed: Optional[int] = None) -> Dict[str, Any]:
    global _simulation

    from simulation.model import CrisisModel

    seed = seed or 42
    logger.info(f"Resetting simulation with seed={seed}")

    if _simulation is not None:
        config = {
            "width": _simulation.width,
            "height": _simulation.height,
            "seed": seed,
        }
    else:
        config = _load_map_config("small")
        config["seed"] = seed

    _simulation = CrisisModel(
        width=config.get("width", 20),
        height=config.get("height", 20),
        rng_seed=seed,
        map_config=config,
    )

    return {"status": "reset", "seed": seed, "state": _simulation.get_state()}


@app.post("/api/sim/action")
async def execute_action(
    agent_id: str, action: str, target: Optional[list] = None
) -> Dict[str, Any]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    target_tuple = tuple(target) if target else None
    logger.info(
        f"Executing action: agent={agent_id}, action={action}, target={target_tuple}"
    )

    result = _simulation.execute_action(agent_id, action, target_tuple)
    logger.info(f"Action result: {json.dumps(result)}")

    return result


@app.get("/api/sim/metrics")
async def get_metrics() -> Dict[str, Any]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    state = _simulation.get_state()

    return {
        "tick": state["tick"],
        "running": state["running"],
        "metrics": state["metrics"],
        "summary": {
            "total_agents": len(state["agents"]),
            "active_survivors": len(
                [s for s in state["survivors"] if not s["rescued"] and not s["dead"]]
            ),
            "active_fires": len([f for f in state["fires"] if not f["extinguished"]]),
            "active_rubble": len([r for r in state["rubble"] if not r["cleared"]]),
        },
    }


@app.get("/api/sim/maps")
async def list_maps() -> Dict[str, Any]:
    return {
        "maps": ["small", "medium", "hard"],
        "configs": {
            "small": {"width": 20, "height": 20, "difficulty": "easy"},
            "medium": {"width": 30, "height": 30, "difficulty": "medium"},
            "hard": {"width": 40, "height": 40, "difficulty": "hard"},
        },
    }


@app.get("/api/agents/")
async def list_agents() -> List[Dict[str, Any]]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    return _simulation.get_state()["agents"]


@app.get("/api/agents/{agent_id}")
async def get_agent(agent_id: str) -> Dict[str, Any]:
    global _simulation

    if _simulation is None:
        raise HTTPException(status_code=400, detail="Simulation not started")

    for agent in _simulation.get_state()["agents"]:
        if agent["id"] == agent_id:
            return agent

    raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")


@app.websocket("/ws/sim")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    _websocket_connections.append(websocket)
    logger.info("WebSocket client connected")

    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
            except:
                pass
    except WebSocketDisconnect:
        if websocket in _websocket_connections:
            _websocket_connections.remove(websocket)
        logger.info("WebSocket client disconnected")


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "version": "0.1.0",
        "simulation_running": _simulation.running if _simulation else False,
    }


@app.get("/api/llm/interactions")
async def get_llm_interactions() -> Dict[str, Any]:
    """Get recent LLM interactions for debugging/display."""
    from langchain.tracing import get_last_interaction

    interaction = get_last_interaction()
    if interaction:
        return {"has_interaction": True, "interaction": interaction}
    return {"has_interaction": False, "message": "No LLM interactions yet"}


@app.post("/api/llm/clear")
async def clear_llm_interactions() -> Dict[str, Any]:
    """Clear LLM interaction history."""
    from langchain.tracing import clear_interactions

    clear_interactions()
    return {"status": "cleared"}


@app.get("/")
async def root():
    return {
        "name": "CrisisSim Backend",
        "version": "0.1.0",
        "llm_provider": "LM Studio (local)",
        "endpoints": {
            "api_docs": "/docs",
            "ws": "/ws/sim",
            "health": "/api/health",
            "sim_state": "/api/sim/state",
            "sim_step": "/api/sim/step",
        },
    }


def _load_map_config(map_name: str) -> Dict[str, Any]:
    configs = {
        "small": {
            "width": 20,
            "height": 20,
            "fires": [(5, 5), (12, 8)],
            "rubble": [(8, 3), (15, 12)],
            "survivors": [(6, 6), (13, 9), (4, 14)],
            "hospitals": [(2, 2)],
            "depots": [(17, 17)],
            "agents": {"drones": 2, "medics": 2, "trucks": 1},
        },
        "medium": {
            "width": 30,
            "height": 30,
            "fires": [(5, 5), (12, 8), (20, 15), (25, 10)],
            "rubble": [(8, 3), (15, 12), (22, 18), (10, 25)],
            "survivors": [(6, 6), (13, 9), (4, 14), (22, 5), (18, 20), (8, 28)],
            "hospitals": [(2, 2), (25, 25)],
            "depots": [(17, 17), (5, 25)],
            "agents": {"drones": 3, "medics": 3, "trucks": 2},
        },
        "hard": {
            "width": 40,
            "height": 40,
            "fires": [(5, 5), (12, 8), (20, 15), (25, 10), (35, 30), (30, 20)],
            "rubble": [(8, 3), (15, 12), (22, 18), (10, 25), (35, 5), (28, 35)],
            "survivors": [
                (6, 6),
                (13, 9),
                (4, 14),
                (22, 5),
                (18, 20),
                (8, 28),
                (30, 15),
                (35, 25),
                (15, 35),
                (25, 30),
                (5, 38),
                (38, 10),
            ],
            "hospitals": [(2, 2), (25, 25), (35, 35)],
            "depots": [(17, 17), (5, 25), (35, 5)],
            "agents": {"drones": 4, "medics": 4, "trucks": 3},
        },
    }
    return configs.get(map_name, configs["small"])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
