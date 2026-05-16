from typing import Dict, List, Any, Optional, Tuple
import random
import json


class CrisisModel:
    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        rng_seed: int = 42,
        map_config: Optional[Dict] = None,
    ):
        self.random = random.Random(rng_seed)
        self.width = width
        self.height = height
        self.running = True
        self.tick = 0

        self.rescued = 0
        self.deaths = 0
        self.fires_extinguished = 0
        self.rubble_cleared = 0
        self.energy_used = 0

        self._agent_id_counter = 0
        self._survivor_id_counter = 0
        self._fire_id_counter = 0
        self._rubble_id_counter = 0

        self.agents: List[Dict] = []
        self.survivors: List[Dict] = []
        self.fires: List[Dict] = []
        self.rubble: List[Dict] = []
        self.hospitals: List[Dict] = []
        self.depots: List[Dict] = []
        self.grid: List[List[Dict]] = [
            [{"type": "empty", "contents": []} for _ in range(height)]
            for _ in range(width)
        ]

        self._initialize_world(map_config or self._default_map())

        print(
            f"[CrisisModel] Initialized {width}x{height} map with {len(self.agents)} agents, {len(self.survivors)} survivors, {len(self.fires)} fires"
        )

    def _default_map(self) -> Dict:
        return {
            "width": self.width,
            "height": self.height,
            "fires": [(5, 5), (12, 8)],
            "rubble": [(8, 3), (15, 12)],
            "survivors": [(6, 6), (13, 9), (4, 14)],
            "hospitals": [(2, 2)],
            "depots": [(17, 17)],
            "agents": {"drones": 2, "medics": 2, "trucks": 1},
        }

    def _initialize_world(self, config: Dict):
        for pos in config.get("hospitals", []):
            self.hospitals.append(
                {
                    "id": f"hospital_{len(self.hospitals)}",
                    "position": pos,
                    "capacity": 10,
                    "current_patients": 0,
                }
            )
            self._place_on_grid(pos, "hospital")
            print(f"[CrisisModel] Placed hospital at {pos}")

        for pos in config.get("depots", []):
            self.depots.append(
                {
                    "id": f"depot_{len(self.depots)}",
                    "position": pos,
                    "charging_slots": 4,
                    "currently_charging": 0,
                }
            )
            self._place_on_grid(pos, "depot")
            print(f"[CrisisModel] Placed depot at {pos}")

        for pos in config.get("fires", []):
            fire_id = f"fire_{self._fire_id_counter}"
            self._fire_id_counter += 1
            self.fires.append(
                {
                    "id": fire_id,
                    "position": pos,
                    "intensity": 1.0,
                    "extinguished": False,
                }
            )
            self._place_on_grid(pos, "fire")
            print(f"[CrisisModel] Placed fire at {pos}")

        for pos in config.get("rubble", []):
            rubble_id = f"rubble_{self._rubble_id_counter}"
            self._rubble_id_counter += 1
            self.rubble.append({"id": rubble_id, "position": pos, "cleared": False})
            self._place_on_grid(pos, "rubble")
            print(f"[CrisisModel] Placed rubble at {pos}")

        for pos in config.get("survivors", []):
            survivor_id = f"survivor_{self._survivor_id_counter}"
            self._survivor_id_counter += 1
            self.survivors.append(
                {
                    "id": survivor_id,
                    "position": pos,
                    "health": 100.0,
                    "rescued": False,
                    "dead": False,
                }
            )
            print(f"[CrisisModel] Placed survivor at {pos}")

        agent_config = config.get("agents", {})

        for i in range(agent_config.get("drones", 2)):
            agent = {
                "id": f"drone_{i}",
                "type": "drone",
                "position": self._get_random_empty_position(),
                "battery": 80.0,
                "status": "idle",
                "target": None,
                "carried_survivor": None,
                "tasks_completed": 0,
            }
            self.agents.append(agent)
            print(f"[CrisisModel] Created drone at {agent['position']}")

        for i in range(agent_config.get("medics", 2)):
            agent = {
                "id": f"medic_{i}",
                "type": "medic",
                "position": self._get_random_empty_position(),
                "battery": 100.0,
                "status": "idle",
                "target": None,
                "carried_survivor": None,
                "tasks_completed": 0,
            }
            self.agents.append(agent)
            print(f"[CrisisModel] Created medic at {agent['position']}")

        for i in range(agent_config.get("trucks", 1)):
            agent = {
                "id": f"truck_{i}",
                "type": "truck",
                "position": self._get_random_empty_position(),
                "battery": 150.0,
                "status": "idle",
                "target": None,
                "carried_survivor": None,
                "tasks_completed": 0,
            }
            self.agents.append(agent)
            print(f"[CrisisModel] Created truck at {agent['position']}")

    def _place_on_grid(self, pos: Tuple[int, int], cell_type: str):
        x, y = pos
        if 0 <= x < self.width and 0 <= y < self.height:
            self.grid[x][y]["type"] = cell_type

    def _get_random_empty_position(self) -> Tuple[int, int]:
        attempts = 0
        while attempts < 100:
            x = self.random.randint(0, self.width - 1)
            y = self.random.randint(0, self.height - 1)
            if self.grid[x][y]["type"] == "empty":
                return (x, y)
            attempts += 1
        return (0, 0)

    def is_valid_position(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        return self.grid[x][y]["type"] not in ["building"]

    def step(self):
        if not self.running:
            return

        self.tick += 1
        print(f"\n[CrisisModel] === TICK {self.tick} ===")
        print(
            f"[CrisisModel] Before step: {[(a['id'], a['position'], a['status']) for a in self.agents]}"
        )

        self._update_agents()

        print(
            f"[CrisisModel] After agent update: {[(a['id'], a['position'], a['status']) for a in self.agents]}"
        )

        self._spread_fires()
        self._update_survivors()
        self._check_termination()

        print(
            f"[CrisisModel] End of tick {self.tick}: rescued={self.rescued}, deaths={self.deaths}"
        )

    def _update_agents(self):
        for agent in self.agents:
            if agent["battery"] <= 0:
                agent["status"] = "waiting"
                print(f"[CrisisModel] Agent {agent['id']} has no battery, waiting")
                continue

            if agent["target"]:
                old_pos = agent["position"]
                self._move_agent_toward(agent, agent["target"])
                new_pos = agent["position"]
                if old_pos != new_pos:
                    print(
                        f"[CrisisModel] Agent {agent['id']} moved from {old_pos} to {new_pos}"
                    )
            else:
                print(
                    f"[CrisisModel] Agent {agent['id']} has no target, staying at {agent['position']}"
                )

    def _move_agent_toward(self, agent: Dict, target: Tuple[int, int]):
        x, y = agent["position"]
        tx, ty = target

        dx = 1 if tx > x else -1 if tx < x else 0
        dy = 1 if ty > y else -1 if ty < y else 0

        speed = 2 if agent["type"] == "drone" else 1
        new_pos = (x + dx * speed, y + dy * speed)

        print(
            f"[CrisisModel] Moving {agent['id']} from {agent['position']} toward {target} (dx={dx}, dy={dy}, speed={speed})"
        )

        if self.is_valid_position(new_pos):
            agent["position"] = new_pos
            agent["battery"] -= 0.5 * speed
            agent["status"] = "moving"
            self.energy_used += speed
        else:
            print(
                f"[CrisisModel] Cannot move {agent['id']} to {new_pos} - invalid position"
            )
            agent["status"] = "idle"
            agent["target"] = None

    def _spread_fires(self):
        p_spread = 0.025
        active_fires = [f for f in self.fires if not f["extinguished"]]
        fires_before = len(active_fires)

        for fire in active_fires:
            if self.random.random() < p_spread:
                x, y = fire["position"]
                for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        if (
                            self.grid[nx][ny]["type"] == "empty"
                            and self.random.random() < 0.5
                        ):
                            fire_id = f"fire_{self._fire_id_counter}"
                            self._fire_id_counter += 1
                            new_fire = {
                                "id": fire_id,
                                "position": (nx, ny),
                                "intensity": 1.0,
                                "extinguished": False,
                            }
                            self.fires.append(new_fire)
                            self._place_on_grid((nx, ny), "fire")
                            print(f"[CrisisModel] Fire spread to {(nx, ny)}")

        fires_after = len([f for f in self.fires if not f["extinguished"]])
        if fires_after > fires_before:
            print(f"[CrisisModel] Fire spread: {fires_before} -> {fires_after} fires")

    def _update_survivors(self):
        for survivor in self.survivors:
            if not survivor["rescued"] and not survivor["dead"]:
                survivor["health"] -= 0.5
                if survivor["health"] <= 0:
                    survivor["dead"] = True
                    self.deaths += 1
                    print(f"[CrisisModel] Survivor {survivor['id']} died!")

    def _check_termination(self):
        active_survivors = [
            s for s in self.survivors if not s["rescued"] and not s["dead"]
        ]
        if not active_survivors:
            print(f"[CrisisModel] Simulation ended - no active survivors")
            self.running = False

    def get_state(self) -> Dict[str, Any]:
        return {
            "tick": self.tick,
            "running": self.running,
            "grid_width": self.width,
            "grid_height": self.height,
            "cells": [
                {
                    "x": x,
                    "y": y,
                    "type": self.grid[x][y]["type"],
                    "contents": self.grid[x][y]["contents"],
                }
                for x in range(self.width)
                for y in range(self.height)
            ],
            "agents": self.agents,
            "survivors": self.survivors,
            "fires": self.fires,
            "rubble": self.rubble,
            "metrics": {
                "tick": self.tick,
                "rescued": self.rescued,
                "deaths": self.deaths,
                "fires_extinguished": self.fires_extinguished,
                "rubble_cleared": self.rubble_cleared,
                "energy_used": self.energy_used,
            },
        }

    def execute_action(
        self, agent_id: str, action: str, target: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        print(
            f"[CrisisModel] execute_action: agent={agent_id}, action={action}, target={target}"
        )

        for agent in self.agents:
            if agent["id"] == agent_id:
                if action == "move_to" and target:
                    print(f"[CrisisModel] Agent {agent_id} setting target to {target}")
                    agent["target"] = target
                    agent["status"] = "moving"
                    return {"success": True, "action": "target_set", "target": target}

                elif action == "rescue":
                    x, y = agent["position"]
                    for survivor in self.survivors:
                        if (
                            not survivor["rescued"]
                            and not survivor["dead"]
                            and survivor["position"] == (x, y)
                        ):
                            survivor["rescued"] = True
                            survivor["rescue_time"] = self.tick
                            agent["carried_survivor"] = survivor["id"]
                            agent["status"] = "rescuing"
                            agent["tasks_completed"] += 1
                            self.rescued += 1
                            print(
                                f"[CrisisModel] Agent {agent_id} rescued survivor {survivor['id']}"
                            )
                            return {
                                "success": True,
                                "action": "rescued",
                                "survivor_id": survivor["id"],
                            }
                    return {
                        "success": False,
                        "error": "No survivor at current position",
                    }

                elif action == "extinguish":
                    x, y = agent["position"]
                    for fire in self.fires:
                        if not fire["extinished"] and fire["position"] == (x, y):
                            fire["extinguished"] = True
                            self.fires_extinguished += 1
                            agent["status"] = "extinguishing"
                            agent["tasks_completed"] += 1
                            self._place_on_grid(fire["position"], "empty")
                            print(
                                f"[CrisisModel] Agent {agent_id} extinguished fire {fire['id']}"
                            )
                            return {
                                "success": True,
                                "action": "extinguished",
                                "fire_id": fire["id"],
                            }
                    return {"success": False, "error": "No fire at current position"}

                elif action == "clear":
                    x, y = agent["position"]
                    for rub in self.rubble:
                        if not rub["cleared"] and rub["position"] == (x, y):
                            rub["cleared"] = True
                            self.rubble_cleared += 1
                            agent["status"] = "clearing"
                            agent["tasks_completed"] += 1
                            self._place_on_grid(rub["position"], "empty")
                            print(
                                f"[CrisisModel] Agent {agent_id} cleared rubble {rub['id']}"
                            )
                            return {
                                "success": True,
                                "action": "cleared",
                                "rubble_id": rub["id"],
                            }
                    return {"success": False, "error": "No rubble at current position"}

                elif action == "recharge":
                    for depot in self.depots:
                        agent["position"] = depot["position"]
                        agent["status"] = "recharging"
                        agent["battery"] = min(agent["battery"] + 10, 100)
                        print(f"[CrisisModel] Agent {agent_id} recharging at depot")
                        return {
                            "success": True,
                            "action": "recharging",
                            "battery": agent["battery"],
                        }
                    return {"success": False, "error": "No depot available"}

                else:
                    return {"success": False, "error": f"Unknown action: {action}"}

        return {"success": False, "error": f"Agent {agent_id} not found"}

    def apply_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        print(f"[CrisisModel] apply_plan: {json.dumps(plan)}")

        results = []
        commands = plan.get("commands", [])

        for cmd in commands:
            agent_id = cmd.get("agent_id")
            action = cmd.get("action")
            target = tuple(cmd["target"]) if cmd.get("target") else None

            result = self.execute_action(agent_id, action, target)
            result["command"] = cmd
            results.append(result)
            print(f"[CrisisModel] Command result: {json.dumps(result)}")

        return {"executed": len(results), "results": results}
