from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime


class CellType(str, Enum):
    EMPTY = "empty"
    ROAD = "road"
    BUILDING = "building"
    RUBBLE = "rubble"
    FIRE = "fire"
    HOSPITAL = "hospital"
    DEPOT = "depot"


class AgentType(str, Enum):
    DRONE = "drone"
    MEDIC = "medic"
    TRUCK = "truck"


class AgentStatus(str, Enum):
    IDLE = "idle"
    MOVING = "moving"
    RESCUING = "rescuing"
    EXTINGUISHING = "extinguishing"
    CLEARING = "clearing"
    RECHARGING = "recharging"
    WAITING = "waiting"


class AgentState(BaseModel):
    id: str
    type: AgentType
    position: tuple[int, int]
    battery: float = Field(default=100.0, ge=0, le=100)
    status: AgentStatus = AgentStatus.IDLE
    target: Optional[tuple[int, int]] = None
    carried_survivor: Optional[str] = None
    tasks_completed: int = 0


class SurvivorState(BaseModel):
    id: str
    position: tuple[int, int]
    health: float = Field(default=100.0, ge=0, le=100)
    rescued: bool = False
    dead: bool = False
    rescue_time: Optional[int] = None
    discovered_by: Optional[str] = None


class FireState(BaseModel):
    id: str
    position: tuple[int, int]
    intensity: float = Field(default=1.0, ge=0, le=10)
    spread_probability: float = Field(default=0.025)
    extinguished: bool = False


class RubbleState(BaseModel):
    id: str
    position: tuple[int, int]
    cleared: bool = False


class CellState(BaseModel):
    x: int
    y: int
    type: CellType
    contents: List[str] = []


class SimulationMetrics(BaseModel):
    tick: int
    rescued: int = 0
    deaths: int = 0
    fires_extinguished: int = 0
    rubble_cleared: int = 0
    energy_used: int = 0
    tool_calls: int = 0
    invalid_json: int = 0
    replans: int = 0
    hospital_overflows: int = 0


class SimulationState(BaseModel):
    tick: int
    running: bool
    grid_width: int
    grid_height: int
    cells: List[CellState]
    agents: List[AgentState]
    survivors: List[SurvivorState]
    fires: List[FireState]
    rubble: List[RubbleState]
    metrics: SimulationMetrics
    last_action: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class SimulationConfig(BaseModel):
    map_name: str = "small"
    seed: int = 42
    max_ticks: int = 200
    tick_rate: float = 0.1
    provider: str = "lm_studio"
    strategy: str = "supervisor"


class ActionRequest(BaseModel):
    agent_id: str
    action: str
    target: Optional[tuple[int, int]] = None
    parameters: Dict[str, Any] = {}


class AgentCommand(BaseModel):
    agent_id: str
    command: str
    target: Optional[tuple[int, int]] = None
    reason: str = ""
