export enum CellType {
  EMPTY = 'empty',
  ROAD = 'road',
  BUILDING = 'building',
  RUBBLE = 'rubble',
  FIRE = 'fire',
  HOSPITAL = 'hospital',
  DEPOT = 'depot'
}

export enum AgentType {
  DRONE = 'drone',
  MEDIC = 'medic',
  TRUCK = 'truck'
}

export enum AgentStatus {
  IDLE = 'idle',
  MOVING = 'moving',
  RESCUING = 'rescuing',
  EXTINGUISHING = 'extinguishing',
  CLEARING = 'clearing',
  RECHARGING = 'recharging',
  WAITING = 'waiting'
}

export interface Agent {
  id: string;
  type: AgentType;
  position: [number, number];
  battery: number;
  status: AgentStatus;
  target?: [number, number];
  carried_survivor?: string;
  tasks_completed: number;
}

export interface Survivor {
  id: string;
  position: [number, number];
  health: number;
  rescued: boolean;
  dead: boolean;
  rescue_time?: number;
  discovered_by?: string;
}

export interface Fire {
  id: string;
  position: [number, number];
  intensity: number;
  extinguished: boolean;
}

export interface Rubble {
  id: string;
  position: [number, number];
  cleared: boolean;
}

export interface Cell {
  x: number;
  y: number;
  type: CellType;
  contents: string[];
}

export interface Metrics {
  tick: number;
  rescued: number;
  deaths: number;
  fires_extinguished: number;
  rubble_cleared: number;
  energy_used: number;
}

export interface SimulationState {
  tick: number;
  running: boolean;
  grid_width: number;
  grid_height: number;
  cells: Cell[];
  agents: Agent[];
  survivors: Survivor[];
  fires: Fire[];
  rubble: Rubble[];
  metrics: Metrics;
  last_action?: Record<string, unknown>;
  timestamp: string;
}

export interface SimulationConfig {
  map_name: string;
  seed: number;
  max_ticks: number;
  provider: string;
  strategy: string;
}

export interface MapInfo {
  name: string;
  width: number;
  height: number;
  fire_count: number;
  rubble_count: number;
  survivor_count: number;
  difficulty: 'easy' | 'medium' | 'hard';
}
