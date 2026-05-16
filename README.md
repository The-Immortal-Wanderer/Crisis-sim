# CrisisSim

Multi-Agent Crisis Response Simulation. A Mesa (Agent-Based Modeling) framework where LLM-driven agents coordinate disaster response on a grid map. Agents plan their moves using one of three reasoning strategies and execute actions through a turn-based simulation engine.

## Quick Start

```bash
# Set up Python environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac
pip install -r requirements.txt
cd backend && pip install -r requirements.txt && cd ..

# Set your LLM provider (at least one)
set GEMINI_API_KEY=your_key_here
set GROQ_API_KEY=your_key_here

# Run a simulation
python main.py --strategy react --map configs/map_small.yaml --seed 42
```

See [backend/README.md](backend/README.md) for backend API and frontend setup.

## Architecture

CrisisSim has two independent execution paths:

**CLI simulation (Mesa).** `main.py` drives a Mesa `CrisisModel` on a grid. At each tick, the model's state is serialized and passed to an LLM planner (using ReAct, Chain-of-Thought, or Reflexion). The planner returns JSON commands that the agents execute. This is the path used for batch experiments and research.

**FastAPI backend.** `backend/main.py` serves the same Mesa model through a REST API and WebSocket. A React + Vite frontend (`frontend/`) provides real-time visualization. The backend uses LangGraph for multi-agent orchestration. See `backend/README.md` for details.

```
┌─────────────────────────────────────────────────┐
│  CLI (main.py)                                   │
│  Mesa CrisisModel ── LLM Planner ── Agents        │
│  (batch, research)                                │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│  Backend (FastAPI)                               │
│  LangGraph Supervisor ── REST/WS ── React UI     │
│  (interactive, visualization)                    │
└─────────────────────────────────────────────────┘
```

### Core Components

- **Mesa ABM engine.** Grid-based discrete-time simulation with simultaneous activation. Handles movement, collision, resource consumption, fire spread, and survivor health.
- **LLM integration layer.** Plugs into Google Gemini, Groq, Ollama, or LM Studio. Each provider gets a unified interface with timeout handling and retry logic.
- **Reasoning strategies.** Three modes for generating agent plans, each with different trade-offs.
- **JSON sanitization.** A regex-based extraction layer that recovers valid JSON from messy LLM outputs. Handles markdown fences, trailing commas, truncation, and nested code blocks.
- **Decision caching.** Results from the LLM planner are cached per state hash. Repeated states skip the round trip.

## Agent Types

Each simulation spawns a team of specialized agents:

| Agent | Role | Abilities |
|-------|------|-----------|
| **Drone** (Scout) | Fast reconnaissance | Scans tiles, detects survivors and fires, low energy cost per move |
| **Medic** (Rescue) | Survivor extraction | Picks up and carries survivors to hospitals, triages by health level |
| **Truck** (Engineer) | Hazard clearance | Extinguishes fires, clears rubble, carries water for firefighting |

Survivors are non-agent entities with health states (stable, injured, critical) and a life deadline. They degrade over time until rescued or perishing.

The LLM planner acts as the command layer, issuing move and act commands to all agents each tick.

## Reasoning Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| **Chain-of-Thought** (CoT) | Step-by-step reasoning before action selection | Complex multi-step problems |
| **ReAct** | Interleaved reasoning and tool calls | Dynamic environments |
| **Reflexion** | Self-critique loop that learns from past mistakes | Long-running simulations |

You can also use the `mock` provider to run without any LLM, which is useful for testing the simulation engine itself.

## Maps

Map configs live in `configs/` as YAML files:

```yaml
# configs/map_small.yaml
width: 20
height: 20
depot: [1, 1]
hospitals: [[17, 2], [15, 15]]
buildings: [[5,5], [5,6], [6,5], ...]
initial_fires: [[8, 3], [12, 12]]
rubble: [[7, 7], [7, 8], [8, 7]]
survivors: 15
```

| Config | Survivors | Fires | Difficulty |
|--------|-----------|-------|------------|
| `map_small.yaml` | 15 | 2 | Easy |
| `map_medium.yaml` | 20 | 3 | Medium |
| `map_hard.yaml` | 25 | 3 | Hard |

All three configs use a 20x20 grid. The difficulty comes from more survivors, denser hazards, and less favorable resource placement. The backend also supports programmatic maps at 30x30 and 40x40.

## Scoring

```
score = survivors_rescued x weight(medic_skill)
        - infrastructure_damage
        - response_time_penalty
```

Agents better at their specialty earn more weight: medics amplify rescue score, trucks reduce damage penalties. The formula rewards fast, efficient response over brute force.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | API key for Google Gemini | required |
| `GROQ_API_KEY` | API key for Groq | required |
| `OLLAMA_MODEL` | Ollama model name | `llama3.2` |
| `LM_STUDIO_BASE_URL` | LM Studio server URL | `http://localhost:1234/v1` |
| `LM_STUDIO_MODEL` | LM Studio model name | required |
| `LLM_PROVIDER` | Selected provider | `ollama` |
| `STRATEGY` | Reasoning strategy | `react` |
| `RUN_ID` | Unique run identifier (auto-generated) | auto |

## Usage

### CLI Simulation

```bash
# Default run (ReAct, small map, seed 42)
python main.py

# Choose provider and strategy
python main.py --provider gemini --strategy reflexion --map configs/map_medium.yaml

# Run with visualization (Mesa web UI)
python server.py

# Available flags
# --map       Path to map config YAML
# --provider  llm provider: mock, groq, gemini, ollama
# --strategy  reasoning: react, reflexion, cot, chain_of_thought
# --seed      Random seed for reproducibility
# --ticks     Max simulation steps (default 200)
# --render    Render matplotlib visualization
```

### FastAPI Backend

```bash
cd backend
python main.py
# Server at http://localhost:8000
# API docs at http://localhost:8000/docs
```

See [backend/README.md](backend/README.md) for frontend setup, WebSocket usage, and API endpoints.

## Research Context

The project includes an experiment runner (`utils/experiment_runner.py`) for systematic evaluation:

- **Configuration.** Run a suite across 3 strategies x 3 maps x 5 seeds = 45 experiments.
- **Metrics collected.** Survivors rescued, deaths, response time, fires extinguished, roads cleared, energy used, tool calls, invalid JSON count, replans, hospital overflow events.
- **Logging.** Each run produces a JSONL log in `logs/` with per-tick state snapshots and plans.
- **Comparison.** Results across strategies, providers, and seeds can be aggregated for statistical analysis.

## Project Structure

```
crisis-sim/
├── main.py                    # CLI entry point
├── server.py                  # Mesa visual server
├── requirements.txt           # Python dependencies
├── configs/                   # Map YAML configs
│   ├── map_small.yaml
│   ├── map_medium.yaml
│   └── map_hard.yaml
├── env/                       # Simulation engine
│   ├── world.py               # CrisisModel (Mesa)
│   ├── agents.py              # Drone, Medic, Truck, Survivor
│   ├── dynamics.py            # Fire spread, aftershocks
│   └── sensors.py             # Agent sensing
├── reasoning/                 # LLM planning strategies
│   ├── planner.py             # Strategy router
│   ├── react.py               # ReAct implementation
│   ├── cot.py                 # Chain-of-Thought
│   ├── reflexion.py           # Reflexion with self-critique
│   └── llm_client.py          # Provider wrappers
├── tools/                     # Agent action helpers
│   ├── routing.py             # A* pathfinding
│   ├── hospital.py            # Hospital management
│   ├── resources.py           # Resource tracking
│   └── llm_tools.py           # LL-invokable tools
├── utils/                     # Infrastructure
│   ├── experiment_runner.py   # Batch experiment harness
│   ├── config.py              # Configuration loader
│   ├── logging.py             # JSONL logging
│   └── visualization.py       # Matplotlib rendering
├── backend/                   # FastAPI + LangGraph (see backend/README.md)
│   ├── main.py
│   ├── langchain/
│   ├── simulation/
│   └── tools/
└── frontend/                  # React + Vite UI (see backend/README.md)
    ├── src/
    └── vite.config.ts
```

## Dependencies

**Root:** mesa, numpy, pandas, pyyaml, matplotlib, tqdm, groq, google-generativeai

**Backend:** fastapi, uvicorn, langchain, langgraph, pydantic, httpx, python-dotenv, websockets

## License

MIT. See [backend/README.md](backend/README.md) for backend-specific details.
