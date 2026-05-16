# CrisisSim

Multi-Agent Crisis Response Simulation with LangGraph and React + FastAPI.

## Architecture

```
┌─────────────────────────────────────────────────┐
│              React Frontend (Vite)               │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │MapCanvas │  │ Metrics  │  │  Controls    │   │
│  └──────────┘  └──────────┘  └──────────────┘   │
└─────────────────────────────────────────────────┘
                    │ WebSocket
                    ▼
┌─────────────────────────────────────────────────┐
│              FastAPI Backend                     │
│  ┌──────────────────────────────────────────┐   │
│  │  /api/sim/*  │  /api/agents/*  │ /ws/sim │   │
│  └──────────────────────────────────────────┘   │
│                    │                             │
│  ┌──────────────────────────────────────────┐   │
│  │     LangGraph Supervisor Agent           │   │
│  │  triage → rescue → fire → resource       │   │
│  └──────────────────────────────────────────┘   │
│                    │                             │
│  ┌──────────────────────────────────────────┐   │
│  │         Crisis Simulation Model          │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Install Frontend Dependencies

```bash
cd frontend
npm install
```

### 3. Start LM Studio

- Download [LM Studio](https://lmstudio.ai/)
- Load a quantized model (e.g., `Meta-Llama-3.1-8B-Instruct-Q4_0`)
- Enable "Server" at `http://localhost:1234/v1`

### 4. Run Backend

```bash
cd backend
python main.py
# Server running at http://localhost:8000
```

### 5. Run Frontend

```bash
cd frontend
npm run dev
# Frontend at http://localhost:5173
```

## Features

- **Interactive Map**: Real-time visualization with agents, fires, and survivors
- **Multi-Agent Control**: LangGraph supervisor routing to specialized agents
- **Auto-Play**: Automatic simulation stepping with configurable speed
- **WebSocket Updates**: Real-time state synchronization
- **3 Map Sizes**: Small (20×20), Medium (30×30), Hard (40×40)
- **Agent Types**: Drones (fast), Medics (rescue), Trucks (clear rubble)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/sim/start` | Start new simulation |
| GET | `/api/sim/state` | Get current state |
| POST | `/api/sim/step` | Step simulation |
| POST | `/api/sim/reset` | Reset simulation |
| POST | `/api/sim/action` | Execute agent action |
| GET | `/api/sim/metrics` | Get metrics |
| GET | `/api/agents/` | List all agents |
| WS | `/ws/sim` | WebSocket for real-time updates |

## LangGraph Agents

The supervisor agent routes to specialized agents:

1. **triage_agent**: Assesses crisis situation and prioritizes actions
2. **rescue_agent**: Plans and executes survivor rescues
3. **fire_agent**: Handles fire spread and extinguishing
4. **resource_agent**: Manages agent batteries and hospital capacity

## Project Structure

```
crisis-sim/
├── backend/
│   ├── main.py              # FastAPI server
│   ├── config/settings.py   # Configuration
│   ├── langchain/
│   │   ├── llm.py           # LLM client (LM Studio/OpenAI)
│   │   ├── prompts.py       # Agent prompts
│   │   └── graph.py         # LangGraph workflow
│   ├── simulation/
│   │   ├── model.py         # CrisisModel
│   │   └── types.py         # Pydantic models
│   ├── tools/
│   │   ├── routing.py       # A* pathfinding
│   │   ├── crisis.py        # Crisis assessment
│   │   ├── hospital.py      # Hospital management
│   │   └── resources.py     # Resource tracking
│   └── .env                 # LM Studio config
│
└── frontend/
    ├── src/
    │   ├── App.tsx          # Main app component
    │   ├── App.css          # Styles
    │   ├── services/
    │   │   ├── api.ts       # REST API client
    │   │   └── websocket.ts # WebSocket client
    │   ├── components/
    │   │   ├── Map/GridCanvas.tsx
    │   │   └── Dashboard/MetricsPanel.tsx
    │   └── types/index.ts   # TypeScript types
    └── vite.config.ts       # Vite config
```

## Environment Variables

Create `backend/.env`:

```env
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=lmstudio-community/Meta-Llama-3.1-8B-Instruct-Q4_0
```

## License

MIT
