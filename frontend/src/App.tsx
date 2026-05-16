import React, { useState, useEffect, useCallback, useRef } from 'react';
import { GridCanvas } from './components/Map/GridCanvas';
import { MetricsPanel } from './components/Dashboard/MetricsPanel';
import { LlmPanel } from './components/Dashboard/LlmPanel';
import { simulationApi } from './services/api';
import { wsService } from './services/websocket';
import { SimulationState, SimulationConfig, AgentType } from './types';
import './App.css';

function App() {
  const [state, setState] = useState<SimulationState | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [showConfig, setShowConfig] = useState(false);
  const [autoPlay, setAutoPlay] = useState(false);
  const [config, setConfig] = useState<SimulationConfig>({
    map_name: 'small',
    seed: 42,
    max_ticks: 200,
    provider: 'lm_studio',
    strategy: 'supervisor'
  });

  const autoPlayRef = useRef<NodeJS.Timeout | null>(null);

  const fetchState = useCallback(async () => {
    try {
      const response = await simulationApi.getState();
      setState(response.data);
      setIsRunning(response.data.running);
      if (!response.data.running) {
        setAutoPlay(false);
      }
    } catch (error) {
      console.error('Failed to fetch state:', error);
    }
  }, []);

  useEffect(() => {
    fetchState();
    const unsubscribe = wsService.subscribe((newState) => {
      setState(newState);
      setIsRunning(newState.running);
      if (!newState.running) {
        setAutoPlay(false);
      }
    });
    wsService.connect();
    
    return () => {
      unsubscribe();
      wsService.disconnect();
      if (autoPlayRef.current) {
        clearInterval(autoPlayRef.current);
      }
    };
  }, [fetchState]);

  useEffect(() => {
    if (autoPlay && isRunning) {
      autoPlayRef.current = setInterval(() => {
        handleStep();
      }, 500);
    } else {
      if (autoPlayRef.current) {
        clearInterval(autoPlayRef.current);
        autoPlayRef.current = null;
      }
    }
    
    return () => {
      if (autoPlayRef.current) {
        clearInterval(autoPlayRef.current);
      }
    };
  }, [autoPlay, isRunning]);

  const handleStart = async () => {
    try {
      await simulationApi.start(config);
      setShowConfig(false);
      fetchState();
    } catch (error) {
      console.error('Failed to start simulation:', error);
    }
  };

  const handleStep = async () => {
    try {
      await simulationApi.step(true);
    } catch (error) {
      console.error('Failed to step:', error);
    }
  };

  const handleReset = async () => {
    setAutoPlay(false);
    try {
      await simulationApi.reset(config.seed);
      fetchState();
    } catch (error) {
      console.error('Failed to reset:', error);
    }
  };

  const handleCellClick = (x: number, y: number) => {
    console.log('Cell clicked:', x, y);
  };

  const getAgentCount = (type: AgentType) => state?.agents.filter(a => a.type === type).length || 0;

  return (
    <div className="app">
      <header className="app-header">
        <h1>CrisisSim</h1>
        <p>Multi-Agent Crisis Response with LangGraph</p>
      </header>
      
      <main className="app-main">
        <div className="left-panel">
          <div className="map-container">
            <GridCanvas state={state} onCellClick={handleCellClick} width={600} height={600} />
          </div>
          
          <div className="playback-controls">
            <button 
              className="control-btn primary" 
              onClick={handleStep}
              disabled={!isRunning || autoPlay}
            >
              Step
            </button>
            <button 
              className={`control-btn ${autoPlay ? 'active' : ''}`}
              onClick={() => setAutoPlay(!autoPlay)}
              disabled={!isRunning}
            >
              {autoPlay ? '⏸ Pause' : '▶ Play'}
            </button>
            <button className="control-btn" onClick={handleReset}>⏹ Reset</button>
            <select 
              value={config.map_name} 
              onChange={e => setConfig({ ...config, map_name: e.target.value })}
            >
              <option value="small">Small</option>
              <option value="medium">Medium</option>
              <option value="hard">Hard</option>
            </select>
          </div>
          
          {!isRunning && state && (
            <div className="simulation-ended">
              <p>Simulation ended at tick {state.tick}</p>
              <p>Rescued: {state.metrics.rescued} | Deaths: {state.metrics.deaths}</p>
            </div>
          )}
          
          {!state && (
            <button className="start-btn" onClick={() => setShowConfig(true)}>
              Start New Simulation
            </button>
          )}
        </div>
        
        <div className="right-panel">
          <MetricsPanel state={state} />
          
          <div className="agent-list">
            <h3>Agents ({state?.agents.length || 0})</h3>
            <div className="agent-summary">
              <span title="Drones">🚁 {getAgentCount(AgentType.DRONE)}</span>
              <span title="Medics">⚕️ {getAgentCount(AgentType.MEDIC)}</span>
              <span title="Trucks">🚚 {getAgentCount(AgentType.TRUCK)}</span>
            </div>
            {state?.agents.map(agent => (
              <div key={agent.id} className="agent-item">
                <div className="agent-header">
                  <span className="agent-id">{agent.id}</span>
                  <span 
                    className="agent-status"
                    style={{ 
                      color: agent.status === 'idle' ? '#95a5a6' : 
                             agent.status === 'moving' ? '#3498db' :
                             agent.status === 'rescuing' ? '#2ecc71' :
                             agent.status === 'extinguishing' ? '#e74c3c' : '#888'
                    }}
                  >
                    {agent.status}
                  </span>
                </div>
                <div className="agent-details">
                  <span>[{agent.position[0]}, {agent.position[1]}]</span>
                  <div className="battery-bar">
                    <div 
                      className="battery-fill" 
                      style={{ 
                        width: `${agent.battery}%`, 
                        backgroundColor: agent.battery > 50 ? '#2ecc71' : 
                                       agent.battery > 20 ? '#f1c40f' : '#e74c3c' 
                      }} 
                    />
                  </div>
                </div>
                {agent.carried_survivor && (
                  <div className="agent-cargo">
                    Carrying: {agent.carried_survivor}
                  </div>
                )}
              </div>
            ))}
          </div>
          
          <div className="survivor-list">
            <h3>Survivors ({state?.survivors.filter(s => !s.rescued && !s.dead).length || 0})</h3>
            {state?.survivors.filter(s => !s.rescued && !s.dead).slice(0, 5).map(survivor => (
              <div key={survivor.id} className="survivor-item">
                <span>{survivor.id}</span>
                <span>[{survivor.position[0]}, {survivor.position[1]}]</span>
                <div className="health-bar">
                  <div 
                    className="health-fill"
                    style={{ 
                      width: `${survivor.health}%`,
                      backgroundColor: survivor.health > 50 ? '#2ecc71' :
                                     survivor.health > 25 ? '#f1c40f' : '#e74c3c'
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
          
          <LlmPanel />
        </div>
      </main>
      
      {showConfig && (
        <div className="modal-overlay" onClick={() => setShowConfig(false)}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <h2>Simulation Configuration</h2>
              <button className="close-btn" onClick={() => setShowConfig(false)}>×</button>
            </div>
            <div className="modal-body">
              <div className="form-group">
                <label>Map</label>
                <select 
                  value={config.map_name} 
                  onChange={e => setConfig({ ...config, map_name: e.target.value })}
                >
                  <option value="small">Small (20×20) - Easy</option>
                  <option value="medium">Medium (30×30) - Medium</option>
                  <option value="hard">Hard (40×40) - Hard</option>
                </select>
              </div>
              <div className="form-group">
                <label>Random Seed</label>
                <input 
                  type="number" 
                  value={config.seed} 
                  onChange={e => setConfig({ ...config, seed: Number(e.target.value) })}
                  min={0}
                  max={99999}
                />
              </div>
              <div className="form-group">
                <label>LLM Provider</label>
                <select 
                  value={config.provider} 
                  onChange={e => setConfig({ ...config, provider: e.target.value })}
                >
                  <option value="lm_studio">LM Studio (Local)</option>
                  <option value="openai">OpenAI</option>
                  <option value="groq">Groq</option>
                </select>
              </div>
            </div>
            <div className="modal-footer">
              <button className="btn secondary" onClick={() => setShowConfig(false)}>Cancel</button>
              <button className="btn primary" onClick={handleStart}>Start Simulation</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
