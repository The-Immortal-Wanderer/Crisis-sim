import axios from 'axios';
import { SimulationState, SimulationConfig } from '../types';

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' }
});

export const simulationApi = {
  start: (config: SimulationConfig) => api.post('/sim/start', config),
  getState: () => api.get<SimulationState>('/sim/state'),
  step: (executePlan: boolean = true) => api.post('/sim/step', { execute_plan: executePlan }),
  reset: (seed?: number) => api.post('/sim/reset', { seed }),
  executeAction: (agentId: string, action: string, target?: [number, number]) =>
    api.post('/sim/action', { agent_id: agentId, action, target }),
  getMetrics: () => api.get('/sim/metrics'),
  listMaps: () => api.get<{ maps: { name: string }[] }>('/sim/maps')
};

export const agentApi = {
  list: () => api.get<Agent[]>('/agents/')
};

export const llmApi = {
  getInteractions: () => api.get('/llm/interactions'),
  clearInteractions: () => api.post('/llm/clear')
};

export default api;
