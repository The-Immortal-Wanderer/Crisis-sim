import React from 'react';
import { SimulationState } from '../../types';

interface MetricsPanelProps {
  state: SimulationState | null;
}

export const MetricsPanel: React.FC<MetricsPanelProps> = ({ state }) => {
  if (!state) {
    return (
      <div className="metrics-panel">
        <h3>Metrics</h3>
        <p className="no-data">No simulation running</p>
      </div>
    );
  }

  const { metrics } = state;
  const metricItems = [
    { label: 'Tick', value: metrics.tick, color: '#3498db' },
    { label: 'Rescued', value: metrics.rescued, color: '#2ecc71' },
    { label: 'Deaths', value: metrics.deaths, color: '#e74c3c' },
    { label: 'Fires Out', value: metrics.fires_extinguished, color: '#f39c12' },
    { label: 'Rubble', value: metrics.rubble_cleared, color: '#9b59b6' },
    { label: 'Energy', value: metrics.energy_used, color: '#1abc9c' }
  ];

  return (
    <div className="metrics-panel">
      <h3>Metrics</h3>
      <div className="metrics-grid">
        {metricItems.map(item => (
          <div key={item.label} className="metric-item">
            <span className="metric-value" style={{ color: item.color }}>{item.value}</span>
            <span className="metric-label">{item.label}</span>
          </div>
        ))}
      </div>
      <div className="simulation-status">
        <span className={`status-indicator ${state.running ? 'running' : 'stopped'}`}>
          {state.running ? '● Running' : '○ Stopped'}
        </span>
      </div>
    </div>
  );
};
