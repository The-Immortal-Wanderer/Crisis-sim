import React, { useRef, useEffect, useCallback } from 'react';
import { SimulationState, CellType, AgentType } from '../../types';

interface GridCanvasProps {
  state: SimulationState | null;
  onCellClick?: (x: number, y: number) => void;
  width?: number;
  height?: number;
}

const CELL_SIZE = 20;
const COLORS: Record<CellType, string> = {
  [CellType.EMPTY]: '#1a1a2e',
  [CellType.ROAD]: '#2d2d44',
  [CellType.BUILDING]: '#4a4a5a',
  [CellType.RUBBLE]: '#5c4033',
  [CellType.FIRE]: '#e74c3c',
  [CellType.HOSPITAL]: '#27ae60',
  [CellType.DEPOT]: '#f39c12'
};

const AGENT_COLORS: Record<AgentType, string> = {
  [AgentType.DRONE]: '#3498db',
  [AgentType.MEDIC]: '#9b59b6',
  [AgentType.TRUCK]: '#e67e22'
};

export const GridCanvas: React.FC<GridCanvasProps> = ({
  state,
  onCellClick,
  width = 600,
  height = 600
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !state) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const gridWidth = state.grid_width;
    const gridHeight = state.grid_height;
    const cellWidth = width / gridWidth;
    const cellHeight = height / gridHeight;

    ctx.fillStyle = '#0f0f1a';
    ctx.fillRect(0, 0, width, height);

    const cellMap = new Map<string, string>();
    state.cells.forEach(cell => {
      cellMap.set(`${cell.x},${cell.y}`, cell.type);
    });

    for (let y = 0; y < gridHeight; y++) {
      for (let x = 0; x < gridWidth; x++) {
        const cellType = cellMap.get(`${x},${y}`) || CellType.EMPTY;
        ctx.fillStyle = COLORS[cellType as CellType] || COLORS[CellType.EMPTY];
        ctx.fillRect(x * cellWidth, y * cellHeight, cellWidth - 1, cellHeight - 1);
      }
    }

    ctx.strokeStyle = '#2a2a3a';
    ctx.lineWidth = 0.5;
    for (let x = 0; x <= gridWidth; x++) {
      ctx.beginPath();
      ctx.moveTo(x * cellWidth, 0);
      ctx.lineTo(x * cellWidth, height);
      ctx.stroke();
    }
    for (let y = 0; y <= gridHeight; y++) {
      ctx.beginPath();
      ctx.moveTo(0, y * cellHeight);
      ctx.lineTo(width, y * cellHeight);
      ctx.stroke();
    }

    state.fires.forEach(fire => {
      if (!fire.extinguished) {
        const [fx, fy] = fire.position;
        const gradient = ctx.createRadialGradient(
          fx * cellWidth + cellWidth / 2, fy * cellHeight + cellHeight / 2, 0,
          fx * cellWidth + cellWidth / 2, fy * cellHeight + cellHeight / 2, cellWidth
        );
        gradient.addColorStop(0, '#ff6b35');
        gradient.addColorStop(0.5, '#e74c3c');
        gradient.addColorStop(1, 'transparent');
        ctx.fillStyle = gradient;
        ctx.fillRect(fx * cellWidth - cellWidth / 2, fy * cellHeight - cellHeight / 2, cellWidth * 2, cellHeight * 2);
      }
    });

    state.survivors.forEach(survivor => {
      if (!survivor.rescued && !survivor.dead) {
        const [sx, sy] = survivor.position;
        ctx.fillStyle = '#3498db';
        ctx.beginPath();
        ctx.arc(sx * cellWidth + cellWidth / 2, sy * cellHeight + cellHeight / 2, cellWidth / 3, 0, Math.PI * 2);
        ctx.fill();
        const healthColor = survivor.health > 50 ? '#2ecc71' : survivor.health > 25 ? '#f1c40f' : '#e74c3c';
        ctx.fillStyle = healthColor;
        ctx.fillRect(sx * cellWidth + 2, sy * cellHeight + cellHeight - 4, (cellWidth - 4) * (survivor.health / 100), 3);
      }
    });

    state.agents.forEach(agent => {
      const [ax, ay] = agent.position;
      const color = AGENT_COLORS[agent.type];
      ctx.fillStyle = color;

      if (agent.type === AgentType.DRONE) {
        ctx.beginPath();
        ctx.moveTo(ax * cellWidth + cellWidth / 2, ay * cellHeight + 2);
        ctx.lineTo(ax * cellWidth + 2, ay * cellHeight + cellHeight - 2);
        ctx.lineTo(ax * cellWidth + cellWidth - 2, ay * cellHeight + cellHeight - 2);
        ctx.closePath();
        ctx.fill();
      } else if (agent.type === AgentType.MEDIC) {
        ctx.beginPath();
        ctx.arc(ax * cellWidth + cellWidth / 2, ay * cellHeight + cellHeight / 2, cellWidth / 2 - 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillRect(ax * cellWidth + 2, ay * cellHeight + 2, cellWidth - 4, cellHeight - 4);
      }

      const batteryWidth = cellWidth - 4;
      const batteryFilled = batteryWidth * (agent.battery / 100);
      ctx.fillStyle = '#333';
      ctx.fillRect(ax * cellWidth + 2, ay * cellHeight + cellHeight - 6, batteryWidth, 3);
      ctx.fillStyle = agent.battery > 50 ? '#2ecc71' : agent.battery > 20 ? '#f1c40f' : '#e74c3c';
      ctx.fillRect(ax * cellWidth + 2, ay * cellHeight + cellHeight - 6, batteryFilled, 3);
    });

  }, [state, width, height]);

  useEffect(() => { draw(); }, [draw]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onCellClick || !state) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const cellWidth = width / state.grid_width;
    const cellHeight = height / state.grid_height;
    onCellClick(Math.floor(x / cellWidth), Math.floor(y / cellHeight));
  };

  return (
    <div style={{ display: 'flex', justifyContent: 'center', backgroundColor: '#0f0f1a', borderRadius: '8px', padding: '10px' }}>
      <canvas ref={canvasRef} width={width} height={height} onClick={handleClick} style={{ cursor: onCellClick ? 'crosshair' : 'default', borderRadius: '4px' }} />
    </div>
  );
};
