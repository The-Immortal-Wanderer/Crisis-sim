import React, { useState, useEffect } from 'react';
import { llmApi } from '../../services/api';

interface LlmInteraction {
  prompt: string;
  response: string;
  plan: {
    commands: Array<{
      agent_id: string;
      action: string;
      target: number[];
      reason: string;
    }>;
  };
}

export const LlmPanel: React.FC = () => {
  const [interaction, setInteraction] = useState<LlmInteraction | null>(null);
  const [loading, setLoading] = useState(false);

  const fetchInteraction = async () => {
    try {
      const response = await llmApi.getInteractions();
      if (response.data.has_interaction) {
        setInteraction(response.data.interaction);
      }
    } catch (error) {
      console.error('Failed to fetch LLM interaction:', error);
    }
  };

  useEffect(() => {
    const interval = setInterval(fetchInteraction, 2000);
    return () => clearInterval(interval);
  }, []);

  const formatPrompt = (prompt: string) => {
    return prompt.split('\n').map((line, i) => (
      <div key={i} style={{ marginBottom: '4px' }}>{line}</div>
    ));
  };

  const formatResponse = (response: string) => {
    return response.split('\n').map((line, i) => (
      <div key={i} style={{ marginBottom: '4px' }}>{line}</div>
    ));
  };

  if (!interaction) {
    return (
      <div className="llm-panel">
        <h3>🤖 LLM Planning</h3>
        <p className="no-data">No LLM interactions yet</p>
        <button className="refresh-btn" onClick={fetchInteraction} disabled={loading}>
          {loading ? 'Loading...' : 'Refresh'}
        </button>
      </div>
    );
  }

  return (
    <div className="llm-panel">
      <h3>🤖 LLM Planning</h3>
      
      <div className="llm-section">
        <h4>📥 Input Prompt</h4>
        <div className="llm-content input">
          {formatPrompt(interaction.prompt)}
        </div>
      </div>
      
      <div className="llm-section">
        <h4>📤 Model Response</h4>
        <div className="llm-content output">
          {formatResponse(interaction.response)}
        </div>
      </div>
      
      {interaction.plan && interaction.plan.commands && (
        <div className="llm-section">
          <h4>✅ Generated Plan</h4>
          <div className="plan-commands">
            {interaction.plan.commands.map((cmd, i) => (
              <div key={i} className="plan-command">
                <span className="agent">{cmd.agent_id}</span>
                <span className="action">{cmd.action}</span>
                <span className="target">[{cmd.target.join(', ')}]</span>
                <span className="reason">{cmd.reason}</span>
              </div>
            ))}
          </div>
        </div>
      )}
      
      <button className="refresh-btn" onClick={fetchInteraction} disabled={loading}>
        {loading ? 'Loading...' : 'Refresh'}
      </button>
    </div>
  );
};
