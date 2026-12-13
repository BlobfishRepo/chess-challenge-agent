import type { AgentConfig, AgentDefinition, ChessCheckpoint } from './types';

export const agentDefaults = (challenged = false) => ({
  type: 'random', checkpoint: '', simulations: 32, skill: 10, elo: '',
  nodes: 3000, plies: 8, probability: .75, challenged,
});
export type AgentSettingsValue = ReturnType<typeof agentDefaults>;

export function agentConfig(value: AgentSettingsValue, checkpoints: ChessCheckpoint[]): AgentConfig {
  const { type, simulations, plies, skill, nodes, elo, probability } = value;
  if (type === 'rollout-mcts') return { type, parameters: { simulations, plies } };
  if (type === 'stockfish' || type === 'stochastic-stockfish') {
    return { type, parameters: { skill, nodes, ...(elo ? { elo: Number(elo) } : {}),
      ...(type === 'stochastic-stockfish' ? { probability } : {}) } };
  }
  if (type !== 'mcts-checkpoint') return { type, parameters: {} };
  const usable = checkpoints.filter(item => item.available);
  const checkpoint = usable.length === 1 ? usable[0] : usable.find(item => item.id === value.checkpoint);
  if (!checkpoint) throw new Error(checkpoints[0]?.blocker ?? 'Select a usable chess checkpoint.');
  return { type, parameters: { checkpoint: checkpoint.path, nnue: checkpoint.nnue, simulations } };
}

export function AgentSettings({ value, update, agents, checkpoints }: {
  value: AgentSettingsValue; update: (patch: Partial<AgentSettingsValue>) => void;
  agents: AgentDefinition[]; checkpoints: ChessCheckpoint[];
}) {
  const mcts = ['mcts-checkpoint', 'rollout-mcts'].includes(value.type);
  const engine = ['stockfish', 'stochastic-stockfish'].includes(value.type);
  const usable = checkpoints.filter(item => item.available);
  const number = (key: 'simulations' | 'plies' | 'nodes' | 'skill' | 'probability',
    min: number, max: number, step = 1) => <input type="number" required min={min} max={max}
      step={step} value={value[key]} onChange={event => update({ [key]: Number(event.target.value) })}/>;
  return <>
    <label>Agent<select value={value.type} onChange={event => update({ type: event.target.value })}>
      {agents.map(item => <option key={item.type} value={item.type}>{item.label}</option>)}
    </select></label>
    {value.type === 'mcts-checkpoint' && (usable.length > 1
      ? <label>Chess checkpoint<select value={value.checkpoint} onChange={event => update({ checkpoint: event.target.value })}>
        <option value="">Select a checkpoint</option>
        {usable.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      : <p className="checkpoint-note">{usable[0]?.name ?? checkpoints[0]?.blocker ?? 'Checkpoint unavailable'}</p>)}
    {mcts && <label>Search budget (simulations per move){number('simulations', 1, 100000)}
      <small>More simulations explore more continuations and take longer.</small></label>}
    {engine && <label>Stockfish target Elo
      <input type="number" min={1320} max={3190} placeholder="Use skill setting" value={value.elo}
        onChange={event => update({ elo: event.target.value })}/>
    </label>}
    {value.type === 'stochastic-stockfish' && <label>Probability of using the engine move
      {number('probability', 0, 1, .01)}
      <small>Otherwise the agent picks a random compliant move.</small>
    </label>}
    {(engine || value.type === 'rollout-mcts') && <details><summary>Advanced search settings</summary>
      {value.type === 'rollout-mcts' ? <label>Rollout depth (plies){number('plies', 1, 256)}</label> : <>
        <label>Search budget (nodes per move){number('nodes', 1, 1000000)}</label>
        {!value.elo && <label>Stockfish skill{number('skill', 0, 20)}</label>}
      </>}
    </details>}
  </>;
}
