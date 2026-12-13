import { useEffect, useRef, useState } from 'react';
import { AgentSettings, agentConfig, agentDefaults } from './AgentSettings';
import { api } from './api';
import { ChessBoard } from './ChessBoard';
import { RewardMachineInspector } from './RewardMachineInspector';
import { SearchStats } from './SearchStats';
import type { AgentDefinition, AnalysisJob, AnalysisPosition, ChessCheckpoint, GameRecord } from './types';

const pending = (status?: string) => ['queued', 'running', 'cancelling'].includes(status ?? '');

export function PositionAnalysis({ game, ply, orientation, agents, checkpoints, exit }: {
  game: GameRecord; ply: number; orientation: 'white' | 'black'; agents: AgentDefinition[];
  checkpoints: ChessCheckpoint[]; exit: () => void;
}) {
  const [branch, setBranch] = useState<string[]>([]);
  const [position, setPosition] = useState<AnalysisPosition>();
  const [trail, setTrail] = useState<AnalysisPosition[]>([]);
  const [job, setJob] = useState<AnalysisJob>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [square, setSquare] = useState('');
  const [showOverlay, setShowOverlay] = useState(true);
  const [progressColor, setProgressColor] = useState<'white' | 'black'>('white');
  const [settings, setSettings] = useState({
    ...agentDefaults(), type: checkpoints.some(item => item.available) ? 'mcts-checkpoint' : 'rollout-mcts',
  });
  const jobRef = useRef<AnalysisJob | undefined>(undefined);
  const alive = useRef(false);
  const blocked = busy || pending(job?.status);
  const reportError = (reason: unknown) => setError((reason as Error).message);

  useEffect(() => {
    alive.current = true;
    void api.position(game.id, ply, []).then(result => {
      if (alive.current) { setPosition(result); setTrail([result]); }
    }).catch(reportError);
    return () => {
      alive.current = false;
      const last = jobRef.current;
      if (last && pending(last.status)) void api.cancelAnalysis(last.id).catch(() => {});
    };
  }, [game.id, ply]);
  useEffect(() => {
    if (!job || !pending(job.status)) return;
    const timer = window.setTimeout(() => void api.analysisJob(job.id).then(next => {
      if (alive.current) { jobRef.current = next; setJob(next); }
    }).catch(reason => { reportError(reason); setJob(undefined); }), 350);
    return () => clearTimeout(timer);
  }, [job]);

  async function change(next: string[]) {
    if (blocked) return false;
    setBusy(true);
    setError('');
    try {
      const state = await api.position(game.id, ply, next);
      setBranch(next); setPosition(state); setJob(undefined); setSquare('');
      setTrail(current => [...current.slice(0, next.length), state]);
      return true;
    } catch (reason) { reportError(reason); return false; } finally { setBusy(false); }
  }
  async function evaluate() {
    setBusy(true);
    setError('');
    try {
      const next = await api.startAnalysis(game.id, ply, branch, agentConfig(settings, checkpoints));
      if (alive.current) { setJob(next); jobRef.current = next; }
      else if (pending(next.status)) await api.cancelAnalysis(next.id);
    } catch (reason) { reportError(reason); } finally { setBusy(false); }
  }
  const overlay: Record<string, string> = {};
  const recordedProgress = progressColor === 'black' ? game.black_challenge_progress_by_ply : game.challenge_progress_by_ply;
  const progress = recordedProgress?.slice(0, ply) ?? [];
  trail.forEach((step, index) => {
    progress[ply + index] = progressColor === 'black' && step.black_progress ? step.black_progress : step.progress;
  });
  if (showOverlay && square && position) {
    for (const move of position.compliant.filter(move => move.startsWith(square))) overlay[move.slice(2, 4)] = '#298477';
    for (const move of position.excluded.filter(move => move.startsWith(square))) overlay[move.slice(2, 4)] = '#b14552';
    for (const row of job?.result?.candidates ?? []) {
      if (row.move.startsWith(square) && row.value != null) {
        overlay[row.move.slice(2, 4)] = row.value < 0 ? '#ac693a' : '#2c78a8';
      }
    }
    const best = job?.result?.move;
    if (best?.startsWith(square)) overlay[best.slice(2, 4)] = '#6446b4';
  }

  return <section className="analysis-workspace">
    <div className="viewer-header"><h2>Analysis · position {ply}</h2><button onClick={exit}>Back to replay</button></div>
    {error && <p className="state bad" role="alert">{error}</p>}
    {position && <div className="viewer-grid">
      <section>
        <ChessBoard id="analysis-board" fen={position.fen} orientation={orientation} analysis overlay={overlay}
          onSquare={setSquare} onMove={blocked || position.terminal ? undefined : move => change([...branch, move])}/>
        <div className="board-controls">
          <button disabled={blocked || !branch.length} onClick={() => void change(branch.slice(0, -1))}>Undo</button>
          <button disabled={blocked || !branch.length} onClick={() => void change([])}>Reset</button>
          <label className="check"><input type="checkbox" checked={showOverlay}
            onChange={event => setShowOverlay(event.target.checked)}/> Destination overlay</label>
        </div>
        <p>{position.terminal ? 'Terminal position' : `${position.turn} to move · ${position.legal.length} legal · ${position.compliant.length} compliant`}</p>
        <p>Variation · {branch.join(' ') || 'Start position'}</p>
        {square && <div>{position.compliant.filter(move => move.startsWith(square)).map(move =>
          <button key={move} disabled={blocked} onClick={() => void change([...branch, move])}>{move}</button>)}</div>}
        {position.excluded.length > 0 && <p className="state bad">Excluded by challenge · {position.excluded.join(', ')}</p>}
        {showOverlay && <small>Select a square. Teal is compliant, red is excluded, blue is nonnegative, orange is negative, and purple is recommended.</small>}
      </section>
      <aside className="game-panel">
        <form onSubmit={event => { event.preventDefault(); void evaluate(); }}>
          <fieldset disabled={blocked}><legend>Analysis agent</legend>
            <AgentSettings value={settings} update={patch => setSettings(current => ({ ...current, ...patch }))}
              agents={agents} checkpoints={checkpoints}/>
            <button className="run-button" disabled={position.terminal}>Evaluate position</button>
          </fieldset>
        </form>
        {job && <p className={`state ${pending(job.status) ? 'busy' : job.status === 'error' ? 'bad' : ''}`} role="status">{job.status}</p>}
        {job && pending(job.status) && <button disabled={job.status === 'cancelling'}
          onClick={() => void api.cancelAnalysis(job.id).then(next => { jobRef.current = next; setJob(next); }).catch(reportError)}>Cancel analysis</button>}
        {job?.error && <p role="alert">{job.error}</p>}
        <SearchStats report={job?.result} square={square}/>
        {position.black_progress && <label>Challenge progress for<select value={progressColor}
          onChange={event => setProgressColor(event.target.value as 'white' | 'black')}>
          <option value="white">White</option><option value="black">Black</option></select></label>}
        <RewardMachineInspector game={{ ...game, challenge_progress_by_ply: progress }} ply={ply + branch.length}/>
      </aside>
    </div>}
    {!position && !error && <p role="status">Reconstructing position…</p>}
  </section>;
}
