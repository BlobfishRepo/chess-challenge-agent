import { useEffect, useState } from 'react';
import { ChessBoard } from './ChessBoard';
import { PositionAnalysis } from './PositionAnalysis';
import { RewardMachineInspector } from './RewardMachineInspector';
import { SearchStats } from './SearchStats';
import { api } from './api';
import { destinationTiles, estimateColor, formatEstimate } from './moveValues';
import type { AgentDefinition, ChessCheckpoint, GameRecord, MoveValueReport } from './types';

export function label(value: string) {
  return value?.replaceAll('_', ' ').replace(/\b\w/g, char => char.toUpperCase());
}

export function GameViewer({ game, agents, checkpoints, natural, submittedGrammar, originalPrediction, parser, challengeId }: {
  game: GameRecord; agents: AgentDefinition[]; checkpoints: ChessCheckpoint[];
  natural?: string; submittedGrammar?: string;
  originalPrediction?: string; parser?: string;
  challengeId?: string | null;
}) {
  const [cursor, setCursor] = useState<number | null>(null);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [analysisPly, setAnalysisPly] = useState<number | null>(null);
  const [progressColor, setProgressColor] = useState<'white' | 'black'>('white');
  const [now, setNow] = useState(Date.now());
  const [square, setSquare] = useState('');
  const [showOverlay, setShowOverlay] = useState(false);
  const [showValues, setShowValues] = useState(false);
  const [valueResult, setValueResult] = useState<{ key: string; report?: MoveValueReport; error?: string }>();
  const live = game.status === 'running';
  const ply = cursor ?? game.moves.length;
  const move = game.moves[ply - 1];
  const fen = move?.fen_after ?? game.initial_fen;
  const positionKey = `${game.id}:${ply}`;
  const result = valueResult?.key === positionKey ? valueResult : undefined;
  const values = showValues ? result?.report : undefined;
  const visibleValues = values?.moves.filter(row => !square || row.move.startsWith(square)) ?? [];
  useEffect(() => {
    if (!showValues || analysisPly !== null) return;
    const controller = new AbortController();
    void api.moveValues(game.id, ply, controller.signal).then(report => {
      if (!controller.signal.aborted) setValueResult({ key: positionKey, report });
    }).catch(error => {
      if (!controller.signal.aborted) setValueResult({ key: positionKey, error: (error as Error).message });
    });
    return () => controller.abort();
  }, [showValues, analysisPly, game.id, ply, positionKey]);
  const currentFen = game.moves.at(-1)?.fen_after ?? game.initial_fen;
  const currentTurn = currentFen.split(' ')[1] === 'w' ? 'White' : 'Black';
  const elapsed = game.created_at
    ? Math.max(0, Math.floor(((game.completed_at ? Date.parse(game.completed_at) : now) - Date.parse(game.created_at)) / 1000))
    : null;
  const recorded = game.moves[ply]?.search;
  const title = (type: string) => agents.find(item => item.type === type)?.label ?? label(type.replaceAll('-', ' '));
  const overlay: Record<string, string> = {};
  if (showOverlay && square && recorded) {
    for (const excluded of recorded.excluded ?? []) {
      if (excluded.startsWith(square)) overlay[excluded.slice(2, 4)] = '#b14552';
    }
    for (const row of recorded.candidates) {
      if (row.move.startsWith(square)) overlay[row.move.slice(2, 4)] = row.value == null ? '#298477' : row.value < 0 ? '#ac693a' : '#2c78a8';
    }
    if (recorded.move.startsWith(square)) overlay[recorded.move.slice(2, 4)] = '#6446b4';
  }
  useEffect(() => {
    if (!live) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [live]);
  function seek(next: number | null) { setCursor(next); setSquare(''); }
  if (analysisPly !== null) return <PositionAnalysis game={game} ply={analysisPly} orientation={orientation}
    agents={agents} checkpoints={checkpoints} exit={() => setAnalysisPly(null)}/>;

  return <section className="viewer">
    <header className="viewer-header">
      <h2>{title(game.white_agent.type)} vs {title(game.black_agent.type)}</h2>
      <span className={`state ${live ? 'busy' : game.status === 'complete' ? 'good' : ''}`}>{live ? `${currentTurn} to move` : game.status}</span>
      <small>{game.ply_count} plies{elapsed === null ? '' : ` · ${elapsed}s elapsed`}{game.colors_swapped ? ' · colors swapped' : ''}</small>
    </header>
    <div className="viewer-grid">
      <section>
        <ChessBoard id="replay-board" fen={fen} orientation={orientation} lastMove={move?.uci}
          checkSquare={move?.check_square} onSquare={next => setSquare(current => current === next ? '' : next)}
          overlay={showValues ? undefined : overlay} valueTiles={values && destinationTiles(values.moves, square)}/>
        <div className="board-controls">
          <button onClick={() => seek(0)} aria-label="First position">⏮</button>
          <button onClick={() => seek(Math.max(0, ply - 1))} aria-label="Previous position">◀</button>
          <span>{ply} / {game.moves.length}</span>
          <button onClick={() => seek(Math.min(game.moves.length, ply + 1))} aria-label="Next position">▶</button>
          <button onClick={() => seek(null)}>{live ? 'Follow live' : 'Latest'}</button>
          <button onClick={() => setOrientation(value => value === 'white' ? 'black' : 'white')}>Flip</button>
          <button onClick={() => setAnalysisPly(ply)}>Analyze from here</button>
        </div>
        {recorded && <label className="check"><input type="checkbox" checked={showOverlay}
          disabled={showValues} onChange={event => setShowOverlay(event.target.checked)}/> Show recorded candidate destinations</label>}
        <label className="check"><input type="checkbox" checked={showValues}
          onChange={event => { setShowValues(event.target.checked); setSquare(''); setValueResult(undefined); }}/>
          Show estimated move values</label>
        {showValues && <>
          {!result && <p role="status">Estimating move values…</p>}
          {result?.error && <p className="state bad" role="alert">{result.error}</p>}
          {values && <div className="move-value-legend">
            <strong>One-ply estimates for {values.turn === 'white' ? 'White' : 'Black'}</strong>
            <div className="value-scale" aria-label="Red: unfavorable; yellow: even; green: favorable">
              <span>−1</span><span>0</span><span>+1</span>
            </div>
            <small>Frozen NNUE · × excluded by challenge · * exact outcome. Select an origin square to filter.</small>
            {square && <button onClick={() => setSquare('')}>Show all moves</button>}
          </div>}
        </>}
      </section>
      <aside className="game-panel">
        {values && <section className="move-value-list" aria-label="Estimated legal move values">
          <h2>{square ? `Moves from ${square}` : `Legal moves · ${values.moves.length}`}</h2>
          {visibleValues.length ? <ul>{visibleValues.map(row => <li key={row.move}>
            <button onClick={() => setSquare(row.move.slice(0, 2))}
              title={`${row.move}${row.compliant ? '' : ' · Excluded by challenge'}`}>
              <span>{row.san}</span>
              <span className={row.compliant ? '' : 'move-value-excluded'}
                style={{ backgroundColor: estimateColor(row.value) }}>
                {row.compliant ? '' : '× '}{formatEstimate(row.value)}{row.terminal ? '*' : ''}
              </span>
            </button>
          </li>)}</ul> : <p>{square ? 'No legal moves from this square.' : 'No playable moves at this position.'}</p>}
        </section>}
        {!live && <div className="result-card">
          <span>Final result</span><strong>{game.result ?? label(game.status)}</strong>
          <small>{label(game.termination_reason)}</small>
        </div>}
        {game.error && <p className="state bad">{game.error}</p>}
        {game.rejected_attempt && <p className="state bad">Rule violation · {game.rejected_attempt.san}</p>}
        <details className="challenge-card"><summary>Challenge and agents</summary>
          {challengeId && <p>Reference <code>{challengeId}</code></p>}
          {natural && <p>{natural}</p>}
          {originalPrediction && <details><summary>Original prediction{parser ? ` · ${parser}` : ''}</summary>
            <code>{originalPrediction}</code></details>}
          <p>Final grammar · {game.challenged_color ?? 'neither'} challenged</p>
          <code>{submittedGrammar ?? game.challenge}</code>
          {game.seed !== null && <p>Game seed · {game.seed}</p>}
          {[game.white_agent, game.black_agent].map((agent, index) => <div key={index}>
            <p><strong>{index === 0 ? 'White' : 'Black'}</strong> · {title(agent.type)}</p>
            {Object.keys(agent.parameters).length > 0 && <dl>{Object.entries(agent.parameters).map(([key, value]) =>
              <div key={key}><dt>{label(key)}</dt><dd>{String(value)}</dd></div>)}</dl>}
          </div>)}
        </details>
        <div className="moves"><div className="move-heading"><span>Move</span><span>White</span><span>Black</span></div>
          {Array.from({ length: Math.ceil(game.moves.length / 2) }, (_, index) => <div className="move-row" key={index}>
            <b>{index + 1}.</b>{game.moves.slice(index * 2, index * 2 + 2).map(item =>
              <button key={item.ply} className={item.ply === ply ? 'active' : ''} onClick={() => seek(item.ply)}>{item.san}</button>)}</div>)}
        </div>
        <details><summary>Search at this position</summary><SearchStats report={recorded} recorded square={square}/></details>
        {game.black_challenge_progress_by_ply && <label>Challenge progress for
          <select value={progressColor} onChange={event => setProgressColor(event.target.value as 'white' | 'black')}>
            <option value="white">White</option><option value="black">Black</option>
          </select></label>}
        <RewardMachineInspector game={progressColor === 'black' && game.black_challenge_progress_by_ply
          ? { ...game, challenge_progress_by_ply: game.black_challenge_progress_by_ply } : game} ply={ply}/>
      </aside>
    </div>
  </section>;
}
