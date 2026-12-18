import { useEffect, useMemo, useState } from 'react';
import { ChessBoard } from './ChessBoard';
import { RewardMachineInspector } from './RewardMachineInspector';
import { api } from './api';
import { destinationTiles, estimateColor, formatEstimate } from './moveValues';
import type { AgentDefinition, GameRecord, MoveEstimate, MoveValueReport } from './types';

export function label(value: string) { return value?.replaceAll('_', ' ').replace(/\b\w/g, char => char.toUpperCase()); }
type MoveFilter = { mode: 'origin' | 'destination'; square: string } | null;
const sessionMoveValues = new Map<string, MoveValueReport>();

function pieceColor(fen: string, square: string): 'white' | 'black' | null {
  const rank = fen.split(' ')[0].split('/')[8 - Number(square[1])]; let file = 0;
  for (const symbol of rank ?? '') {
    if (/\d/.test(symbol)) file += Number(symbol);
    else { if (file === square.charCodeAt(0) - 97) return symbol === symbol.toUpperCase() ? 'white' : 'black'; file += 1; }
  }
  return null;
}
function originTiles(moves: MoveEstimate[], destination: string) {
  return Object.fromEntries(moves.filter(row => row.move.slice(2, 4) === destination).map(row => [row.move.slice(0, 2), row]));
}
function editableTarget(target: EventTarget | null) {
  const element = target as HTMLElement | null;
  return Boolean(element?.isContentEditable || element?.closest('input, textarea, select, [contenteditable="true"]'));
}

export function GameViewer({ game, agents, natural, submittedGrammar, originalPrediction, parser, challengeId }: {
  game: GameRecord; agents: AgentDefinition[]; natural?: string; submittedGrammar?: string;
  originalPrediction?: string; parser?: string; challengeId?: string | null;
}) {
  const live = game.status === 'running';
  const [cursor, setCursor] = useState<number | null>(live ? null : 0);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [progressColor, setProgressColor] = useState<'white' | 'black'>('white');
  const [now, setNow] = useState(Date.now());
  const [filter, setFilter] = useState<MoveFilter>(null);
  const [showValues, setShowValues] = useState(true);
  const [valueResult, setValueResult] = useState<{ key: string; report?: MoveValueReport; error?: string }>();
  const ply = cursor ?? game.moves.length;
  const move = game.moves[ply - 1]; const fen = move?.fen_after ?? game.initial_fen;
  const positionKey = `${game.id}:${ply}`;
  const cachedReport = sessionMoveValues.get(positionKey);
  const result = cachedReport ? { report: cachedReport, error: undefined }
    : valueResult?.key === positionKey ? valueResult : undefined;
  const values = showValues ? result?.report : undefined;
  const visibleValues = values?.moves.filter(row => !filter || (filter.mode === 'origin'
    ? row.move.startsWith(filter.square) : row.move.slice(2, 4) === filter.square)) ?? [];
  const valueTiles = useMemo(() => !values ? undefined : filter?.mode === 'destination'
    ? originTiles(values.moves, filter.square) : destinationTiles(values.moves, filter?.square ?? ''), [values, filter]);

  useEffect(() => {
    if (!showValues || sessionMoveValues.has(positionKey)) return;
    const controller = new AbortController();
    void api.moveValues(game.id, ply, controller.signal).then(report => {
      sessionMoveValues.set(positionKey, report);
      if (!controller.signal.aborted) setValueResult({ key: positionKey, report });
    }).catch(error => { if (!controller.signal.aborted) setValueResult({ key: positionKey, error: (error as Error).message }); });
    return () => controller.abort();
  }, [showValues, game.id, ply, positionKey]);
  useEffect(() => {
    const navigate = (event: KeyboardEvent) => {
      if (editableTarget(event.target)) return; let next: number | null | undefined;
      if (event.key === 'ArrowLeft') next = Math.max(0, ply - 1);
      if (event.key === 'ArrowRight') next = Math.min(game.moves.length, ply + 1);
      if (event.key === 'ArrowUp' || event.key === 'Home') next = 0;
      if (event.key === 'ArrowDown' || event.key === 'End') next = live ? null : game.moves.length;
      if (next !== undefined) { event.preventDefault(); setCursor(next); setFilter(null); }
    };
    window.addEventListener('keydown', navigate); return () => window.removeEventListener('keydown', navigate);
  }, [game.moves.length, live, ply]);
  useEffect(() => { if (!live) return; const timer = window.setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, [live]);

  const currentFen = game.moves.at(-1)?.fen_after ?? game.initial_fen;
  const currentTurn = currentFen.split(' ')[1] === 'w' ? 'White' : 'Black';
  const elapsed = game.created_at ? Math.max(0, Math.floor(((game.completed_at ? Date.parse(game.completed_at) : now) - Date.parse(game.created_at)) / 1000)) : null;
  const title = (type: string) => agents.find(item => item.type === type)?.label ?? label(type.replaceAll('-', ' '));
  function seek(next: number | null) { setCursor(next); setFilter(null); }
  function selectSquare(square: string) {
    if (filter?.square === square) { setFilter(null); return; }
    const turn = fen.split(' ')[1] === 'w' ? 'white' : 'black';
    setFilter({ mode: pieceColor(fen, square) === turn ? 'origin' : 'destination', square });
  }
  const filterTitle = !filter ? `All legal moves · ${values?.moves.length ?? 0}` : `${filter.mode === 'origin' ? 'Moves from' : 'Moves to'} ${filter.square}`;

  return <section className="viewer">
    <header className="viewer-header compact-game-header">
      <strong>{title(game.white_agent.type)} vs {title(game.black_agent.type)}</strong>
      <span className={`state ${live ? 'busy' : game.status === 'complete' ? 'good' : ''}`}>{live ? `${currentTurn} to move` : game.result ?? game.status}</span>
      <small>{game.ply_count} plies{elapsed === null ? '' : ` · ${elapsed}s`}{game.colors_swapped ? ' · colors swapped' : ''}</small>
      {game.error && <span className="state bad">{game.error}</span>}
      {game.rejected_attempt && <span className="state bad">Rule violation · {game.rejected_attempt.san}</span>}
    </header>
    <div className="viewer-grid replay-analysis-grid">
      <section className="replay-board-column">
        <div className="replay-board-stage"><ChessBoard id="replay-board" fen={fen} orientation={orientation} lastMove={move?.uci}
          checkSquare={move?.check_square} onSquare={selectSquare} valueTiles={valueTiles}/></div>
        <div className="replay-board-footer">
          <div className="board-controls">
            <button onClick={() => seek(0)} aria-label="Starting position">|◀</button><button onClick={() => seek(Math.max(0, ply - 1))} aria-label="Previous position">◀</button>
            <span>{ply} / {game.moves.length}</span><button onClick={() => seek(Math.min(game.moves.length, ply + 1))} aria-label="Next position">▶</button>
            <button onClick={() => seek(null)}>{live ? 'Follow live' : 'Latest'}</button><button onClick={() => setOrientation(value => value === 'white' ? 'black' : 'white')}>Flip</button>
          </div>
          <div className="evaluation-status" role="status">
            <label className="check"><input type="checkbox" checked={showValues} onChange={event => { setShowValues(event.target.checked); setFilter(null); setValueResult(undefined); }}/>One-ply estimates</label>
            {showValues && !result && <small>Estimating move values…</small>}{result?.error && <small className="state bad">{result.error}</small>}
          </div>
          {showValues && <div className="move-value-legend"><div className="value-scale"><span>−1</span><span>0</span><span>+1</span></div>
            <small>Frozen NNUE · bold × = excluded by challenge · * = exact outcome</small></div>}
        </div>
      </section>
      <aside className="move-analysis-panel">
        <section className="move-value-list" aria-label="Estimated legal move values">
          <div className="panel-heading"><h2>{filterTitle}</h2>{filter && <button onClick={() => setFilter(null)}>Clear filter</button>}</div>
          {filter && <p className="filter-note">Filtering by {filter.mode}. Board labels show {filter.mode === 'destination' ? 'possible origins' : 'destinations'}.</p>}
          {values ? visibleValues.length ? <ul tabIndex={0}>{visibleValues.map(row => <li key={row.move}><button
            className={row.compliant ? '' : 'challenge-excluded-move'} onClick={() => setFilter({ mode: 'origin', square: row.move.slice(0, 2) })}
            title={`${row.move}${row.compliant ? ' · chess-legal and challenge-compliant' : ' · chess-legal, excluded by challenge'}`}>
            <span><code>{row.move}</code> · {row.san}{!row.compliant && <b> Excluded</b>}</span><span style={{ backgroundColor: estimateColor(row.value) }}>{row.compliant ? '' : '× '}{formatEstimate(row.value)}{row.terminal ? '*' : ''}</span>
          </button></li>)}</ul> : <p>No legal moves match this filter.</p> : <p>{showValues ? 'Move estimates are loading.' : 'Enable one-ply estimates to inspect legal moves.'}</p>}
        </section>
        <section className="history-panel"><h2>Move history</h2><div className="moves" tabIndex={0} aria-label="Move history">
          <div className="move-heading"><span>Move</span><span>White</span><span>Black</span></div>
          {Array.from({ length: Math.ceil(game.moves.length / 2) }, (_, index) => <div className="move-row" key={index}><b>{index + 1}.</b>
            {game.moves.slice(index * 2, index * 2 + 2).map(item => <button key={item.ply} className={item.ply === ply ? 'active' : ''} onClick={() => seek(item.ply)}>{item.san}</button>)}</div>)}</div>
        </section>
      </aside>
      <aside className="reward-analysis-panel">
        {game.black_challenge_progress_by_ply && <label className="progress-color">Challenge progress for <select value={progressColor} onChange={event => setProgressColor(event.target.value as 'white' | 'black')}><option value="white">White</option><option value="black">Black</option></select></label>}
        <RewardMachineInspector game={progressColor === 'black' && game.black_challenge_progress_by_ply ? { ...game, challenge_progress_by_ply: game.black_challenge_progress_by_ply } : game} ply={ply}/>
        <details className="challenge-card"><summary>Challenge, agents, and game metadata</summary><div className="challenge-card-content">
          {challengeId && <p>Reference <code>{challengeId}</code></p>}{natural && <p>{natural}</p>}
          {originalPrediction && <details><summary>Original prediction{parser ? ` · ${parser}` : ''}</summary><code>{originalPrediction}</code></details>}
          <p>Final grammar · {game.challenged_color ?? 'neither'} challenged</p><code>{submittedGrammar ?? game.challenge}</code>{game.seed !== null && <p>Game seed · {game.seed}</p>}
        </div></details>
      </aside>
    </div>
  </section>;
}
