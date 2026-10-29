import { useEffect, useMemo, useState } from 'react';
import { ChessBoard } from './ChessBoard';
import { api } from './api';
import { RewardMachineInspector } from './RewardMachineInspector';
import type { GameRecord } from './types';

type Variation = { fen: string; san?: string; uci?: string };

export function GameViewer({ game, onBack }: { game: GameRecord; onBack: () => void }) {
  const [ply, setPly] = useState(game.moves.length);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [analysis, setAnalysis] = useState<Variation[] | null>(null);
  const [analysisError, setAnalysisError] = useState('');
  const position = ply === 0 ? game.initial_fen : game.moves[ply - 1].fen_after;
  const shownFen = analysis?.at(-1)?.fen ?? position;
  const currentMove = ply ? game.moves[ply - 1] : null;
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if (event.key === 'ArrowLeft') setPly((value) => Math.max(0, value - 1));
      if (event.key === 'ArrowRight') setPly((value) => Math.min(game.moves.length, value + 1));
      if (event.key === 'Home') setPly(0);
      if (event.key === 'End') setPly(game.moves.length);
    };
    window.addEventListener('keydown', keys); return () => window.removeEventListener('keydown', keys);
  }, [game.moves.length]);
  useEffect(() => setAnalysis(null), [ply]);
  const pairs = useMemo(() => Array.from({ length: Math.ceil(game.moves.length / 2) }, (_, index) => game.moves.slice(index * 2, index * 2 + 2)), [game.moves]);
  const makeAnalysisMove = async (uci: string) => {
    try {
      const result = await api.analysisMove(shownFen, uci);
      setAnalysis((value) => [...(value ?? [{ fen: position }]), { fen: result.fen, san: result.san, uci }]);
      setAnalysisError(''); return true;
    } catch (error) { setAnalysisError((error as Error).message); return false; }
  };
  return <main className="viewer page">
    <header className="viewer-header"><button className="ghost" onClick={onBack}>← Batches</button><div><span className="eyebrow">Game replay</span><h1>{game.white_agent.type} <span>vs</span> {game.black_agent.type}</h1></div><button className="ghost" onClick={() => setOrientation((value) => value === 'white' ? 'black' : 'white')}>⇅ Flip board</button></header>
    <section className="viewer-grid">
      <div>
        <ChessBoard id="replay-board" fen={shownFen} orientation={orientation} lastMove={analysis ? analysis.at(-1)?.uci : currentMove?.uci} checkSquare={!analysis ? currentMove?.check_square : null} analysis={Boolean(analysis)} onMove={analysis ? makeAnalysisMove : undefined} />
        <div className="board-controls">
          {!analysis ? <><button onClick={() => setPly(0)}>⏮</button><button onClick={() => setPly((v) => Math.max(0, v - 1))}>◀</button><span>Position {ply} / {game.moves.length}</span><button onClick={() => setPly((v) => Math.min(game.moves.length, v + 1))}>▶</button><button onClick={() => setPly(game.moves.length)}>⏭</button><button className="accent" onClick={() => setAnalysis([{ fen: position }])}>Analyze from here</button></> : <><button onClick={() => setAnalysis((v) => v && v.length > 1 ? v.slice(0, -1) : v)}>Undo variation</button><button onClick={() => setAnalysis([{ fen: position }])}>Reset</button><button className="accent" onClick={() => setAnalysis(null)}>Exit analysis</button></>}
        </div>
        {analysis && <p className="analysis-note">Speculative analysis · drag a piece to try a legal move · evaluation unavailable</p>}
        {analysisError && <p className="error">{analysisError}</p>}
      </div>
      <aside className="game-panel">
        <div className="result-card"><span className="eyebrow">Final result</span><strong>{game.result ?? 'Incomplete'}</strong><p>{label(game.termination_reason)} · {game.ply_count} plies</p></div>
        <div className="challenge-card"><span className="eyebrow">{game.challenged_color} challenge</span><code>{game.challenge}</code></div>
        <div className="moves"><div className="move-heading"><span>Move</span><span>White</span><span>Black</span></div>{pairs.map((pair, index) => <div className="move-row" key={index}><b>{index + 1}.</b>{pair.map((move) => <button key={move.ply} className={move.ply === ply ? 'active' : ''} onClick={() => setPly(move.ply)}>{move.san}</button>)}</div>)}</div>
        {game.rejected_attempt && <div className="violation"><strong>Rejected attempt: {game.rejected_attempt.san}</strong><span>{game.violated_rules.length} rule{game.violated_rules.length === 1 ? '' : 's'} violated</span></div>}
        <RewardMachineInspector game={game} ply={ply} />
      </aside>
    </section>
  </main>;
}

export function label(value: string) { return value?.replaceAll('_', ' ').replace(/\b\w/g, (char) => char.toUpperCase()); }
