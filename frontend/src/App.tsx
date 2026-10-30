import { FormEvent, useEffect, useMemo, useState } from 'react';
import { api } from './api';
import { GameViewer, label } from './GameViewer';
import type { AgentDefinition, Batch, GameRecord } from './types';

const DEFAULT_CHALLENGE = 'CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))';

export default function App() {
  const [agents, setAgents] = useState<AgentDefinition[]>([]);
  const [batches, setBatches] = useState<Batch[]>([]);
  const [selected, setSelected] = useState<Batch | null>(null);
  const [game, setGame] = useState<GameRecord | null>(null);
  const [challenge, setChallenge] = useState(DEFAULT_CHALLENGE);
  const [challengedColor, setChallengedColor] = useState<'white' | 'black'>('white');
  const [whiteAgent, setWhiteAgent] = useState('random'); const [blackAgent, setBlackAgent] = useState('random');
  const [gameCount, setGameCount] = useState(8); const [maxPlies, setMaxPlies] = useState(500); const [seed, setSeed] = useState('');
  const [validity, setValidity] = useState<{valid: boolean; message: string} | null>(null);
  const [error, setError] = useState(''); const [loading, setLoading] = useState(false);
  const refresh = async (preferredBatchId?: string) => {
    const list = await api.batches();
    setBatches(list);
    setSelected((current) => {
      const batchId = preferredBatchId ?? current?.id;
      return batchId ? list.find((item) => item.id === batchId) ?? current : current;
    });
  };
  useEffect(() => { Promise.all([api.agents(), api.batches()]).then(([a, b]) => { setAgents(a); setBatches(b); }).catch((e) => setError(e.message)); }, []);
  useEffect(() => {
    if (challengedColor === 'white' && blackAgent === 'ppo') setBlackAgent('random');
    if (challengedColor === 'black' && whiteAgent === 'ppo') setWhiteAgent('random');
  }, [challengedColor, whiteAgent, blackAgent]);
  useEffect(() => { if (!selected || !['queued', 'running', 'cancelling'].includes(selected.status)) return; const timer = window.setInterval(() => void refresh(), 750); return () => window.clearInterval(timer); }, [selected]);
  const validate = async () => { const result = await api.validateChallenge(challenge); setValidity({ valid: result.valid, message: result.valid ? `${result.rule_count} rule${result.rule_count === 1 ? '' : 's'} ready` : result.error ?? 'Invalid challenge' }); return result.valid; };
  const submit = async (event: FormEvent) => { event.preventDefault(); setError(''); if (!(await validate())) return; setLoading(true); try { const batch = await api.createBatch({ challenge, challenged_color: challengedColor, white_agent: {type: whiteAgent, parameters: {}}, black_agent: {type: blackAgent, parameters: {}}, game_count: gameCount, max_plies: maxPlies, seed: seed === '' ? null : Number(seed) }); setSelected(batch); await refresh(batch.id); } catch (e) { setError((e as Error).message); } finally { setLoading(false); } };
  const stats = useMemo(() => aggregate(selected?.games ?? []), [selected]);
  if (game) return <GameViewer game={game} onBack={() => setGame(null)} />;
  return <main className="page"><header className="masthead"><div className="brand-mark">♞</div><div><span className="eyebrow">Rutgers · Chess Challenges</span><h1>Constraint Game Lab</h1></div><div className="status-dot"><i /> Local workspace</div></header>
    <section className="hero"><div><span className="eyebrow">Batch generation studio</span><h2>Test the rule.<br/><em>Watch the game bend.</em></h2><p>Generate reproducible games where either player can trigger a formal challenge violation. Replay every line and explore alternatives safely.</p></div><div className="hero-stat"><strong>{batches.reduce((sum, batch) => sum + batch.games.length, 0)}</strong><span>games archived locally</span></div></section>
    <div className="dashboard-grid"><form className="config card" onSubmit={submit}><div className="section-title"><span>01</span><div><h3>Configure batch</h3><p>Formal DSL only · natural language coming later</p></div></div><label>Challenge DSL<textarea value={challenge} onChange={(e) => { setChallenge(e.target.value); setValidity(null); }} rows={4}/></label><div className="inline"><button type="button" className="ghost" onClick={() => void validate()}>Validate challenge</button>{validity && <span className={validity.valid ? 'success' : 'error'}>{validity.valid ? '✓' : '×'} {validity.message}</span>}</div><div className="two-col"><label>White agent<select value={whiteAgent} onChange={(e) => setWhiteAgent(e.target.value)}>{agents.map((a) => <option value={a.type} key={a.type}>{a.label}</option>)}</select></label><label>Black agent<select value={blackAgent} onChange={(e) => setBlackAgent(e.target.value)}>{agents.map((a) => <option value={a.type} key={a.type}>{a.label}</option>)}</select></label></div><label>Challenged color<div className="segmented"><button type="button" className={challengedColor === 'white' ? 'active' : ''} onClick={() => setChallengedColor('white')}>White</button><button type="button" className={challengedColor === 'black' ? 'active' : ''} onClick={() => setChallengedColor('black')}>Black</button></div></label><div className="three-col"><label>Games<input type="number" min="1" max="100" value={gameCount} onChange={(e) => setGameCount(Number(e.target.value))}/></label><label>Max plies<input type="number" min="1" max="5000" value={maxPlies} onChange={(e) => setMaxPlies(Number(e.target.value))}/></label><label>Seed <small>optional</small><input type="number" value={seed} placeholder="Random" onChange={(e) => setSeed(e.target.value)}/></label></div>{error && <p className="error">{error}</p>}<button className="primary" disabled={loading}>{loading ? 'Starting…' : 'Generate games →'}</button></form>
      <section className="workspace card"><div className="section-title"><span>02</span><div><h3>{selected ? 'Batch progress' : 'Select a batch'}</h3><p>{selected ? selected.id : 'Saved runs appear below'}</p></div>{selected && <span className={`pill ${selected.status}`}>{selected.status}</span>}</div>{selected ? <><div className="progress"><div style={{width: `${selected.completed_games / selected.game_count * 100}%`}}/><span>{selected.completed_games} / {selected.game_count} games</span></div><div className="stat-grid"><Stat value={stats.white} label="White wins"/><Stat value={stats.black} label="Black wins"/><Stat value={stats.draws} label="Draws"/><Stat value={stats.violations} label="Violations"/><Stat value={stats.incomplete} label="Incomplete / errors"/></div>{['queued','running','cancelling'].includes(selected.status) && <button className="danger ghost" onClick={() => void api.cancelBatch(selected.id).then(setSelected)}>Cancel batch</button>}<GameTable games={selected.games} open={setGame}/></> : <div className="empty"><span>♙</span><h3>No batch selected</h3><p>Configure a new run or reopen one from the archive.</p></div>}</section></div>
    <section className="archive"><div className="section-title"><span>03</span><div><h3>Batch archive</h3><p>JSON records saved on this machine</p></div><button className="ghost" onClick={() => void refresh()}>↻ Refresh</button></div>{batches.length ? <div className="batch-list">{batches.map((batch) => <button key={batch.id} className={selected?.id === batch.id ? 'selected' : ''} onClick={() => setSelected(batch)}><span className="batch-icon">{batch.status === 'complete' ? '✓' : '…'}</span><span><strong>{new Date(batch.created_at).toLocaleString()}</strong><small>{batch.game_count} games · {batch.challenged_color} challenged</small></span><code>{batch.id.slice(0, 8)}</code></button>)}</div> : <div className="empty slim">No saved batches yet.</div>}</section>
  </main>;
}
function Stat({value,label: text}:{value:number;label:string}) { return <div><strong>{value}</strong><span>{text}</span></div>; }
function GameTable({games,open}:{games:GameRecord[];open:(g:GameRecord)=>void}) { return <div className="game-table"><div className="table-row heading"><span>#</span><span>Result</span><span>Termination</span><span>Plies</span><span/></div>{games.length ? games.map((g,i) => <div className="table-row" key={g.id}><span>{i+1}</span><strong>{g.result ?? '—'}</strong><span>{label(g.termination_reason)}</span><span>{g.ply_count}</span><button onClick={() => open(g)}>Replay →</button></div>) : <div className="empty slim">Games will appear as they finish.</div>}</div>; }
function aggregate(games:GameRecord[]) { return games.reduce((a,g) => { if(g.winner==='white')a.white++; else if(g.winner==='black')a.black++; else if(g.result==='1/2-1/2')a.draws++; if(g.termination_reason==='challenge_violation')a.violations++; if(['incomplete','error'].includes(g.status))a.incomplete++; return a; }, {white:0,black:0,draws:0,violations:0,incomplete:0}); }
