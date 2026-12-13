import { FormEvent, useEffect, useState } from 'react';
import { App as DatasetViewer } from '../../dataset_viewer/frontend/src/App';
import { api } from './api';
import { GameViewer } from './GameViewer';
import type { AgentDefinition, Batch, ChessCheckpoint, GameRecord, NLPCheckpoint } from './types';

const DEFAULT_CHALLENGE = 'CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))';

function GameplayApp() {
  const [agents, setAgents] = useState<AgentDefinition[]>([]), [batches, setBatches] = useState<Batch[]>([]);
  const [chessCps, setChessCps] = useState<ChessCheckpoint[]>([]), [nlpCps, setNlpCps] = useState<NLPCheckpoint[]>([]);
  const [chessCp, setChessCp] = useState(''), [nlpCp, setNlpCp] = useState('');
  const [natural, setNatural] = useState(''), [challenge, setChallenge] = useState(DEFAULT_CHALLENGE);
  const [white, setWhite] = useState('random'), [black, setBlack] = useState('random');
  const [color, setColor] = useState<'white'|'black'>('white'), [selected, setSelected] = useState<Batch|null>(null);
  const [game, setGame] = useState<GameRecord|null>(null), [message, setMessage] = useState(''), [busy, setBusy] = useState(false);

  useEffect(() => { Promise.all([api.agents(), api.batches(), api.chessCheckpoints(), api.nlpCheckpoints()]).then(([a,b,c,n]) => {
    setAgents(a); setBatches(b); setChessCps(c); setChessCp(c[0]?.id ?? ''); setNlpCps(n);
    setNlpCp(n.find(item => item.recommended)?.checkpoint_id ?? n[0]?.checkpoint_id ?? '');
  }).catch(error => setMessage(error.message)); }, []);
  useEffect(() => { if (!selected || !['queued','running'].includes(selected.status)) return;
    const timer = window.setInterval(() => void api.batch(selected.id).then(setSelected), 750); return () => clearInterval(timer); }, [selected]);

  async function translate() { setBusy(true); setMessage(''); try { const result = await api.translate(nlpCp, natural);
    if (!result.grammar_valid) throw new Error(result.validation_error ?? 'Invalid generated grammar');
    setChallenge(result.predicted_grammar); setMessage('Constrained parser produced valid grammar.');
  } catch (error) { setMessage((error as Error).message); } finally { setBusy(false); } }
  const parameters = (type:string) => { const cp=chessCps.find(item=>item.id===chessCp); return type==='mcts-checkpoint'&&cp ? {checkpoint:cp.path,nnue:cp.nnue,device:'cpu',simulations:64}:{}; };
  async function submit(event:FormEvent) { event.preventDefault(); setBusy(true); setMessage(''); try {
    const valid=await api.validateChallenge(challenge); if(!valid.valid) throw new Error(valid.error);
    const batch=await api.createBatch({challenge,challenged_color:color,white_agent:{type:white,parameters:parameters(white)},black_agent:{type:black,parameters:parameters(black)},game_count:1,max_plies:500,seed:2026});
    setSelected(batch); setBatches(await api.batches());
  } catch(error){setMessage((error as Error).message)} finally{setBusy(false)} }
  if(game) return <GameViewer game={game} onBack={()=>setGame(null)}/>;
  const usesMcts=white==='mcts-checkpoint'||black==='mcts-checkpoint', selectedCp=chessCps.find(item=>item.id===chessCp);
  return <main className="page"><header className="masthead"><div className="brand-mark">♞</div><div><span className="eyebrow">Rutgers · Chess Challenges</span><h1>Constraint Game Lab</h1></div></header>
    <div className="dashboard-grid"><form className="config card" onSubmit={submit}><h2>Challenge pipeline</h2><label>Natural language<textarea value={natural} onChange={e=>setNatural(e.target.value)} rows={3}/></label><label>Parser checkpoint<select value={nlpCp} onChange={e=>setNlpCp(e.target.value)}><option value="">No parser checkpoint found</option>{nlpCps.map(cp=><option key={cp.checkpoint_id} value={cp.checkpoint_id}>{cp.display_name}</option>)}</select></label><button type="button" className="ghost" disabled={busy||!nlpCp||!natural} onClick={()=>void translate()}>Translate with constrained decoding</button><label>Compiled grammar<textarea value={challenge} onChange={e=>setChallenge(e.target.value)} rows={4}/></label><div className="two-col"><label>White agent<select value={white} onChange={e=>setWhite(e.target.value)}>{agents.map(a=><option key={a.type} value={a.type}>{a.label}</option>)}</select></label><label>Black agent<select value={black} onChange={e=>setBlack(e.target.value)}>{agents.map(a=><option key={a.type} value={a.type}>{a.label}</option>)}</select></label></div>{usesMcts&&<label>Chess checkpoint<select value={chessCp} onChange={e=>setChessCp(e.target.value)}>{chessCps.map(cp=><option key={cp.id} value={cp.id}>{cp.name}{cp.available?'':' (helper missing)'}</option>)}</select><small>{selectedCp?.blocker}</small></label>}<label>Challenged color<select value={color} onChange={e=>setColor(e.target.value as 'white'|'black')}><option value="white">White</option><option value="black">Black</option></select></label>{message&&<p>{message}</p>}<button className="primary" disabled={busy}>Run challenge</button></form>
      <section className="workspace card"><h2>Runs</h2>{selected&&<><p><strong>{selected.status}</strong> · {selected.completed_games}/{selected.game_count}</p>{selected.games.map(item=><button className="ghost" key={item.id} onClick={()=>setGame(item)}>Replay {item.result??item.status}</button>)}</>}<div className="batch-list">{batches.map(item=><button key={item.id} onClick={()=>setSelected(item)}>{new Date(item.created_at).toLocaleString()} · {item.status}</button>)}</div></section></div></main>;
}

export default function App(){const[view,setView]=useState<'play'|'data'>('play');return <><nav className="app-switcher"><button className={view==='play'?'active':''} onClick={()=>setView('play')}>Gameplay</button><button className={view==='data'?'active':''} onClick={()=>setView('data')}>Dataset &amp; NLP</button></nav>{view==='play'?<GameplayApp/>:<DatasetViewer/>}</>}
