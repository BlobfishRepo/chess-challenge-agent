import { useEffect, useState } from 'react';
import { App as DatasetViewer } from '../../dataset_viewer/frontend/src/App';
import viewer from '../../dataset_viewer/frontend/src/styles.css?raw';
import enhancements from '../../dataset_viewer/frontend/src/viewer-improvements.css?raw';
import responsive from '../../dataset_viewer/frontend/src/reward-responsive.css?raw';
import { api } from './api';
import { ChallengeEditor } from './ChallengeEditor';
import { AgentSettings, agentConfig, agentDefaults as player } from './AgentSettings';
import { GameViewer } from './GameViewer';
import { GameplayChallengeBrowser } from './GameplayChallengeBrowser';
import type { AgentDefinition, Batch, ChessCheckpoint, NLPCheckpoint } from './types';

const tabs = ['Gameplay', 'Runs', 'Dataset & NLP'] as const;
const viewerCSS = [viewer, enhancements, responsive].join('\n')
  .replaceAll(':root', ':scope').replace(/\bbody\s*\{/g, ':scope{');
const active = (status: string) => ['queued', 'running', 'cancelling'].includes(status);

export default function App() {
  const [tab, setTab] = useState<typeof tabs[number]>('Gameplay');
  const [agents, setAgents] = useState<AgentDefinition[]>([]);
  const [chess, setChess] = useState<ChessCheckpoint[]>([]);
  const [parsers, setParsers] = useState<NLPCheckpoint[]>([]);
  const [parser, setParser] = useState('');
  const [players, setPlayers] = useState([player(true), player(false)]);
  const [natural, setNatural] = useState('You may not capture any pieces.');
  const [challengeId, setChallengeId] = useState<string | null>(null);
  const [browserOpen, setBrowserOpen] = useState(false);
  const [grammar, setGrammar] = useState('CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))');
  const [prediction, setPrediction] = useState('');
  const [referenceGrammar, setReferenceGrammar] = useState<{ id: string; grammar: string } | null>(null);
  const [editorRevision, setEditorRevision] = useState(0);
  const [translationSource, setTranslationSource] = useState<{ text: string; parser: string }>();
  const [status, setStatus] = useState('');
  const [operation, setOperation] = useState<'translating' | 'submitting' | null>(null);
  const busy = operation !== null;
  const [runs, setRuns] = useState<Batch[]>([]);
  const [selected, setSelected] = useState('');
  const [count, setCount] = useState(4);
  const [parallelGames, setParallelGames] = useState(2);
  const [maxPlies, setMaxPlies] = useState(100);
  const [seed, setSeed] = useState('');
  const [alternate, setAlternate] = useState(false);
  const [valid, setValid] = useState<boolean | null>(null);
  const run = runs.find(item => item.id === selected) ?? runs[0];
  const runId = run?.id;
  const runActive = !!run && active(run.status);
  const [gameId, setGameId] = useState('');
  const liveGames = run?.live_games ?? (run?.live_game ? [run.live_game] : []);
  const game = run?.games.find(item => item.id === gameId)
    ?? liveGames.find(item => item.id === gameId) ?? liveGames[0] ?? run?.games.at(-1);
  const firstAgentWins = run?.games.filter(item =>
    item.winner === (item.colors_swapped ? 'black' : 'white')).length ?? 0;
  const firstAgentLosses = run?.games.filter(item =>
    item.winner === (item.colors_swapped ? 'white' : 'black')).length ?? 0;

  function report(error: unknown) { setValid(false); setStatus((error as Error).message); }
  useEffect(() => {
    void api.agents().then(items => {
      setAgents(items);
      if (items.some(item => item.type === 'stockfish')) {
        setPlayers(current => [current[0], { ...current[1], type: 'stockfish' }]);
      }
    }).catch(report);
    void api.nlpCheckpoints().then(items => {
      setParsers(items);
      setParser(items.find(item => item.checkpoint_id === 'corrective-qwen-checkpoint-003')?.checkpoint_id
        ?? items.find(item => item.recommended)?.checkpoint_id ?? '');
    }).catch(report);
    void api.chessCheckpoints().then(items => {
      setChess(items);
      const final = items.find(item => item.id === 'final-core-20261207' && item.available);
      if (final) setPlayers(current => [
        { ...current[0], type: 'mcts-checkpoint', checkpoint: final.id },
        { ...current[1], checkpoint: final.id },
      ]);
    }).catch(report);
  }, []);
  useEffect(() => {
    if (tab !== 'Runs') return;
    let current = true;
    void api.batches().then(items => { if (current) setRuns(items); }).catch(report);
    return () => { current = false; };
  }, [tab]);
  useEffect(() => {
    if (tab !== 'Runs' || !runId || !runActive) return;
    let current = true;
    let timer: number;
    async function refresh(id: string) {
      try {
        const batch = await api.batch(id);
        if (current) setRuns(items => items.map(item => item.id === batch.id ? batch : item));
      } catch (error) {
        if (current) report(error);
      } finally {
        if (current) timer = window.setTimeout(() => void refresh(id), 650);
      }
    }
    void refresh(runId);
    return () => { current = false; clearTimeout(timer); };
  }, [tab, runId, runActive]);

  async function validate() {
    const result = await api.validateChallenge(grammar);
    if (!result.valid) throw new Error(result.error ?? 'Invalid grammar');
    setValid(true);
    setStatus(`Compiled ${result.rule_count} rule(s).`);
  }
  async function translate() {
    setOperation('translating');
    setStatus('');
    try {
      const result = await api.translate(parser, natural);
      if (!result.grammar_valid) throw new Error(result.validation_error ?? 'Parser returned invalid grammar.');
      setPrediction(result.predicted_grammar);
      setReferenceGrammar(null);
      setEditorRevision(revision => revision + 1);
      setTranslationSource({ text: natural, parser });
      setGrammar(result.predicted_grammar);
      setValid(true);
      setStatus('Prediction compiled successfully.');
    } catch (error) { report(error); } finally { setOperation(null); }
  }
  function selectRun(id: string) {
    setSelected(id);
    setGameId('');
  }
  async function submit() {
    if (busy) return;
    setOperation('submitting');
    try {
      await validate();
      const [white, black] = players;
      const assignment = white.challenged ? (black.challenged ? 'both' : 'white')
        : (black.challenged ? 'black' : 'neither');
      const batch = await api.createBatch({ challenge: grammar, challenged_color: assignment,
        white_agent: agentConfig(white, chess), black_agent: agentConfig(black, chess),
        game_count: count, parallel_games: parallelGames, max_plies: maxPlies, alternate_colors: alternate,
        seed: seed === '' ? null : Number(seed), natural_language: translationSource?.text ?? (natural.trim() || null),
        original_prediction: prediction || null, parser_checkpoint: translationSource?.parser ?? null,
        challenge_id: challengeId });
      setRuns(current => [batch, ...current]);
      selectRun(batch.id);
      setStatus('');
      setTab('Runs');
    } catch (error) { report(error); } finally { setOperation(null); }
  }

  return <>
    <header className="site-header"><h1>Challenge-Aware Chess</h1><nav aria-label="Main navigation">
      {tabs.map(item => <button key={item} aria-current={tab === item ? 'page' : undefined}
        onClick={() => { setTab(item); setStatus(''); }}>{item}</button>)}
    </nav></header>
    <div hidden={tab !== 'Dataset & NLP'} className="dataset-scope">
      <style>{`@scope (.dataset-scope) { ${viewerCSS} }`}</style>
      <DatasetViewer/>
    </div>
    <div hidden={tab !== 'Gameplay'}>
      <form className="play-workspace" onSubmit={event => { event.preventDefault(); void submit(); }}>
        <section className="work-panel">
          <h2>Challenge</h2>
          <div className="challenge-input-heading">
            <label htmlFor="gameplay-natural-language">Natural-language challenge</label>
            <button type="button" disabled={busy} onClick={() => setBrowserOpen(true)}>Browse challenges</button>
          </div>
          <textarea id="gameplay-natural-language" rows={3} value={natural} onChange={event => setNatural(event.target.value)}/>
          {challengeId && <p className="challenge-reference">Reference <code>{challengeId}</code>
            <button type="button" onClick={() => setChallengeId(null)}>Clear reference</button></p>}
          <label>Parser checkpoint<select value={parser} onChange={event => setParser(event.target.value)}>
            <option value="">Select a parser</option>
            {parsers.map(item => <option key={item.checkpoint_id} value={item.checkpoint_id}>{item.display_name}</option>)}
          </select></label>
          <button type="button" disabled={busy || !parser || !natural.trim()} onClick={() => void translate()}>
            {operation === 'translating' ? 'Translating…' : 'Translate challenge'}
          </button>
          {operation === 'translating' && <div className="operation-progress">
            <progress aria-label="Translation in progress"/>
            <small role="status">Waiting for the parser to return grammar.</small>
          </div>}
          {prediction && <details><summary>Original model prediction</summary><pre>{prediction}</pre></details>}
          {referenceGrammar && <p className="checkpoint-note">{grammar === referenceGrammar.grammar
            ? 'Using registry reference grammar' : 'Using edited registry reference grammar'} · {referenceGrammar.id}</p>}
          <ChallengeEditor key={editorRevision} grammar={grammar} onChange={text => { setGrammar(text); setValid(null); setStatus('Edited grammar needs validation.'); }}/>
          <button type="button" onClick={() => void validate().catch(report)}>Validate grammar</button>
          <p className={valid === true ? "state good" : valid === false ? "state bad" : "state"} role="status">{status}</p>
        </section>
        <section className="work-panel"><h2>Players</h2>
          {players.map((config, index) => {
            const update = (patch: Partial<typeof config>) => setPlayers(current =>
              current.map((item, i) => i === index ? { ...item, ...patch } : item));
            return <fieldset className={index === 0 ? 'white-player' : 'black-player'} key={index}>
              <legend>{index === 0 ? 'White' : 'Black'}</legend>
              <AgentSettings value={config} update={update} agents={agents} checkpoints={chess}/>
              <label className="check"><input type="checkbox" checked={config.challenged}
                onChange={event => update({ challenged: event.target.checked })}/> Apply challenge</label>
            </fieldset>;
          })}
          <fieldset className="batch-settings"><legend>Match setup</legend>
            <div className="match-fields">
              <label>Games<input type="number" min={1} max={100} required value={count}
                onChange={event => setCount(Number(event.target.value))}/></label>
              <label>Parallel games<select value={parallelGames} onChange={event => setParallelGames(Number(event.target.value))}>
                {[1, 2, 3, 4].map(workers => <option key={workers} value={workers}>{workers}</option>)}
              </select></label>
              <label>Max plies per game<input type="number" min={1} max={5000} required value={maxPlies}
                onChange={event => setMaxPlies(Number(event.target.value))}/></label>
              <label>Seed<input type="number" placeholder="Random" value={seed}
                onChange={event => setSeed(event.target.value)}/></label>
            </div>
            <label className="check"><input type="checkbox" checked={alternate}
              onChange={event => setAlternate(event.target.checked)}/> Alternate colors between games</label>
          </fieldset>
          <button className="run-button" disabled={busy}>
            {operation === 'submitting' ? 'Submitting…' : count === 1 ? 'Run game' : 'Run batch'}
          </button>
          {operation === 'submitting' && <div className="operation-progress">
            <progress aria-label="Match submission in progress"/>
            <small role="status">Validating the challenge and preparing the agents.</small>
          </div>}
        </section>
      </form>
    </div>
    {tab === 'Runs' && <div className="runs-workspace">
      <aside className="work-panel"><h2>Run history</h2>
        {runs.map(item => <button key={item.id} aria-pressed={item.id === run?.id} onClick={() => selectRun(item.id)}>
          {new Date(item.created_at).toLocaleString()} · {item.status}
        </button>)}
      </aside>
      <section className="work-panel run-content">
        {status && <p role="alert">{status}</p>}
        {run ? <>
          <div className="run-summary compact-run-summary">
            <span className={`state ${active(run.status) ? 'busy' : run.status === 'complete' ? 'good' : ''}`}>{run.status}</span>
            <strong>{run.completed_games} / {run.game_count} games finished</strong>
            {run.aggregate_results && <span className="compact-scoreline">
              First agent: {firstAgentWins}W · {run.aggregate_results.draws}D · {firstAgentLosses}L · {run.aggregate_results.violations} rule failures
            </span>}
            {active(run.status) && <button disabled={run.status === 'cancelling'} onClick={() => void api.cancelBatch(run.id).catch(report)}>Cancel run</button>}
          </div>
          {active(run.status) && <progress className="batch-progress" aria-label="Games finished"
            value={run.completed_games} max={run.game_count}/>
          }
          <div className="game-picker">
            {liveGames.map(item => <button key={item.id} aria-pressed={game?.id === item.id}
              onClick={() => setGameId(item.id)}>Live game {item.game_number ?? run.completed_games + 1}</button>)}
            {run.games.map((item, index) => <button key={item.id} aria-pressed={game?.id === item.id}
              onClick={() => setGameId(item.id)}>Game {item.game_number ?? index + 1} · {item.result ?? item.status}</button>)}
          </div>
          {game ? <GameViewer key={game.id} game={game} agents={agents}
            natural={run.natural_language} submittedGrammar={run.challenge} challengeId={run.challenge_id}
            originalPrediction={run.original_prediction} parser={parsers.find(item =>
              item.checkpoint_id === run.parser_checkpoint)?.display_name ?? run.parser_checkpoint}/> : <p>Waiting for the first game.</p>}
        </> : <p>No saved runs.</p>}
      </section>
    </div>}
    {browserOpen && <GameplayChallengeBrowser initialQuery={natural} onClose={() => setBrowserOpen(false)}
      onSelect={challenge => {
        setNatural(challenge.text);
        setChallengeId(challenge.challenge_id);
        if (challenge.reference_grammar) {
          setGrammar(challenge.reference_grammar);
          setReferenceGrammar({ id: challenge.challenge_id, grammar: challenge.reference_grammar });
          setPrediction('');
          setTranslationSource(undefined);
          setEditorRevision(revision => revision + 1);
          setValid(true);
          setStatus('Validated reference grammar loaded.');
        } else {
          setStatus('This result has no validated grammar. Translate to replace the current grammar.');
          setValid(null);
        }
        setBrowserOpen(false);
      }}/>}
  </>;
}
