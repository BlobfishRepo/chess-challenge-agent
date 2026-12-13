import { useEffect, useRef, useState } from 'react';
import { api } from './api';
import type { GameplayChallenge } from './types';

export function GameplayChallengeBrowser({ initialQuery, onClose, onSelect }: {
  initialQuery: string;
  onClose: () => void;
  onSelect: (challenge: GameplayChallenge) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState(initialQuery.slice(0, 512));
  const [offset, setOffset] = useState(0);
  const [grammarOnly, setGrammarOnly] = useState(true);
  const [results, setResults] = useState<{count: number; items: GameplayChallenge[]}>({ count: 0, items: [] });
  const [pending, setPending] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const next = await api.gameplayChallenges(query, offset, grammarOnly, controller.signal);
        if (!controller.signal.aborted) setResults(next);
      } catch (reason) {
        if (!controller.signal.aborted) setError((reason as Error).message);
      } finally {
        if (!controller.signal.aborted) setPending(false);
      }
    }, 140);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [query, offset, grammarOnly]);

  function navigate(next: number) {
    setError('');
    setPending(true);
    setOffset(next);
  }

  return <dialog ref={dialog} className="gameplay-challenge-browser" aria-labelledby="challenge-browser-title"
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.currentTarget === event.target) onClose(); }}>
    <section className="challenge-browser-body">
      <header>
        <h2 id="challenge-browser-title">Browse challenges</h2>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      <label htmlFor="challenge-browser-query">Search wording or challenge ID</label>
      <input id="challenge-browser-query" autoFocus type="search" maxLength={512}
        value={query} onChange={event => { setQuery(event.target.value); navigate(0); }}
        placeholder="e.g. knight captures or CH000…"/>
      <label className="challenge-browser-filter">
        <input type="checkbox" checked={grammarOnly}
          onChange={event => { setGrammarOnly(event.target.checked); navigate(0); }}/>
        Only challenges with validated grammar
      </label>
      <div className="challenge-browser-results" aria-busy={pending}>
        {pending ? <p role="status">Searching…</p> : error ? <p role="alert">{error}</p>
          : results.items.length === 0 ? <p role="status">No matching challenges.</p>
          : <ul>{results.items.map(challenge => <li key={challenge.challenge_id}>
            <button type="button" className="challenge-browser-result" onClick={() => onSelect(challenge)}>
              <code>{challenge.challenge_id}</code>
              <span>{challenge.text}</span>
              {challenge.has_valid_translation && <small className="state good">Validated grammar</small>}
            </button>
          </li>)}</ul>}
      </div>
      {!pending && !error && results.count > 0 && <footer>
        <span role="status">{offset + 1}–{offset + results.items.length} of {results.count}</span>
        <button type="button" onClick={() => navigate(Math.max(0, offset - 30))} disabled={!offset}>Previous</button>
        <button type="button" onClick={() => navigate(offset + 30)} disabled={offset + 30 >= results.count}>Next</button>
      </footer>}
    </section>
  </dialog>;
}
