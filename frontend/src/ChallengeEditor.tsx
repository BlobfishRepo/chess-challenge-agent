import { useEffect, useState } from 'react';
import { api } from './api';

export type Node = { text: string; children?: Node[] };
const renderNode = (node: Node): string => node.children
  ? `${node.text}(${node.children.map(renderNode).join(',')})` : node.text;

function Expression({ node, update }: { node: Node; update: (node: Node) => void }) {
  return <div className="expression">
    <input aria-label={node.children ? 'Operator' : 'Argument'} value={node.text}
      onChange={event => update({ ...node, text: event.target.value })}/>
    {node.children?.map((child, index) => <Expression key={index} node={child}
      update={next => update({ ...node, children: node.children!.map((item, i) => i === index ? next : item) })}/>)}
  </div>;
}

export function ChallengeEditor({ grammar, onChange }: { grammar: string; onChange: (grammar: string) => void }) {
  const [rules, setRules] = useState<Node[] | null>(null);
  const [source, setSource] = useState(grammar);
  const [error, setError] = useState('');
  const structured = rules !== null && source === grammar;
  useEffect(() => {
    let current = true;
    void api.validateChallenge(grammar).then(result => {
      if (current && result.valid && result.rules) {
        setSource(grammar);
        setRules(result.rules);
      }
    }).catch(() => {});
    return () => { current = false; };
  }, []);
  function edit(next: Node[]) {
    const text = `CHALLENGE(${next.map(renderNode).join(',')})`;
    setRules(next);
    setSource(text);
    onChange(text);
  }
  async function openStructured() {
    setError('');
    try {
      const result = await api.validateChallenge(grammar);
      if (!result.valid || !result.rules) throw new Error(result.error ?? 'Invalid grammar');
      setSource(grammar);
      setRules(result.rules);
    } catch (error) {
      setError((error as Error).message);
    }
  }
  return <section>
    <div className="actions">
      <button type="button" disabled={structured} onClick={() => void openStructured()}>Structured editor</button>
      <button type="button" disabled={!structured} onClick={() => { setRules(null); setError(''); }}>Raw grammar</button>
    </div>
    {structured ? <>
      {rules.map((rule, index) => <fieldset key={index}>
        <legend>Rule {index + 1}</legend>
        <Expression node={rule} update={next => edit(rules.map((item, i) => index === i ? next : item))}/>
        <button type="button" onClick={() => edit(rules.filter((_, i) => i !== index))}>Remove rule</button>
      </fieldset>)}
      <button type="button" onClick={() => edit([...rules, { text: 'FORBID', children: [{
        text: 'AND', children: [
          { text: 'EQ', children: [{ text: 'ACTOR', children: [{ text: 'T' }] }, { text: 'SELF' }] },
          { text: 'CAPTURE', children: [{ text: 'T' }] },
        ],
      }] }])}>Add rule</button>
    </> : <label>Edited grammar<textarea rows={4} value={grammar}
      onChange={event => { setError(''); onChange(event.target.value); }}/></label>}
    {error && <p role="alert">{error}</p>}
  </section>;
}
