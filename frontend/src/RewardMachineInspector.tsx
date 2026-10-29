import type { GameRecord } from './types';
import { progressAt, progressRows, ruleChanged, statusLabel, transitionSummary } from './rmInspector';

export function RewardMachineInspector({ game, ply }: { game: GameRecord; ply: number }) {
  const current = progressAt(game.challenge_progress_by_ply, ply);
  const previous = ply > 0 ? progressAt(game.challenge_progress_by_ply, ply - 1) : null;
  if (!current) return <section className="rm-inspector unavailable">
    <div className="rm-heading"><div><span className="eyebrow">Challenge progress</span><h2>Reward Machines</h2></div></div>
    <p>Reward Machine history is unavailable for this older or incomplete match record.</p>
  </section>;
  const overall = current.challenge_failed ? 'Failed' : current.challenge_satisfied ? 'Satisfied' : 'In progress';
  return <section className="rm-inspector" aria-label="Reward Machine inspector">
    <div className="rm-heading"><div><span className="eyebrow">Challenge progress</span><h2>Reward Machines</h2></div><span className={`rm-overall ${overall.toLowerCase().replace(' ', '-')}`}>{overall}</span></div>
    <p className="rm-position">Position {ply} · {current.rules.length} rule{current.rules.length === 1 ? '' : 's'} · grammar {game.grammar_version ?? 'unknown'}</p>
    <div className="rm-rules">{current.rules.map((rule) => {
      const prior = previous?.rules.find((item) => item.rule_id === rule.rule_id);
      const changed = ruleChanged(rule, prior); const transition = transitionSummary(rule, prior);
      const rows = progressRows(rule);
      return <article className={`rm-rule ${changed ? 'changed' : ''}`} key={rule.rule_id}>
        <div className="rm-rule-title"><strong>{rule.kind}</strong><span className={`rm-status ${rule.status}`}>{statusLabel(rule.status)}</span></div>
        <code title={rule.expression}>{rule.expression}</code>
        {transition && <div className="rm-transition"><span>Changed this ply</span><strong>{transition}</strong></div>}
        {rows.length > 0 && <dl>{rows.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>}
        {rule.reward !== 0 && <small>Transition reward: {rule.reward > 0 ? '+' : ''}{rule.reward}</small>}
      </article>;
    })}</div>
  </section>;
}
