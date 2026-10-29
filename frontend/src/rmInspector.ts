import type { ChallengeProgressRecord, RuleProgressRecord } from './types';

export function progressAt(history: ChallengeProgressRecord[] | undefined, ply: number): ChallengeProgressRecord | null {
  if (!Array.isArray(history)) return null;
  const snapshot = history[ply];
  return snapshot?.ply === ply && Array.isArray(snapshot.rules) ? snapshot : null;
}

export function ruleChanged(current: RuleProgressRecord, previous?: RuleProgressRecord): boolean {
  if (!previous) return false;
  return current.state !== previous.state || current.status !== previous.status
    || current.pending !== previous.pending || current.satisfied !== previous.satisfied
    || current.failed !== previous.failed
    || JSON.stringify(current.progress) !== JSON.stringify(previous.progress);
}

export function transitionSummary(current: RuleProgressRecord, previous?: RuleProgressRecord): string | null {
  if (!previous || !ruleChanged(current, previous)) return null;
  if (previous.status !== current.status) return `${statusLabel(previous.status)} → ${statusLabel(current.status)}`;
  const oldStage = numeric(previous.progress.stage); const newStage = numeric(current.progress.stage);
  if (oldStage !== null && newStage !== null && oldStage !== newStage) return `Stage ${oldStage} → Stage ${newStage}`;
  const oldCount = obligationCount(previous); const newCount = obligationCount(current);
  if (oldCount !== newCount) return `Obligations ${oldCount} → ${newCount}`;
  const oldDeadlines = array(previous.progress.deadlines); const newDeadlines = array(current.progress.deadlines);
  if (JSON.stringify(oldDeadlines) !== JSON.stringify(newDeadlines)) return `Deadlines ${compact(oldDeadlines)} → ${compact(newDeadlines)}`;
  return `${stateLabel(previous.state)} → ${stateLabel(current.state)}`;
}

export function progressRows(rule: RuleProgressRecord): Array<[string, string]> {
  const rows: Array<[string, string]> = [];
  for (const [key, value] of Object.entries(rule.progress ?? {})) {
    if (value === null || value === undefined || key === 'trigger_plies') continue;
    rows.push([stateLabel(key), formatValue(value)]);
  }
  return rows;
}

export function statusLabel(value: string): string {
  return value === 'active' ? 'Compliant / Active' : stateLabel(value);
}

function obligationCount(rule: RuleProgressRecord): number {
  const explicit = numeric(rule.progress.obligation_count);
  return explicit ?? array(rule.progress.deadlines).length;
}
function numeric(value: unknown): number | null { return typeof value === 'number' ? value : null; }
function array(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function compact(values: unknown[]): string { return values.length ? values.join(', ') : 'none'; }
function stateLabel(value: string): string { return value.replaceAll('_', ' ').replace(/\b\w/g, (char) => char.toUpperCase()); }
function formatValue(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (Array.isArray(value)) return value.length ? value.join(', ') : 'None';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}
