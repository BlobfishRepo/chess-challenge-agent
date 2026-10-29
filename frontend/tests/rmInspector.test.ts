import assert from 'node:assert/strict';
import test from 'node:test';
import { progressAt, progressRows, ruleChanged, transitionSummary } from '../src/rmInspector.ts';
import type { ChallengeProgressRecord, RuleProgressRecord } from '../src/types.ts';

const rule = (overrides: Partial<RuleProgressRecord> = {}): RuleProgressRecord => ({
  index: 0, rule_id: 'rule-1', kind: 'SEQUENCE', expression: 'SEQUENCE(A,B)',
  state: 'active', status: 'active', pending: false, satisfied: true, failed: false,
  progress: { stage: 0, total: 2 }, reward: 0, ...overrides,
});

test('selects snapshots aligned to the replay ply and handles missing history', () => {
  const history: ChallengeProgressRecord[] = [
    { ply: 0, challenge_failed: false, challenge_satisfied: true, rules: [rule()] },
    { ply: 1, challenge_failed: false, challenge_satisfied: true, rules: [rule({ progress: { stage: 1, total: 2 } })] },
  ];
  assert.equal(progressAt(history, 1)?.rules[0].progress.stage, 1);
  assert.equal(progressAt(history, 0)?.rules[0].progress.stage, 0);
  assert.equal(progressAt(undefined, 0), null);
  assert.equal(progressAt([{ ...history[0], ply: 3 }], 0), null);
});

test('detects changes while navigating and describes reliable transitions', () => {
  const before = rule(); const stage = rule({ progress: { stage: 1, total: 2 } });
  assert.equal(ruleChanged(stage, before), true);
  assert.equal(transitionSummary(stage, before), 'Stage 0 → Stage 1');
  const pending = rule({ kind: 'WHEN', status: 'pending', pending: true, progress: { obligation_count: 2 } });
  assert.equal(transitionSummary(pending, before), 'Compliant / Active → Pending');
  assert.equal(ruleChanged(before, undefined), false);
});

test('formats optional and malformed progress safely', () => {
  assert.deepEqual(progressRows(rule({ progress: { completed: false, deadlines: [3, 4], empty: null } })), [
    ['Completed', 'No'], ['Deadlines', '3, 4'],
  ]);
  assert.deepEqual(progressRows(rule({ progress: {} })), []);
});
