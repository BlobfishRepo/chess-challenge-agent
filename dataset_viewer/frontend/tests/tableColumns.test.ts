import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_VISIBLE_COLUMNS } from '../src/tableColumns.ts';

test('initial table columns include ID, description, coverage, and performance',()=>{
  assert.deepEqual([...DEFAULT_VISIBLE_COLUMNS],['challenge_id','description','coverage_status','performance_status']);
});
