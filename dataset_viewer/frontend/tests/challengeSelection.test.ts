import assert from 'node:assert/strict';
import test from 'node:test';
import { toggleFilteredSelection } from '../src/challengeSelection.ts';

test('bulk selection selects filtered rows while preserving off-filter selections',()=>{
 const result=toggleFilteredSelection(new Set(['outside','visible-a']),['visible-a','visible-b']);
 assert.deepEqual([...result].sort(),['outside','visible-a','visible-b']);
});

test('bulk selection deselects only filtered rows when all are selected',()=>{
 const result=toggleFilteredSelection(new Set(['outside','visible-a','visible-b']),['visible-a','visible-b']);
 assert.deepEqual([...result],['outside']);
});
