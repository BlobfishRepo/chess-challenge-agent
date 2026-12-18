import assert from 'node:assert/strict';
import { test } from 'node:test';
import { destinationTiles } from '../src/moveValues.ts';

test('destinations prefer eligible moves and retain the best value for an origin', () => {
  const moves = [
    { move: 'e7e8q', san: 'e8=Q', value: .8, compliant: false, terminal: false },
    { move: 'e7e8n', san: 'e8=N', value: .2, compliant: true, terminal: false },
    { move: 'f7e8q', san: 'fxe8=Q', value: .6, compliant: true, terminal: false },
  ];
  assert.equal(destinationTiles(moves, '').e8.move, 'f7e8q');
  assert.equal(destinationTiles(moves, '').e8.aggregateCount, 3);
  assert.equal(destinationTiles(moves, '').e8.hasExcluded, true);
  assert.equal(destinationTiles(moves, '').e8.compliant, true);
  assert.equal(destinationTiles(moves, 'e7').e8.move, 'e7e8n');
  assert.deepEqual(destinationTiles(moves, 'b7'), {});
});
