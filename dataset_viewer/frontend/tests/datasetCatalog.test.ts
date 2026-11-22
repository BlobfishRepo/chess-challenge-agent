import assert from 'node:assert/strict';
import test from 'node:test';
import { categoryForDataset, choicesForCategory, DATASET_PRESENTATION, datasetCountForCategory, defaultDatasetForCategory } from '../src/datasetCatalog.ts';

const datasets = DATASET_PRESENTATION.map((item, index) => ({ dataset_id: item.datasetId, count: 100 + index }));

test('assigns all seven stable releases to the requested viewer categories', () => {
  assert.deepEqual(choicesForCategory('current', datasets).map(item => item.datasetId), ['DS000007']);
  assert.deepEqual(choicesForCategory('benchmarks', datasets).map(item => item.datasetId), ['DS000002', 'DS000003']);
  assert.deepEqual(choicesForCategory('historical', datasets).map(item => item.datasetId), ['DS000001', 'DS000004', 'DS000005', 'DS000006']);
  assert.equal(new Set(DATASET_PRESENTATION.map(item => item.datasetId)).size, 7);
  assert.equal(datasetCountForCategory('all', datasets), 7);
  assert.equal(datasetCountForCategory('current', datasets), 1);
  assert.equal(datasetCountForCategory('benchmarks', datasets), 2);
  assert.equal(datasetCountForCategory('historical', datasets), 4);
});

test('category selection chooses an available release and all challenges uses no release', () => {
  assert.equal(defaultDatasetForCategory('current', datasets), 'DS000007');
  assert.equal(defaultDatasetForCategory('benchmarks', datasets), 'DS000002');
  assert.equal(defaultDatasetForCategory('all', datasets), '');
  assert.equal(categoryForDataset('DS000006'), 'historical');
  assert.equal(categoryForDataset(''), 'all');
});

test('keeps missing registered releases visible but unavailable', () => {
  const available = datasets.filter(item => item.dataset_id !== 'DS000003');
  const choices = choicesForCategory('benchmarks', available);
  assert.equal(choices[1].label, 'Synthetic Unseen Structures');
  assert.equal(choices[1].available, false);
  assert.equal(choices[1].count, undefined);
  assert.equal(datasetCountForCategory('benchmarks', available), 1);
});
