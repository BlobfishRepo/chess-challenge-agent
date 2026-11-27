import assert from 'node:assert/strict';
import test from 'node:test';
import { categoryForDataset, choicesForCategory, DATASET_PRESENTATION, datasetCountForCategory, datasetDisplayName, defaultDatasetForCategory } from '../src/datasetCatalog.ts';
import type { Dataset } from '../src/types.ts';

const datasets = DATASET_PRESENTATION.map((item, index) => ({ dataset_id: item.datasetId, count: 100 + index }));

test('categorizes Core separately from the seven historical releases', () => {
  assert.deepEqual(choicesForCategory('agent', datasets).map(item => item.datasetId), ['DS000008']);
  assert.deepEqual(choicesForCategory('historical', datasets).map(item => item.datasetId),
    ['DS000001', 'DS000002', 'DS000003', 'DS000004', 'DS000005', 'DS000006', 'DS000007']);
  assert.equal(datasetCountForCategory('all', datasets), 8);
  assert.equal(datasetCountForCategory('parser', datasets), 0);
  assert.equal(defaultDatasetForCategory('parser', datasets), '');
  assert.equal(defaultDatasetForCategory('agent', datasets), 'DS000008');
  assert.equal(defaultDatasetForCategory('all', datasets), '');
  assert.equal(categoryForDataset('DS000007', datasets), 'historical');
  assert.equal(datasetDisplayName(datasets[0]), 'Core (DS000008)');
});

test('keeps missing registered releases visible but unavailable', () => {
  const available = datasets.filter(item => item.dataset_id !== 'DS000003');
  const missing = choicesForCategory('historical', available).find(item => item.datasetId === 'DS000003');
  assert.equal(missing?.label, 'Synthetic Unseen Structures');
  assert.equal(missing?.available, false);
  assert.equal(missing?.count, undefined);
  assert.equal(datasetCountForCategory('historical', available), 6);
});

test('classifies future releases and evaluation collections', () => {
  const additional: Dataset[] = [
    { dataset_id: 'DS000009', count: 12, collection_kind: 'training_release', name: 'Parser Core' },
    { dataset_id: 'DS000010', count: 8, collection_kind: 'training_release', tags: ['agent-training'] },
    { dataset_id: 'DS000011', count: 20, collection_kind: 'evaluation_collection', evaluation_role: 'target' },
    { dataset_id: 'DS000012', count: 5, tags: ['historical'] },
  ];
  const catalog = [...datasets, ...additional];
  assert.equal(defaultDatasetForCategory('parser', catalog), 'DS000009');
  assert.equal(categoryForDataset('DS000010', catalog), 'agent');
  assert.equal(categoryForDataset('DS000011', catalog), 'evaluation');
  assert.equal(categoryForDataset('DS000012', catalog), 'historical');
  assert.equal(choicesForCategory('parser', catalog)[0].label, 'Parser Core');
  assert.equal(datasetCountForCategory('all', catalog), 12);
});
