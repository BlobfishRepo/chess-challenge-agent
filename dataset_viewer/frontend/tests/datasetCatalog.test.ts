import assert from 'node:assert/strict';
import test from 'node:test';
import { categoryForDataset, choicesForCategory, DATASET_CATEGORIES, DATASET_PRESENTATION, datasetCountForCategory, datasetDisplayName, defaultDatasetForCategory } from '../src/datasetCatalog.ts';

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

test('classifies modular specialized and evaluation collections from registry metadata', () => {
  const modular = [
    ...datasets,
    {dataset_id:'DS000008',count:12,collection_kind:'training_release' as const,purpose:'specialized_training',name:'Moves vs plies'},
    {dataset_id:'DS000009',count:8,collection_kind:'evaluation_collection' as const,evaluation_role:'baseline' as const,name:'Baseline'},
    {dataset_id:'DS000010',count:20,collection_kind:'evaluation_collection' as const,evaluation_role:'target' as const,name:'Target'},
  ];
  assert.equal(categoryForDataset('DS000008', modular), 'specialized');
  assert.equal(categoryForDataset('DS000009', modular), 'baseline');
  assert.equal(categoryForDataset('DS000010', modular), 'target');
  assert.equal(datasetCountForCategory('specialized', modular), 1);
  assert.equal(choicesForCategory('baseline', modular)[0].label, 'Baseline');
  assert.equal(DATASET_CATEGORIES.find(item=>item.id==='baseline')?.label,'Core Competency');
  assert.equal(datasetDisplayName(modular[0]),'Current Positive Release (DS000007)');
  assert.equal(datasetDisplayName(modular[7]),'Moves vs plies (DS000008)');
});
