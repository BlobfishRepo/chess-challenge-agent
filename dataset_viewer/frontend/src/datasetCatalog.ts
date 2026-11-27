import type { Dataset } from './types';

export const DATASET_CATEGORIES = [
  { id: 'all', label: 'All Challenges' },
  { id: 'agent', label: 'Chess Agent Training' },
  { id: 'parser', label: 'Parser Training' },
  { id: 'historical', label: 'Historical' },
  { id: 'evaluation', label: 'Evaluation' },
] as const;

export type DatasetCategoryId = typeof DATASET_CATEGORIES[number]['id'];

type DatasetPresentation = {
  datasetId: string;
  categoryId: Exclude<DatasetCategoryId, 'all'>;
  label: string;
};

export const DATASET_PRESENTATION: DatasetPresentation[] = [
  { datasetId: 'DS000008', categoryId: 'agent', label: 'Core' },
  { datasetId: 'DS000001', categoryId: 'historical', label: 'Combined Pilot' },
  { datasetId: 'DS000002', categoryId: 'historical', label: 'Known-Meaning & Rejection' },
  { datasetId: 'DS000003', categoryId: 'historical', label: 'Synthetic Unseen Structures' },
  { datasetId: 'DS000004', categoryId: 'historical', label: 'Viewer Pairs (Initial)' },
  { datasetId: 'DS000005', categoryId: 'historical', label: 'Viewer Pairs (Deduplicated)' },
  { datasetId: 'DS000006', categoryId: 'historical', label: 'Viewer Pairs (V3)' },
  { datasetId: 'DS000007', categoryId: 'historical', label: 'Positive Release' },
];

export type DatasetChoice = DatasetPresentation & { count?: number; available: boolean };

export function choicesForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): DatasetChoice[] {
  if (categoryId === 'all') return [];
  const byId = new Map(datasets.map(dataset => [dataset.dataset_id, dataset]));
  const known = DATASET_PRESENTATION
    .filter(item => item.categoryId === categoryId)
    .map(item => ({ ...item, label: byId.get(item.datasetId)?.name || item.label,
      count: byId.get(item.datasetId)?.count, available: byId.has(item.datasetId) }));
  const additional = datasets
    .filter(dataset => !DATASET_PRESENTATION.some(item => item.datasetId === dataset.dataset_id)
      && categoryForDataset(dataset.dataset_id, datasets) === categoryId)
    .map(dataset => ({ datasetId: dataset.dataset_id, categoryId,
      label: dataset.name || dataset.dataset_id, count: dataset.count, available: true }));
  return [...known, ...additional];
}

export function datasetCountForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): number {
  if (categoryId === 'all') return datasets.length;
  return choicesForCategory(categoryId, datasets).filter(item => item.available).length;
}

export function categoryForDataset(datasetId: string, datasets: Dataset[] = []): DatasetCategoryId {
  const known = DATASET_PRESENTATION.find(item => item.datasetId === datasetId);
  if (known) return known.categoryId;
  const dataset = datasets.find(item => item.dataset_id === datasetId);
  if (!dataset) return 'all';
  if (dataset.tags?.includes('historical')) return 'historical';
  if (dataset.collection_kind === 'evaluation_collection') return 'evaluation';
  if (dataset.tags?.includes('agent-training')) return 'agent';
  return 'parser';
}

export function defaultDatasetForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): string {
  return choicesForCategory(categoryId, datasets).find(item => item.available)?.datasetId ?? '';
}

export function datasetDisplayName(dataset: Dataset): string {
  const presentation=DATASET_PRESENTATION.find(item=>item.datasetId===dataset.dataset_id);
  const name=dataset.name||presentation?.label;
  return name&&name!==dataset.dataset_id?`${name} (${dataset.dataset_id})`:dataset.dataset_id;
}
