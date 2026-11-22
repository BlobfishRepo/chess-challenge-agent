import type { Dataset } from './types';

export const DATASET_CATEGORIES = [
  { id: 'all', label: 'All Challenges' },
  { id: 'current', label: 'Current' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'historical', label: 'Historical' },
] as const;

export type DatasetCategoryId = typeof DATASET_CATEGORIES[number]['id'];

type DatasetPresentation = {
  datasetId: string;
  categoryId: Exclude<DatasetCategoryId, 'all'>;
  label: string;
};

export const DATASET_PRESENTATION: DatasetPresentation[] = [
  { datasetId: 'DS000007', categoryId: 'current', label: 'Current Positive Release' },
  { datasetId: 'DS000002', categoryId: 'benchmarks', label: 'Known-Meaning & Rejection' },
  { datasetId: 'DS000003', categoryId: 'benchmarks', label: 'Synthetic Unseen Structures' },
  { datasetId: 'DS000001', categoryId: 'historical', label: 'Combined Pilot' },
  { datasetId: 'DS000004', categoryId: 'historical', label: 'Viewer Pairs (Initial)' },
  { datasetId: 'DS000005', categoryId: 'historical', label: 'Viewer Pairs (Deduplicated)' },
  { datasetId: 'DS000006', categoryId: 'historical', label: 'Viewer Pairs (V3)' },
];

export type DatasetChoice = DatasetPresentation & { count?: number; available: boolean };

export function choicesForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): DatasetChoice[] {
  if (categoryId === 'all') return [];
  const byId = new Map(datasets.map(dataset => [dataset.dataset_id, dataset]));
  return DATASET_PRESENTATION
    .filter(item => item.categoryId === categoryId)
    .map(item => ({ ...item, count: byId.get(item.datasetId)?.count, available: byId.has(item.datasetId) }));
}

export function datasetCountForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): number {
  if (categoryId === 'all') return datasets.length;
  return choicesForCategory(categoryId, datasets).filter(item => item.available).length;
}

export function categoryForDataset(datasetId: string): DatasetCategoryId {
  return DATASET_PRESENTATION.find(item => item.datasetId === datasetId)?.categoryId ?? 'all';
}

export function defaultDatasetForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): string {
  return choicesForCategory(categoryId, datasets).find(item => item.available)?.datasetId ?? '';
}
