import type { Dataset } from './types';

export const DATASET_CATEGORIES = [
  { id: 'all', label: 'All Challenges' },
  { id: 'current', label: 'General' },
  { id: 'specialized', label: 'Specialized' },
  { id: 'baseline', label: 'Core Competency' },
  { id: 'target', label: 'Target' },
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
  if (['specialized','baseline','target'].includes(categoryId)) {
    return datasets.filter(dataset => categoryForDataset(dataset.dataset_id, datasets) === categoryId)
      .map(dataset => ({datasetId:dataset.dataset_id,categoryId:categoryId as Exclude<DatasetCategoryId,'all'>,
        label:dataset.name||dataset.dataset_id,count:dataset.count,available:true}));
  }
  return DATASET_PRESENTATION
    .filter(item => item.categoryId === categoryId)
    .map(item => ({ ...item, count: byId.get(item.datasetId)?.count, available: byId.has(item.datasetId) }));
}

export function datasetCountForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): number {
  if (categoryId === 'all') return datasets.length;
  return choicesForCategory(categoryId, datasets).filter(item => item.available).length;
}

export function categoryForDataset(datasetId: string, datasets: Dataset[] = []): DatasetCategoryId {
  const dataset=datasets.find(item=>item.dataset_id===datasetId);
  if(dataset?.collection_kind==='evaluation_collection')return dataset.evaluation_role==='baseline'?'baseline':'target';
  if(dataset?.purpose==='specialized_training')return 'specialized';
  return DATASET_PRESENTATION.find(item => item.datasetId === datasetId)?.categoryId ?? 'all';
}

export function defaultDatasetForCategory(categoryId: DatasetCategoryId, datasets: Dataset[]): string {
  return choicesForCategory(categoryId, datasets).find(item => item.available)?.datasetId ?? '';
}

export function datasetDisplayName(dataset: Dataset): string {
  const presentation=DATASET_PRESENTATION.find(item=>item.datasetId===dataset.dataset_id);
  const name=dataset.name||presentation?.label;
  return name&&name!==dataset.dataset_id?`${name} (${dataset.dataset_id})`:dataset.dataset_id;
}
