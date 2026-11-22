import { useEffect, useMemo, useState } from 'react';
import { categoryForDataset, choicesForCategory, DATASET_CATEGORIES, datasetCountForCategory, defaultDatasetForCategory, type DatasetCategoryId } from './datasetCatalog';
import type { Dataset } from './types';

type Props = {
  datasets: Dataset[];
  datasetId: string;
  onChange: (datasetId: string) => void;
};

export function DatasetSelector({ datasets, datasetId, onChange }: Props) {
  const [categoryId, setCategoryId] = useState<DatasetCategoryId>(() => categoryForDataset(datasetId, datasets));
  const choices = useMemo(() => choicesForCategory(categoryId, datasets), [categoryId, datasets]);

  useEffect(() => {
    setCategoryId(categoryForDataset(datasetId, datasets));
  }, [datasetId, datasets]);

  function selectCategory(value: string) {
    const nextCategory = value as DatasetCategoryId;
    setCategoryId(nextCategory);
    onChange(nextCategory === 'all' ? '' : defaultDatasetForCategory(nextCategory, datasets));
  }

  return <div className="dataset-selector" aria-label="Dataset browser">
    <label>
      <span>Category</span>
      <select aria-label="Dataset category" value={categoryId} onChange={event => selectCategory(event.target.value)}>
        {DATASET_CATEGORIES.map(category => <option key={category.id} value={category.id}>
          {category.label} ({datasetCountForCategory(category.id, datasets)})
        </option>)}
      </select>
    </label>
    <label>
      <span>Dataset</span>
      <select aria-label="Dataset" value={datasetId} disabled={categoryId === 'all'} onChange={event => onChange(event.target.value)}>
        {categoryId === 'all'
          ? <option value="">Entire challenge registry</option>
          : choices.map(choice => <option key={choice.datasetId} value={choice.datasetId} disabled={!choice.available}>
              {choice.label} — {choice.datasetId}{choice.count === undefined ? ' (unavailable)' : ` · ${choice.count} examples`}
            </option>)}
      </select>
    </label>
  </div>;
}
