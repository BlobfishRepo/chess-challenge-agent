import type { BatchJob, ChallengeRow, Checkpoint, Dataset, DatasetDraft, Detail, DraftPreview, InferenceResult, RuntimeCapabilities } from './types';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${import.meta.env.VITE_DATASET_API_PREFIX ?? ''}${path}`;
  const retryable = !options?.method || options.method === 'GET';
  let response: Response | undefined;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      response = await fetch(url, options);
      if (!retryable || ![502, 503, 504].includes(response.status) || attempt === 2) break;
    } catch (error) {
      if (!retryable || attempt === 2) throw error;
    }
    await new Promise(resolve => setTimeout(resolve, 200 * (attempt + 1)));
  }
  if (!response) throw new Error('The backend is temporarily unavailable.');
  if (!response.ok) { let message = `${response.status} ${response.statusText}`; try { message = (await response.json()).detail ?? message; } catch {} throw new Error(message); }
  return response.json() as Promise<T>;
}
export const api = {
  health: () => request<{status:string;repository_root:string;registry_root:string;artifact_root:string;challenges:number;datasets:number;checkpoints:number}>('/api/health'),
  datasets: () => request<Dataset[]>('/api/datasets'),
  drafts: () => request<DatasetDraft[]>('/api/drafts'),
  createDraft: (body:Record<string,unknown>) => request<DatasetDraft>('/api/drafts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  draft: (id:string) => request<DraftPreview>(`/api/drafts/${encodeURIComponent(id)}`),
  updateDraft: (id:string,body:Record<string,unknown>) => request<DatasetDraft>(`/api/drafts/${encodeURIComponent(id)}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  updateDraftMembers: (id:string,body:Record<string,unknown>) => request<DraftPreview>(`/api/drafts/${encodeURIComponent(id)}/members`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  deleteDraft: (id:string) => request<void>(`/api/drafts/${encodeURIComponent(id)}`,{method:'DELETE'}),
  publishDraft: (id:string,body:Record<string,unknown>) => request<Record<string,unknown>>(`/api/drafts/${encodeURIComponent(id)}/publish`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  previewComposition: (body:Record<string,unknown>) => request<{composition:Record<string,unknown>;command:string}>('/api/dataset-compositions/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  checkpoints: () => request<Checkpoint[]>('/api/checkpoints'),
  runtime: () => request<RuntimeCapabilities>('/api/runtime'),
  challenges: (params: URLSearchParams) => request<{count:number;items:ChallengeRow[]}>(`/api/challenges?${params}`),
  detail: (id: string) => request<Detail>(`/api/challenges/${encodeURIComponent(id)}`),
  latestPerformance: (challengeId:string,textVariantId:string,checkpointId:string,constrained:boolean) => {
    const params=new URLSearchParams({challenge_id:challengeId,text_variant_id:textVariantId,checkpoint_id:checkpointId,constrained_decoding:String(constrained)});
    return request<{result:InferenceResult|null}>(`/api/performance/latest?${params}`);
  },
  infer: (body: Record<string,unknown>) => request<InferenceResult>('/api/inference',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  startBatch: (body: Record<string,unknown>) => request<{job_id:string}>('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  batch: (id:string) => request<BatchJob>(`/api/batches/${id}`),
  cancelBatch: (id:string) => request<BatchJob>(`/api/batches/${id}/cancel`,{method:'POST'}),
};
