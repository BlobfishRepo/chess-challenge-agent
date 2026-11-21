import type { BatchJob, ChallengeRow, Checkpoint, Dataset, Detail, InferenceResult, RuntimeCapabilities } from './types';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  if (!response.ok) { let message = `${response.status} ${response.statusText}`; try { message = (await response.json()).detail ?? message; } catch {} throw new Error(message); }
  return response.json() as Promise<T>;
}
export const api = {
  health: () => request<{status:string;repository_root:string;registry_root:string;artifact_root:string;challenges:number;datasets:number;checkpoints:number}>('/api/health'),
  datasets: () => request<Dataset[]>('/api/datasets'),
  checkpoints: () => request<Checkpoint[]>('/api/checkpoints'),
  runtime: () => request<RuntimeCapabilities>('/api/runtime'),
  challenges: (params: URLSearchParams) => request<{count:number;items:ChallengeRow[]}>(`/api/challenges?${params}`),
  detail: (id: string) => request<Detail>(`/api/challenges/${encodeURIComponent(id)}`),
  infer: (body: Record<string,unknown>) => request<InferenceResult>('/api/inference',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  startBatch: (body: Record<string,unknown>) => request<{job_id:string}>('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),
  batch: (id:string) => request<BatchJob>(`/api/batches/${id}`),
  cancelBatch: (id:string) => request<BatchJob>(`/api/batches/${id}/cancel`,{method:'POST'}),
};
