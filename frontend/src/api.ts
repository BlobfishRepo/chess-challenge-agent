import type { AgentDefinition, Batch } from './types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  agents: () => request<AgentDefinition[]>('/api/agents'),
  batches: () => request<Batch[]>('/api/batches'),
  batch: (id: string) => request<Batch>(`/api/batches/${id}`),
  createBatch: (body: unknown) => request<Batch>('/api/batches', { method: 'POST', body: JSON.stringify(body) }),
  cancelBatch: (id: string) => request<Batch>(`/api/batches/${id}/cancel`, { method: 'POST' }),
  validateChallenge: (challenge: string) => request<{valid: boolean; rule_count?: number; error?: string}>('/api/challenges/validate', { method: 'POST', body: JSON.stringify({ challenge }) }),
  analysisMove: (fen: string, move: string) => request<{fen: string; san: string; uci: string; in_check: boolean; legal_moves: string[]}>('/api/analysis/move', { method: 'POST', body: JSON.stringify({ fen, move }) }),
};
