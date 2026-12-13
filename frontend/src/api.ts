import type { AgentDefinition, Batch, ChessCheckpoint, NLPCheckpoint } from './types';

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
  chessCheckpoints: () => request<ChessCheckpoint[]>('/api/chess-checkpoints'),
  nlpCheckpoints: () => request<NLPCheckpoint[]>('/dataset-api/api/checkpoints'),
  translate: (checkpoint_id: string, text: string) => request<{predicted_grammar: string; grammar_valid: boolean; validation_error?: string}>('/dataset-api/api/inference', { method: 'POST', body: JSON.stringify({checkpoint_id, text, device: 'cpu', constrained_decoding: true}) }),
  batches: () => request<Batch[]>('/api/batches'),
  batch: (id: string) => request<Batch>(`/api/batches/${id}`),
  createBatch: (body: unknown) => request<Batch>('/api/batches', { method: 'POST', body: JSON.stringify(body) }),
  cancelBatch: (id: string) => request<Batch>(`/api/batches/${id}/cancel`, { method: 'POST' }),
  validateChallenge: (challenge: string) => request<{valid: boolean; rule_count?: number; error?: string}>('/api/challenges/validate', { method: 'POST', body: JSON.stringify({ challenge }) }),
  analysisMove: (fen: string, move: string) => request<{fen: string; san: string; uci: string; in_check: boolean; legal_moves: string[]}>('/api/analysis/move', { method: 'POST', body: JSON.stringify({ fen, move }) }),
};
