export type AgentConfig = { type: string; parameters: Record<string, unknown> };
export type AgentDefinition = { type: string; label: string; description: string; parameters: Array<{name: string; type: string; required: boolean; description: string}> };
export type ChessCheckpoint = { id: string; name: string; path: string; nnue: string; available: boolean; blocker: string | null };
export type NLPCheckpoint = { checkpoint_id: string; display_name: string; name: string; recommended: boolean };
export type MoveRecord = { ply: number; color: 'white' | 'black'; uci: string; san: string; fen_before: string; fen_after: string; in_check: boolean; check_square: string | null };
export type RuleProgressRecord = {
  index: number; rule_id: string; kind: string; expression: string; state: string;
  status: 'pending' | 'satisfied' | 'failed' | 'active'; pending: boolean;
  satisfied: boolean; failed: boolean; progress: Record<string, unknown>; reward: number;
};
export type ChallengeProgressRecord = {
  ply: number; fen?: string; challenge_failed: boolean; challenge_satisfied: boolean; rules: RuleProgressRecord[];
};
export type ChallengeRuleRecord = { index: number; rule_id: string; kind: string; expression: string };
export type GameRecord = {
  id: string; batch_id: string; status: string; initial_fen: string; challenge: string;
  challenged_color: 'white' | 'black'; white_agent: AgentConfig; black_agent: AgentConfig;
  seed: number | null; max_plies: number; moves: MoveRecord[]; ply_count: number;
  winner: 'white' | 'black' | null; result: string | null; termination_reason: string;
  violated_rules: string[]; rejected_attempt: null | {color: string; uci: string; san: string; fen_before: string; violated_rules: string[]}; error: string | null;
  record_schema_version?: number; grammar_version?: string;
  challenge_rules?: ChallengeRuleRecord[]; challenge_progress_by_ply?: ChallengeProgressRecord[];
};
export type Batch = {
  id: string; created_at: string; updated_at: string; status: string; completed_games: number;
  challenge: string; challenged_color: 'white' | 'black'; white_agent: AgentConfig; black_agent: AgentConfig;
  game_count: number; seed: number | null; max_plies: number; games: GameRecord[];
};
