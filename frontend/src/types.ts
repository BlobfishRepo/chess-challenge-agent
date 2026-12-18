export type AgentConfig = { type: string; parameters: Record<string, unknown> };
export type AgentDefinition = { type: string; label: string; description: string; parameters: Array<{name: string; type: string; required: boolean; description: string}> };
export type ChessCheckpoint = { id: string; name: string; path: string; nnue: string; available: boolean; blocker: string | null };
export type NLPCheckpoint = { checkpoint_id: string; display_name: string; name: string; recommended: boolean };
export type GameplayChallenge = { challenge_id: string; text: string; has_valid_translation: boolean;
  reference_grammar: string | null };
export type SearchReport = { move: string; value?: number; simulations?: number; seconds?: number;
  static_nnue_cp?: number; excluded?: string[];
  candidates: {move: string; visits: number; value: number | null; prior: number; static_nnue_cp?: number}[] };
export type MoveRecord = { ply: number; color: 'white' | 'black'; uci: string; san: string; fen_before: string; fen_after: string; in_check: boolean; check_square: string | null; search?: SearchReport };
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
  created_at?: string; completed_at?: string | null; colors_swapped?: boolean; game_number?: number;
  challenged_color: 'white' | 'black' | 'both' | null; white_agent: AgentConfig; black_agent: AgentConfig;
  seed: number | null; max_plies: number; moves: MoveRecord[]; ply_count: number;
  winner: 'white' | 'black' | null; result: string | null; termination_reason: string;
  violated_rules: string[]; rejected_attempt: null | {color: string; uci: string; san: string; fen_before: string; violated_rules: string[]}; error: string | null;
  record_schema_version?: number; grammar_version?: string;
  challenge_rules?: ChallengeRuleRecord[]; challenge_progress_by_ply?: ChallengeProgressRecord[];
  black_challenge_progress_by_ply?: ChallengeProgressRecord[] | null;
};
export type Batch = {
  id: string; created_at: string; updated_at: string; status: string; completed_games: number;
  challenge: string; challenged_color: 'white' | 'black' | 'both' | 'neither'; white_agent: AgentConfig; black_agent: AgentConfig;
  game_count: number; seed: number | null; max_plies: number; games: GameRecord[];
  live_game?: GameRecord; live_games?: GameRecord[]; natural_language?: string;
  challenge_id?: string | null;
  original_prediction?: string; parser_checkpoint?: string;
  aggregate_results?: { white_wins: number; black_wins: number; draws: number; violations: number; incomplete_or_errors: number };
};
export type AnalysisPosition = { fen: string; turn: 'white' | 'black'; legal: string[]; compliant: string[];
  excluded: string[]; terminal: boolean; progress: ChallengeProgressRecord; black_progress: ChallengeProgressRecord | null };
export type AnalysisJob = { id: string; status: string; result?: SearchReport; error?: string };
export type MoveEstimate = { move: string; san: string; value: number; compliant: boolean; terminal: boolean;
  aggregateCount?: number; hasExcluded?: boolean };
export type MoveValueReport = { turn: 'white' | 'black'; moves: MoveEstimate[] };
