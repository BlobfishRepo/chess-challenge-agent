"""Reproducible games for PPO, random, or material agents, with JSON results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from chess_app.core import MoveSelector
from chess_app.rl.challenges import PRESETS, ChallengeSpec, load_challenges
from chess_app.rl.encoding import encode_move
from chess_app.rl.env import ChallengeChessEnv
from chess_app.rl.opponents import make_opponent


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(episode["outcome"] for episode in episodes)
    completed = outcomes["win"] + outcomes["loss"] + outcomes["draw"]
    return {
        "games": len(episodes), "completed_games": completed,
        "wins": outcomes["win"], "losses": outcomes["loss"], "draws": outcomes["draw"],
        "truncated": outcomes["truncated"],
        "win_rate_all_games": outcomes["win"] / len(episodes) if episodes else None,
        "score_completed_games": (outcomes["win"] + 0.5 * outcomes["draw"]) / completed if completed else None,
        "termination_reasons": dict(Counter(episode["reason"] for episode in episodes)),
        "opponent_triggered_violations": sum(episode["violation_actor"] == "opponent" for episode in episodes),
        "mean_plies": sum(episode["plies"] for episode in episodes) / len(episodes) if episodes else None,
    }


def evaluate_agent(
    agent: MoveSelector,
    challenges: tuple[ChallengeSpec, ...],
    *,
    episodes: int = 20,
    seed: int = 10000,
    learner_color: str = "random",
    opponent_kind: str = "random",
    max_steps: int = 200,
    fen: str | None = None,
    progress_reward_scale: float = 0.05,
    progress_discount: float = 0.995,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = ChallengeChessEnv(challenges, learner_color=learner_color, opponent_kind=opponent_kind,
                            max_steps=max_steps, fen=fen, progress_reward_scale=progress_reward_scale,
                            progress_discount=progress_discount)
    records: list[dict[str, Any]] = []
    try:
        for episode in range(episodes):
            # Adjacent games use the same challenge with opposite learner colors.
            index = (episode // 2 if learner_color == "random" else episode) % len(challenges)
            color = ("white" if episode % 2 == 0 else "black") if learner_color == "random" else learner_color
            episode_seed = seed + episode
            _, info = env.reset(seed=episode_seed, options={"challenge_index": index, "learner_color": color})
            reward = 0.0
            while True:
                move = agent.choose_move(env.game.snapshot())
                _, step_reward, terminated, truncated, info = env.step(encode_move_from_uci(move))
                reward += step_reward
                if terminated or truncated:
                    break
            records.append({**info, "seed": episode_seed, "reward": reward})
    finally:
        env.close()
    return {
        "summary": summarize(records),
        "by_challenge": {challenge.name: summarize([r for r in records if r["challenge"] == challenge.name])
                         for challenge in challenges},
        "episodes": records,
    }


def encode_move_from_uci(uci: str) -> int:
    import chess

    return encode_move(chess.Move.from_uci(uci))


def add_game_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--challenge", action="append", choices=sorted(PRESETS),
                        help="Repeat to sample multiple presets; default: no_queen.")
    parser.add_argument("--rules-file", type=Path, action="append",
                        help="UTF-8 file containing one canonical CHALLENGE(...); repeat for multiple files.")
    parser.add_argument("--color", choices=("white", "black", "random"), default="random",
                        help="Learner color; evaluation alternates colors when random.")
    parser.add_argument("--opponent", choices=("random", "material"), default="random")
    parser.add_argument("--max-steps", type=int, default=200, help="Learner decisions per episode before truncation.")
    parser.add_argument("--fen", help="Optional valid starting FEN.")


def write_report(path: Path, report: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_game_arguments(parser)
    parser.add_argument("--agent", choices=("ppo", "random", "material"), default="ppo")
    parser.add_argument("--model", type=Path, help="Saved .zip checkpoint (required for --agent ppo).")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write full report to a new JSON file; never overwrite.")
    args = parser.parse_args(argv)
    if args.agent == "ppo" and args.model is None:
        parser.error("--model is required for --agent ppo")
    if args.agent != "ppo" and args.model is not None:
        parser.error("--model can only be used with --agent ppo")
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    if args.output is not None and args.output.exists():
        parser.error("--output already exists; choose a new report path")
    try:
        challenges = load_challenges(args.challenge, args.rules_file)
        if args.agent == "ppo":
            import torch
            from chess_app.agents.ppo_agent import PPOAgent

            torch.set_num_threads(args.torch_threads)
            agent = PPOAgent.load(args.model, device=args.device)
        else:
            agent = make_opponent(args.agent, args.seed)
        report = evaluate_agent(agent, challenges, episodes=args.episodes, seed=args.seed,
                                learner_color=args.color, opponent_kind=args.opponent,
                                max_steps=args.max_steps, fen=args.fen)
        report["configuration"] = {"agent": args.agent, "model": str(args.model) if args.model else None,
                                   "opponent": args.opponent, "seed": args.seed, "color": args.color,
                                   "max_steps": args.max_steps, "fen": args.fen,
                                   "challenges": [{"name": c.name, "text": c.text} for c in challenges]}
        if args.output is not None:
            write_report(args.output, report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"summary": report["summary"], "by_challenge": report["by_challenge"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
