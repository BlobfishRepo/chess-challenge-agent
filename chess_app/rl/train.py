"""Train challenge-conditioned masked PPO against a fixed baseline opponent."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from chess_app.agents.ppo_agent import CHECKPOINT_SCHEMA, PPOAgent, validate_checkpoint
from chess_app.rl.challenges import load_challenges
from chess_app.rl.env import ChallengeChessEnv
from chess_app.rl.evaluate import add_game_arguments, evaluate_agent, write_report
from chess_app.rl.features import ChessFeaturesExtractor
from chess_app.rl.opponents import make_opponent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_game_arguments(parser)
    parser.add_argument("--timesteps", type=int, default=100000, help="Total learner decisions, rounded to complete rollouts.")
    parser.add_argument("--output", type=Path, default=None, help="New run directory; existing directories are refused.")
    parser.add_argument("--resume", type=Path, help="Continue a compatible checkpoint into a NEW output directory.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--progress-reward-scale", type=float, default=0.05,
                        help="Potential-based structural RM progress shaping; 0 disables it.")
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=10000, help="Learner decisions between saves; 0 disables.")
    parser.add_argument("--eval-every", type=int, default=10000, help="Learner decisions between evaluations; 0 disables.")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Also used for final PPO and random-baseline evaluation.")
    args = parser.parse_args(argv)
    for name in ("timesteps", "num_envs", "n_steps", "batch_size", "n_epochs", "torch_threads", "eval_episodes"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    rollout_size = args.num_envs * args.n_steps
    if args.batch_size < 2 or rollout_size < 2 or rollout_size % args.batch_size:
        parser.error("rollout size (num-envs * n-steps) must be >= 2 and divisible by batch-size >= 2")
    if args.learning_rate <= 0 or not 0 < args.gamma <= 1 or args.ent_coef < 0 or args.progress_reward_scale < 0:
        parser.error("learning-rate must be positive, gamma in (0, 1], and ent-coef nonnegative")
    if args.eval_every < 0 or args.checkpoint_every < 0:
        parser.error("evaluation and checkpoint intervals cannot be negative")
    torch.set_num_threads(args.torch_threads)
    try:
        challenges = load_challenges(args.challenge, args.rules_file)
        env_kwargs = dict(challenges=challenges, learner_color=args.color, opponent_kind=args.opponent,
                          max_steps=args.max_steps, fen=args.fen,
                          progress_reward_scale=args.progress_reward_scale, progress_discount=args.gamma)
        # Fail before creating a run if the chosen setup has no initial decision.
        probe = ChallengeChessEnv(**env_kwargs)
        try:
            colors = ("white", "black") if args.color == "random" else (args.color,)
            for index in range(len(challenges)):
                for color in colors:
                    probe.reset(seed=args.seed, options={"challenge_index": index, "learner_color": color})
        finally:
            probe.close()
        output = args.output or Path("runs") / datetime.now(timezone.utc).strftime("ppo-%Y%m%d-%H%M%S-%f")
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    configuration = {
        "schema": CHECKPOINT_SCHEMA, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "numpy", "gymnasium", "stable-baselines3", "sb3-contrib", "chess")},
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "challenges": [{"name": c.name, "text": c.text} for c in challenges],
    }
    write_report(output / "configuration.json", configuration)
    env = DummyVecEnv([lambda: Monitor(ChallengeChessEnv(**env_kwargs)) for _ in range(args.num_envs)])
    env.seed(args.seed)
    eval_env = Monitor(ChallengeChessEnv(**env_kwargs))
    eval_env.reset(seed=args.seed + 10000)
    model = None
    try:
        if args.resume:
            model = MaskablePPO.load(args.resume, env=env, device=args.device, seed=args.seed,
                                     learning_rate=args.learning_rate, n_steps=args.n_steps,
                                     batch_size=args.batch_size, n_epochs=args.n_epochs,
                                     gamma=args.gamma, ent_coef=args.ent_coef)
            validate_checkpoint(model)
        else:
            model = MaskablePPO(
                "MultiInputPolicy", env, seed=args.seed, device=args.device,
                learning_rate=args.learning_rate, gamma=args.gamma, ent_coef=args.ent_coef,
                n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
                policy_kwargs={"features_extractor_class": ChessFeaturesExtractor,
                               "normalize_images": False, "net_arch": {"pi": [128], "vf": [128]}},
                verbose=1,
            )
            model.chess_schema = dict(CHECKPOINT_SCHEMA)
        model.set_logger(configure(str(output), ["stdout", "csv"]))
        callbacks = []
        if args.checkpoint_every:
            callbacks.append(CheckpointCallback(save_freq=max(args.checkpoint_every // args.num_envs, 1),
                                                save_path=str(output / "checkpoints"), name_prefix="ppo"))
        if args.eval_every:
            callbacks.append(MaskableEvalCallback(eval_env, eval_freq=max(args.eval_every // args.num_envs, 1),
                                                  n_eval_episodes=args.eval_episodes, deterministic=True,
                                                  best_model_save_path=str(output / "best"), log_path=str(output / "eval")))
        print(f"Run directory: {output.resolve()}")
        model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not bool(args.resume))
        model.save(output / "final_model.zip")
        eval_kwargs = dict(challenges=challenges, episodes=args.eval_episodes, seed=args.seed + 10000,
                           learner_color=args.color, opponent_kind=args.opponent,
                           max_steps=args.max_steps, fen=args.fen,
                           progress_reward_scale=args.progress_reward_scale, progress_discount=args.gamma)
        report = {
            "configuration": configuration,
            "ppo": evaluate_agent(PPOAgent(model), **eval_kwargs),
            "random_baseline": evaluate_agent(make_opponent("random", args.seed + 10000), **eval_kwargs),
        }
        write_report(output / "evaluation.json", report)
        print(json.dumps({name: report[name]["summary"] for name in ("ppo", "random_baseline")}, indent=2))
    except KeyboardInterrupt:
        if model is not None:
            model.save(output / "interrupted_model.zip")
            print(f"Interrupted checkpoint saved to {output / 'interrupted_model.zip'}")
        return 130
    finally:
        env.close()
        eval_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
