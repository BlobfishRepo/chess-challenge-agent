"""Collect a round of independent games against a frozen policy snapshot."""
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from io import BytesIO
import os
import signal
from time import perf_counter


@dataclass(frozen=True)
class GameRequest:
    name: str
    grammar: str
    color: bool
    seed: int
    initial_fen: str | None = None
    history: tuple[str, ...] = ()


def request_game(request):
    from chess_app.core import ChessGame
    game = ChessGame(request.grammar, request.color, request.initial_fen)
    if game.rules and (request.initial_fen is not None or request.history):
        raise ValueError("Custom challenge games must begin with the full board and complete monitor history")
    for move in request.history:
        if game.is_over:
            raise ValueError("Curriculum prefix reached a terminal game")
        result = game.submit_move(move)
        if not result.committed:
            raise ValueError("Illegal curriculum prefix")
    if game.is_over:
        raise ValueError("Curriculum start must be nonterminal")
    return game


def freeze_model(model):
    """Serialize independent CPU weights, including non-tensor search settings."""
    import torch
    from chess_app.mcts_training.network import KnowledgePolicyValueNet, BlendedValuePolicyValueNet

    config = {}
    if isinstance(model, KnowledgePolicyValueNet):
        config.update(policy_scale=model.policy_scale, value_scale=model.value_scale)
    if isinstance(model, BlendedValuePolicyValueNet):
        config["value_neural_weight"] = model.value_neural_weight
        config["value_parameterization"] = model.value_parameterization
    stream = BytesIO()
    torch.save({"model_type": type(model).__name__, "model_config": config,
                "state_dict": {name: value.detach().cpu().clone()
                               for name, value in model.state_dict().items()}}, stream)
    return stream.getvalue()


def restore_model(snapshot, device):
    import torch
    from chess_app.mcts_training import network

    document = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
    model = getattr(network, document["model_type"])(**document["model_config"])
    model.load_state_dict(document["state_dict"])
    return model.to(device).eval()


_worker_stop = None


def _initialize_worker(stop):
    import torch

    global _worker_stop
    _worker_stop = stop
    # The parent relays scheduler/terminal signals through the control pipe.
    # Do not fork a CUDA context or multiply PyTorch's CPU thread pools.
    # Leave SIGTERM available for broken-worker cleanup.
    for name in ("SIGINT", "SIGUSR1"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _collect_worker(request, snapshot, config, device, max_plies, game_seconds,
                    deadline, forbidden_groups):
    try:
        return _play_game(request, snapshot, config, device, max_plies, game_seconds,
                          deadline, forbidden_groups)
    except Exception as error:
        # Some grammar exceptions need constructor arguments that pickle does
        # not preserve. Return a standard exception instead of breaking the pool
        # while trying to deserialize the original exception in the parent.
        raise RuntimeError(f"Game {request.name}, seed {request.seed}: {type(error).__name__}: {error}") from error


def _play_game(request, snapshot, config, device, max_plies, game_seconds,
               deadline, forbidden_groups):
    import torch
    from chess_app.core import ChessGame
    from chess_app.mcts_training.network import NeuralEvaluator
    from chess_app.mcts_training.search import MCTSAgent
    from chess_app.mcts_training.train import collect_game

    def stopped():
        return _worker_stop.is_set() or (deadline is not None and perf_counter() >= deadline)

    torch.manual_seed(request.seed)
    # A dispatched game may start after a deadline while workers are spawning.
    # Preserve an honest zero-ply cutoff without loading an unnecessary model.
    evaluator = None if stopped() else NeuralEvaluator(restore_model(snapshot, device), device=device)
    samples, record = collect_game(
        request_game(request), MCTSAgent(config, evaluator, seed=request.seed),
        max_plies=max_plies, seed=request.seed,
        max_seconds=min(game_seconds, max(0., deadline - perf_counter())) if deadline is not None else game_seconds,
        progress=False, knowledge=True, keep_cutoff_policy=True,
        stop_requested=stopped, forbidden_groups=forbidden_groups)
    record["worker_pid"] = os.getpid()
    return samples, record


class GameCollector:
    """Persistent spawned processes; only the parent writes replay and trains.

    Results are returned in scheduled order regardless of completion order. A
    round must drain before the next model snapshot or optimizer update.
    """

    def __init__(self, workers=1):
        if workers < 1:
            raise ValueError("game-workers must be positive")
        self.workers = workers
        self.executor = None
        self.stop = None

    def __enter__(self):
        if self.workers > 1:
            from chess_app.mcts_training.pipe_workers import PipeWorkers
            self.executor = PipeWorkers(self.workers, _initialize_worker)
            self.stop = self.executor.stop
            print(f"Parallel collector: {self.workers} spawned workers; pipe communication", flush=True)
        return self

    def __exit__(self, *_):
        if self.executor is not None:
            self.stop.set()
            self.executor.shutdown(wait=True, cancel_futures=True)

    def collect(self, model, config, requests, *, device, max_plies, game_seconds,
                budget, forbidden_groups, novelty_memory=None, novelty_weight=lambda: 0.):
        if self.workers == 1:
            from chess_app.core import ChessGame
            from chess_app.mcts_training.five_challenge import inference_evaluator
            from chess_app.mcts_training.search import MCTSAgent
            from chess_app.mcts_training.train import collect_game

            evaluator = inference_evaluator(model, device)
            for request in requests:
                if budget.training_done:
                    break
                agent = MCTSAgent(config, evaluator, seed=request.seed,
                                  novelty=novelty_memory, novelty_weight=novelty_weight())
                samples, record = collect_game(
                    request_game(request), agent,
                    max_plies=max_plies, seed=request.seed, max_seconds=budget.remaining(game_seconds),
                    progress=True, knowledge=True, keep_cutoff_policy=True,
                    stop_requested=lambda: budget.training_done, forbidden_groups=forbidden_groups)
                record["worker_pid"] = os.getpid()
                yield request, samples, record
            return
        if novelty_memory is not None or novelty_weight():
            raise ValueError("Parallel games require novelty-weight 0; shared novelty counts are sequential")
        if self.executor is None:
            raise RuntimeError("Use GameCollector as a context manager")
        if budget.training_done:
            return
        snapshot = freeze_model(model)
        requests = list(requests)
        tasks = [(request, snapshot, config, device, max_plies, game_seconds,
                  budget.deadline, forbidden_groups) for request in requests]
        for index, (samples, record) in self.run_tasks(_collect_worker, tasks, budget=budget):
            yield requests[index], samples, record

    def run_tasks(self, function, tasks, *, budget, label="Parallel games", ordered=True):
        """Run bounded tasks; replay remains ordered by default.

        Read-only playing screens may emit finished indexed tasks immediately
        so one long color pair does not hide already completed measurements.
        """
        tasks = list(tasks)
        if self.workers == 1:
            for index, task in enumerate(tasks):
                if budget.training_done:
                    break
                yield index, function(*task)
            return
        if self.executor is None:
            raise RuntimeError("Use GameCollector as a context manager")
        self.stop.clear()
        pending, completed = {}, {}
        submitted = emitted = 0
        next_status = perf_counter() + 30

        def submit():
            nonlocal submitted
            future = self.executor.submit(function, *tasks[submitted])
            pending[future] = submitted
            submitted += 1

        try:
            while submitted < min(self.workers, len(tasks)) and not budget.training_done:
                submit()
            while pending:
                if budget.training_done:
                    self.stop.set()
                ready, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                if perf_counter() >= next_status:
                    print(f"{label}: {emitted + len(completed)}/{len(tasks)} returned; "
                          f"{len(pending)} in flight; network frozen", flush=True)
                    next_status = perf_counter() + 30
                for future in ready:
                    index = pending.pop(future)
                    result = future.result()
                    if ordered:
                        completed[index] = result
                    else:
                        yield index, result
                        emitted += 1
                # Deterministic replay insertion and logs, even for stragglers.
                while emitted in completed:
                    yield emitted, completed.pop(emitted)
                    emitted += 1
                while submitted < len(tasks) and len(pending) < self.workers and not budget.training_done:
                    submit()
        finally:
            if pending:
                self.stop.set()
                for future in pending:
                    future.cancel()
