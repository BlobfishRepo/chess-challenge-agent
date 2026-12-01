"""Completed screens stream promptly; training replay keeps deterministic order."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from chess_app.mcts.parallel_games import GameCollector
from chess_app.mcts.run_budget import RunBudget


def test_screen_can_emit_finished_pair_while_first_pair_is_still_running():
    gate=Event()
    def task(index):
        if index==0:assert gate.wait(3.)
        return index*10
    collector=GameCollector(2);collector.stop=Event()
    with ThreadPoolExecutor(2) as pool:
        collector.executor=pool
        results=collector.run_tasks(task,[(0,),(1,)],budget=RunBudget(5.),ordered=False)
        try:
            assert next(results)==(1,10)
        finally:gate.set()
        assert list(results)==[(0,0)]


def test_default_emission_keeps_replay_in_request_order():
    gate=Event()
    def task(index):
        if index==0:assert gate.wait(3.)
        else:gate.set()
        return index*10
    collector=GameCollector(2);collector.stop=Event()
    with ThreadPoolExecutor(2) as pool:
        collector.executor=pool
        assert list(collector.run_tasks(task,[(0,),(1,)],budget=RunBudget(5.)))==[(0,0),(1,10)]
