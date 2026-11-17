"""Independent deterministic Reward Machines compiled from top-level rules."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from chess_app.grammar.ast import Challenge, Rule
from chess_app.grammar.evaluator import TurnEvent, evaluate_expression


@dataclass(frozen=True, slots=True)
class RuleProgress:
    rule_id: str
    rule: Rule
    state: str
    failed: bool
    pending: bool
    satisfied: bool
    progress: tuple[tuple[str, Any], ...]
    reward: float = 0.0


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """The immutable result of applying an event to cloned machines."""
    event: TurnEvent
    before: tuple[RuleProgress, ...]
    after: tuple[RuleProgress, ...]
    violated_rules: tuple[Rule, ...]

    @property
    def would_fail(self) -> bool: return bool(self.violated_rules)


class RewardMachine:
    """A compact monitor; state transitions, not rewards, define correctness."""
    def __init__(self, rule: Rule, index: int):
        self.rule = rule
        self.rule_id = f"rule-{index}"
        self.reset()

    def reset(self) -> None:
        safety = {"FORBID", "BEFORE", "WHEN", "WITHIN_AFTER", "EACH_BLOCK"}
        self.failed = False
        self.satisfied = self.rule.kind in safety
        self.stage = 0
        self.prerequisite = False
        self.when_obligations: list[tuple[int, int]] = []
        self.deadlines: list[int] = []
        self.completed = False
        self.block_hit = False
        self.last_reward = 0.0
        self.finalized = False

    @property
    def initial_state(self) -> str:
        return "pending" if self.rule.kind in {"ACHIEVE", "AT_END", "WITHIN", "SEQUENCE"} else "active"

    @property
    def current_state(self) -> str:
        if self.failed: return "failed"
        if self.completed or (self.rule.kind == "ACHIEVE" and self.satisfied): return "satisfied"
        return "pending" if self.is_pending else "active"

    @property
    def is_pending(self) -> bool:
        return ((self.rule.kind in {"ACHIEVE", "AT_END", "WITHIN", "SEQUENCE"} and not self.satisfied)
                or bool(self.when_obligations or self.deadlines))

    def _state_key(self) -> tuple[Any, ...]:
        return (self.failed, self.satisfied, self.stage, self.prerequisite, tuple(self.when_obligations),
                tuple(self.deadlines), self.completed, self.block_hit, self.finalized)

    def _truth(self, argument: Any, event: TurnEvent) -> bool:
        return bool(evaluate_expression(argument, event))

    def transition(self, event: TurnEvent) -> RuleProgress:
        if self.failed or self.finalized:
            self.last_reward = 0.0
            return self.snapshot()
        before = self._state_key()
        kind, args = self.rule.kind, self.rule.args
        if kind == "FORBID":
            self.failed = self._truth(args[0], event)
        elif kind == "ACHIEVE":
            if not self.satisfied and self._truth(args[0], event):
                self.satisfied = self.completed = True
        elif kind == "AT_END":
            pass  # Evaluated once below when the event is terminal.
        elif kind == "BEFORE":
            prerequisite, guarded = self._truth(args[0], event), self._truth(args[1], event)
            if guarded and not self.prerequisite: self.failed = True
            if prerequisite: self.prerequisite = True
        elif kind == "SEQUENCE":
            hits = [self._truth(argument, event) for argument in args]
            if any(hits[self.stage + 1:]): self.failed = True
            elif self.stage < len(args) and hits[self.stage]:
                self.stage += 1
                self.completed = self.stage == len(args)
                if self.completed: self.satisfied = True
        elif kind == "WHEN":
            # Existing obligations are consumed only by the first future SELF
            # event. B on the triggering event cannot satisfy the new instance.
            trigger = self._truth(args[0], event)
            if self.when_obligations and event.actor == event.self_color:
                if not self._truth(args[1], event): self.failed = True
                self.when_obligations.clear()  # One B may satisfy all due instances.
            if trigger and not self.failed:
                next_self_turn = (event.player_turn_index + 1 if event.actor == event.self_color else
                                  1 + sum(prior.actor == event.self_color for prior in event.history))
                self.when_obligations.append((event.turn_index, next_self_turn))
        elif kind == "WITHIN":
            deadline = args[0].value
            if not self.satisfied and self._truth(args[1], event): self.satisfied = self.completed = True
            if event.turn_index >= deadline and not self.satisfied: self.failed = True
        elif kind == "WITHIN_AFTER":
            distance = args[0].value
            trigger, satisfaction = self._truth(args[1], event), self._truth(args[2], event)
            # A B at t+n is on time. Satisfy existing obligations, then expire
            # any remaining deadline, then create the current trigger's deadline.
            if self.deadlines and satisfaction:
                self.deadlines.clear()
                self.completed = True
            if any(event.turn_index >= deadline for deadline in self.deadlines): self.failed = True
            if trigger and not self.failed: self.deadlines.append(event.turn_index + distance)
        elif kind == "EACH_BLOCK":
            size, condition = args[0].value, args[1].expression
            if self._truth(condition, event): self.block_hit = True
            if event.turn_index % size == 0:
                if not self.block_hit: self.failed = True
                self.block_hit = False
        if event.terminal:
            self._finalize(event.winner, event)
        after = self._state_key()
        changed = before != after
        newly_failed = not before[0] and self.failed
        newly_completed = not before[6] and self.completed
        self.last_reward = -1.0 if newly_failed else (1.0 if newly_completed else (0.1 if changed else 0.0))
        return self.snapshot()

    def preview(self, event: TurnEvent) -> RuleProgress:
        clone = deepcopy(self)
        return clone.transition(event)

    def would_fail(self, event: TurnEvent) -> bool:
        return self.preview(event).failed

    def _finalize(self, winner: bool | None, event: TurnEvent | None) -> None:
        if self.finalized: return
        self.finalized = True
        kind = self.rule.kind
        if kind in {"ACHIEVE", "WITHIN", "SEQUENCE"} and not self.satisfied:
            self.failed = True
        elif kind == "AT_END":
            if event is not None and winner == event.self_color:
                self.satisfied = self._truth(self.rule.args[0], event)
                self.completed = self.satisfied
            self.failed = not self.satisfied
        elif kind in {"WHEN", "WITHIN_AFTER"} and self.is_pending:
            self.failed = True

    def finalize(self, winner: bool | None, event: TurnEvent | None) -> RuleProgress:
        if self.failed or self.finalized:
            self.last_reward = 0.0
            return self.snapshot()
        was_failed = self.failed
        self._finalize(winner, event)
        self.last_reward = -1.0 if not was_failed and self.failed else 0.0
        return self.snapshot()

    def snapshot(self) -> RuleProgress:
        progress: dict[str, Any] = {}
        if self.rule.kind == "SEQUENCE": progress = {"stage": self.stage, "total": len(self.rule.args)}
        elif self.rule.kind == "BEFORE": progress = {"prerequisite_satisfied": self.prerequisite}
        elif self.rule.kind == "WHEN":
            progress = {"obligation_count": len(self.when_obligations),
                        "trigger_plies": tuple(item[0] for item in self.when_obligations),
                        "next_self_turns": tuple(item[1] for item in self.when_obligations)}
        elif self.rule.kind == "WITHIN":
            progress = {"deadline": self.rule.args[0].value, "completed": self.satisfied}
        elif self.rule.kind == "WITHIN_AFTER": progress = {"deadlines": tuple(self.deadlines)}
        elif self.rule.kind == "EACH_BLOCK":
            progress = {"block_size": self.rule.args[0].value, "current_satisfied": self.block_hit}
        elif self.rule.kind in {"ACHIEVE", "AT_END"}: progress = {"completed": self.satisfied}
        return RuleProgress(self.rule_id, self.rule, self.current_state, self.failed, self.is_pending,
                            self.satisfied, tuple(progress.items()), self.last_reward)


class ChallengeMonitor:
    def __init__(self, challenge: Challenge):
        self.challenge = challenge
        self.machines = tuple(RewardMachine(rule, index + 1) for index, rule in enumerate(challenge.rules))

    def reset(self) -> None:
        for machine in self.machines: machine.reset()

    def transition(self, event: TurnEvent) -> tuple[RuleProgress, ...]:
        return tuple(machine.transition(event) for machine in self.machines)

    def preview(self, event: TurnEvent) -> PreviewResult:
        before = self.progress
        after = tuple(machine.preview(event) for machine in self.machines)
        violations = tuple(machine.rule for machine, old, new in zip(self.machines, before, after)
                           if not old.failed and new.failed)
        return PreviewResult(event, before, after, violations)

    def finalize(self, winner: bool | None, event: TurnEvent | None) -> tuple[RuleProgress, ...]:
        return tuple(machine.finalize(winner, event) for machine in self.machines)

    def immediate_violations(self, event: TurnEvent) -> tuple[Rule, ...]:
        return self.preview(event).violated_rules

    @property
    def failed_rules(self) -> tuple[Rule, ...]:
        return tuple(machine.rule for machine in self.machines if machine.failed)

    @property
    def progress(self) -> tuple[RuleProgress, ...]:
        return tuple(machine.snapshot() for machine in self.machines)

    @property
    def satisfied(self) -> bool:
        return not self.failed_rules and all(not progress.pending for progress in self.progress)


def compile_reward_machines(challenge: Challenge) -> ChallengeMonitor:
    return ChallengeMonitor(challenge)
