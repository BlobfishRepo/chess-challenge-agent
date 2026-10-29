"""Independent deterministic Reward Machines compiled from top-level rules."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from chess_app.grammar.ast import Challenge, Rule
from chess_app.grammar.evaluator import TurnEvent, evaluate_expression
from chess_app.grammar.serializer import rule_text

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

class RewardMachine:
    """A compact monitor; state transitions, not rewards, define correctness."""
    def __init__(self, rule: Rule, index: int):
        self.rule=rule; self.rule_id=f"rule-{index}"; self.reset()
    def reset(self)->None:
        self.failed=False; self.satisfied=self.rule.kind in {"FORBID","BEFORE","SEQUENCE","WHEN","EACH_BLOCK"}
        self.stage=0; self.prerequisite=False; self.pending_turn=False; self.deadlines:list[int]=[]
        self.completed=False; self.block_hit=False; self.last_reward=0.0
    @property
    def initial_state(self)->str: return "pending" if self.rule.kind in {"ACHIEVE","AT_END","WITHIN","WITHIN_AFTER"} else "active"
    @property
    def current_state(self)->str:
        if self.failed: return "failed"
        if self.completed or (self.rule.kind=="ACHIEVE" and self.satisfied): return "satisfied"
        return "pending" if self.is_pending else "active"
    @property
    def is_pending(self)->bool:
        return (self.rule.kind in {"ACHIEVE","AT_END","WITHIN"} and not self.satisfied) or bool(self.pending_turn or self.deadlines)
    def _truth(self,arg,event): return bool(evaluate_expression(arg,event))
    def transition(self,event:TurnEvent)->RuleProgress:
        if self.failed: self.last_reward=0.0; return self.snapshot()
        before=(self.stage,self.prerequisite,self.pending_turn,tuple(self.deadlines),self.satisfied,self.block_hit)
        kind=self.rule.kind; args=self.rule.args
        if kind=="FORBID":
            if self._truth(args[0],event): self.failed=True
        elif kind=="ACHIEVE":
            if not self.satisfied and self._truth(args[0],event): self.satisfied=True; self.completed=True
        elif kind=="AT_END":
            if event.terminal and event.winner==event.self_color:
                self.satisfied=self._truth(args[0],event); self.completed=self.satisfied; self.failed=not self.satisfied
        elif kind=="BEFORE":
            a,b=self._truth(args[0],event),self._truth(args[1],event)
            if b and not self.prerequisite: self.failed=True
            if a: self.prerequisite=True
        elif kind=="SEQUENCE":
            hits=[self._truth(arg,event) for arg in args]
            if any(hits[self.stage+1:]): self.failed=True
            elif self.stage<len(args) and hits[self.stage]:
                self.stage+=1; self.completed=self.stage==len(args)
        elif kind=="WHEN":
            trigger=self._truth(args[0],event)
            if self.pending_turn and event.actor==event.self_color:
                if not self._truth(args[1],event): self.failed=True
                self.pending_turn=False
            if trigger and not self.failed: self.pending_turn=True
        elif kind=="WITHIN":
            n=args[0].value
            if not self.satisfied and self._truth(args[1],event): self.satisfied=True; self.completed=True
            if event.turn_index>=n and not self.satisfied: self.failed=True
        elif kind=="WITHIN_AFTER":
            n=args[0].value
            if self.deadlines and self._truth(args[2],event): self.deadlines=[]; self.completed=True
            if any(event.turn_index>=deadline for deadline in self.deadlines): self.failed=True
            if self._truth(args[1],event): self.deadlines.append(event.turn_index+n)
        elif kind=="EACH_BLOCK":
            n=args[0].value; condition=args[1].expression
            if self._truth(condition,event): self.block_hit=True
            if event.turn_index%n==0:
                if not self.block_hit: self.failed=True
                self.block_hit=False
        if event.terminal:
            if kind=="ACHIEVE" and not self.satisfied: self.failed=True
            if kind in {"WHEN","WITHIN_AFTER"} and self.is_pending: self.failed=True
        after=(self.stage,self.prerequisite,self.pending_turn,tuple(self.deadlines),self.satisfied,self.block_hit)
        self.last_reward=-1.0 if self.failed else (1.0 if self.completed and before!=after else (0.1 if before!=after else 0.0))
        return self.snapshot()
    def would_fail(self,event:TurnEvent)->bool:
        clone=deepcopy(self); clone.transition(event); return clone.failed
    def finalize(self,winner:bool|None,event:TurnEvent|None)->RuleProgress:
        if self.failed: return self.snapshot()
        if self.rule.kind=="ACHIEVE" and not self.satisfied: self.failed=True
        elif self.rule.kind=="AT_END" and event is not None and winner==event.self_color:
            self.satisfied=self._truth(self.rule.args[0],event); self.completed=self.satisfied; self.failed=not self.satisfied
        elif self.rule.kind in {"WHEN","WITHIN_AFTER"} and self.is_pending: self.failed=True
        self.last_reward=-1.0 if self.failed else 0.0
        return self.snapshot()
    def snapshot(self)->RuleProgress:
        progress={}
        if self.rule.kind=="SEQUENCE": progress={"stage":self.stage,"total":len(self.rule.args)}
        elif self.rule.kind=="BEFORE": progress={"prerequisite_satisfied":self.prerequisite}
        elif self.rule.kind=="WHEN": progress={"obligation_pending":self.pending_turn}
        elif self.rule.kind=="WITHIN": progress={"deadline":self.rule.args[0].value,"completed":self.satisfied}
        elif self.rule.kind=="WITHIN_AFTER": progress={"deadlines":tuple(self.deadlines)}
        elif self.rule.kind=="EACH_BLOCK": progress={"block_size":self.rule.args[0].value,"current_satisfied":self.block_hit}
        elif self.rule.kind in {"ACHIEVE","AT_END"}: progress={"completed":self.satisfied}
        return RuleProgress(self.rule_id,self.rule,self.current_state,self.failed,self.is_pending,self.satisfied,tuple(progress.items()),self.last_reward)

class ChallengeMonitor:
    def __init__(self,challenge:Challenge): self.challenge=challenge; self.machines=tuple(RewardMachine(r,i+1) for i,r in enumerate(challenge.rules))
    def reset(self)->None:
        for machine in self.machines: machine.reset()
    def transition(self,event:TurnEvent)->tuple[RuleProgress,...]: return tuple(m.transition(event) for m in self.machines)
    def finalize(self,winner:bool|None,event:TurnEvent|None)->tuple[RuleProgress,...]: return tuple(m.finalize(winner,event) for m in self.machines)
    def immediate_violations(self,event:TurnEvent)->tuple[Rule,...]:
        return tuple(m.rule for m in self.machines if m.rule.kind=="FORBID" and m.would_fail(event))
    @property
    def failed_rules(self)->tuple[Rule,...]: return tuple(m.rule for m in self.machines if m.failed)
    @property
    def progress(self)->tuple[RuleProgress,...]: return tuple(m.snapshot() for m in self.machines)
    @property
    def satisfied(self)->bool: return not self.failed_rules and all(not p.pending for p in self.progress)

def compile_reward_machines(challenge:Challenge)->ChallengeMonitor: return ChallengeMonitor(challenge)
