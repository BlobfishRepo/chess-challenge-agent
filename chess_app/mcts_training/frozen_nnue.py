"""Frozen pretrained Stockfish NNUE board value, queried without engine search.

Requires the separately built, attributed sf_18 frozen_eval helper. This module
never sends go, requests a PV, or substitutes Stockfish moves for our MCTS.
Ordinary board value is not a learned reward-machine outcome prediction.
"""
import atexit
from collections import OrderedDict
import math
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
from threading import Thread


class StaticNNUE:
    def __init__(self, executable, timeout=15., cache_size=32768):
        self.executable=str(Path(executable).resolve())
        self.timeout,self.cache_size=timeout,cache_size
        self.cache=OrderedDict()
        self.process=subprocess.Popen([self.executable],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
        self.lines=Queue()
        def read():
            for line in self.process.stdout:self.lines.put(line.strip())
            self.lines.put(None)
        self.reader=Thread(target=read,daemon=True);self.reader.start()
        try:
            self.process.stdin.write('isready\n');self.process.stdin.flush()
            self._until('readyok')
        except BaseException:
            self.close();raise
        atexit.register(self.close)

    def _until(self,prefix):
        from time import monotonic
        deadline=monotonic()+self.timeout
        while True:
            try:line=self.lines.get(timeout=max(.001,deadline-monotonic()))
            except Empty:raise TimeoutError('Static NNUE helper did not reply') from None
            if line is None:raise RuntimeError('Static NNUE helper exited')
            if line.startswith(prefix):return line
            if monotonic()>=deadline:raise TimeoutError('Static NNUE helper protocol timeout')

    def centipawns(self,board):
        if not board.is_valid():raise ValueError('NNUE requires a valid ordinary chess board')
        fen=board.fen()
        if fen in self.cache:
            self.cache.move_to_end(fen);return self.cache[fen]
        self.process.stdin.write(f'position fen {fen}\nfrozen_eval\n')
        self.process.stdin.flush()
        line=self._until('frozen_value cp ')
        score=int(line.removeprefix('frozen_value cp '))
        self.cache[fen]=score
        if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return score

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('quit\n');self.process.stdin.flush()
                self.process.wait(timeout=2.)
            except (BrokenPipeError,OSError,subprocess.TimeoutExpired):
                self.process.kill();self.process.wait(timeout=2.)
        if self.process.stdin:self.process.stdin.close()
        if self.process.stdout:self.process.stdout.close()


_services={}
def service(executable):
    key=(os.getpid(),str(Path(executable).resolve()))
    if key not in _services:_services[key]=StaticNNUE(key[1])
    return _services[key]


def bounded_value(cp,scale=400.):
    if not math.isfinite(scale) or scale<=0:raise ValueError('Value scale must be positive')
    # Smooth monotone CP proxy preserves gradients between won positions; only
    # authoritative game terminal outcomes receive exactly +/-1.
    return .98*(2/math.pi)*math.atan(cp/scale)


def add_prior_arguments(parser,*,parent=False):
    parser.add_argument('--nnue-prior-weight',type=float,default=0.)
    parser.add_argument('--nnue-prior-temperature',type=float,default=.1)
    if parent:parser.add_argument('--parent-nnue-prior-weight',type=float)


def prior_options(options,*,parent=False):
    weight=options.get('parent_nnue_prior_weight') if parent else None
    if weight is None:weight=options.get('nnue_prior_weight',0.)
    temperature=options.get('nnue_prior_temperature',.1)
    if not math.isfinite(weight) or not 0<=weight<=1 or not math.isfinite(temperature) or temperature<=0:
        raise ValueError('Finite NNUE prior weight in [0,1] and positive temperature required')
    return {'prior_weight':weight,'prior_temperature':temperature}


class FrozenNNUEEvaluator:
    def __init__(self,policy,executable,scale=400.,*,prior_weight=0.,prior_temperature=.1):
        bounded_value(0,scale)
        self.policy,self.executable,self.scale=policy,str(executable),scale
        prior_options({'nnue_prior_weight':prior_weight,'nnue_prior_temperature':prior_temperature})
        self.prior_weight,self.prior_temperature=prior_weight,prior_temperature
        self.nnue_prior_evaluations=0

    @property
    def root_ply(self):return getattr(self.policy,'root_ply',None)

    @root_ply.setter
    def root_ply(self,value):self.policy.root_ply=value

    def evaluate(self,game,moves):
        priors,_=self.policy.evaluate(game,moves)
        if self.prior_weight and len(game._history)==self.root_ply:
            from chess_app.mcts_training.state import clone_game,terminal_value
            scores={}
            for move in moves:
                child=clone_game(game)
                result=child.submit_move(move)
                if not result.committed:raise RuntimeError('NNUE prior received noncompliant move')
                value=terminal_value(child,game.board.turn) if child.is_over else -self.evaluate_value(child)
                scores[move]=(1-self.prior_weight)*math.log(max(priors[move],1e-30))+self.prior_weight*value/self.prior_temperature
                self.nnue_prior_evaluations+=1
            peak=max(scores.values());weights={move:math.exp(score-peak) for move,score in scores.items()}
            total=sum(weights.values());priors={move:weight/total for move,weight in weights.items()}
        return priors,self.evaluate_value(game)

    def evaluate_value(self,game):
        return bounded_value(service(self.executable).centipawns(game.board),self.scale)
