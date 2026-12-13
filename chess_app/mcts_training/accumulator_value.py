"""Experimental independent piece-square value tower with incremental accumulators.

This is NNUE-inspired floating-point code, NOT Stockfish's HalfKAv2 network,
weights, quantized inference or a claim of equivalent strength. Search stays MCTS.
"""
from collections import OrderedDict

import chess
import torch
from torch import nn

from chess_app.rl.observations import METADATA_SIZE, MAX_REWARD_MACHINE_RULES, REWARD_MACHINE_FEATURES, RM_GLOBAL_SIZE


class FeatureAccumulator(nn.Module):
    """Contiguous feature vectors for sparse king-relative gathering/updating."""
    def __init__(self,features,width):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(features,width))
        self.bias=nn.Parameter(torch.zeros(width))
        nn.init.uniform_(self.weight,-.03,.03)


class AccumulatorValueNet(nn.Module):
    def __init__(self, width=128, *, grammar_features=False, head="scalar", parameterization="direct",king_relative=False,factorized=False,normalize_context=False):
        super().__init__()
        if width < 1 or head not in ("scalar","wdl"):
            raise ValueError("Positive width and scalar/wdl head required")
        if parameterization not in ("direct","heuristic_residual") or (head=="wdl" and parameterization!="direct"):
            raise ValueError("WDL requires direct parameterization")
        self.width = width
        self.grammar_features, self.head = grammar_features, head
        self.parameterization=parameterization
        self.king_relative=king_relative
        self.factorized=bool(factorized)
        self.normalize_context=bool(normalize_context)
        if factorized and not king_relative:
            raise ValueError("Feature factorization requires king-relative features")
        from chess_app.mcts_training.search import PIECE_VALUES
        scores=[]
        for color in (True,False):
            for piece in range(1,7):
                plane=[]
                for square in range(64):
                    center=3.5-(abs(chess.square_file(square)-3.5)+abs(chess.square_rank(square)-3.5))/2
                    advance=chess.square_rank(square) if color else 7-chess.square_rank(square)
                    position=.035*center if piece!=chess.KING else 0.
                    if piece==chess.PAWN:
                        position+=.025*advance
                    plane.append((1 if color else -1)*(PIECE_VALUES[piece]+position)/8.)
                scores.append(plane)
        self.register_buffer("heuristic_scores",torch.tensor(scores).reshape(1,12,8,8),persistent=False)
        self.pieces = FeatureAccumulator(49152,width) if king_relative else nn.Linear(768,width)
        if factorized:
            self.shared_pieces=nn.Embedding(768,width)
            nn.init.uniform_(self.shared_pieces.weight,-.03,.03)
            nn.init.uniform_(self.pieces.weight,-.001,.001)
        size = METADATA_SIZE + MAX_REWARD_MACHINE_RULES*REWARD_MACHINE_FEATURES + RM_GLOBAL_SIZE
        if grammar_features:
            self.grammar_embedding=nn.Embedding(256,8,padding_idx=0)
            self.grammar_encoder=nn.Sequential(nn.Conv1d(8,8,5,padding=2),nn.ReLU(),
                nn.AdaptiveMaxPool1d(4),nn.Flatten())
            size += 32
        self.context = nn.Sequential(nn.Linear(size, 32), nn.ReLU())
        self.output = nn.Sequential(nn.Linear(2*width+32, 64), nn.ReLU(), nn.Linear(64, 3 if head=="wdl" else 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    @staticmethod
    def reflected(board):
        # Swap colors and mirror ranks; files remain unchanged (castling geometry).
        return torch.cat([board[:,6:12].flip(2), board[:,:6].flip(2)], dim=1)

    @property
    def feature_table(self):
        return self.pieces.weight if self.king_relative else self.pieces.weight.t()

    def embeddings(self,ids):
        result=nn.functional.embedding(ids,self.feature_table)
        if self.factorized:
            result=result+self.shared_pieces(ids%768)
        return result

    def accumulators(self, board):
        if self.king_relative:
            def sparse(planes):
                flat=planes.flatten(1)
                rows,features=flat.nonzero(as_tuple=True)
                king=planes[:,5].flatten(1).argmax(1)
                ids=king[rows]*768+features
                embeddings=self.embeddings(ids)
                result=self.pieces.bias[None].expand(len(planes),-1).clone()
                return result.index_add(0,rows,embeddings)
            return sparse(board[:,:12]),sparse(self.reflected(board))
        white = self.pieces(board[:,:12].flatten(1))
        black = self.pieces(self.reflected(board).flatten(1))
        return white, black

    def accumulate_ids(self, ids):
        """Padded sparse feature batches for large offline value corpora."""
        embeddings=self.embeddings(ids.clamp_min(0))
        return (embeddings*(ids>=0)[...,None]).sum(1)+self.pieces.bias

    def logits(self, observations, white, black):
        turn = observations["metadata"][:,0:1].bool()
        actor, other = torch.where(turn, white, black), torch.where(turn, black, white)
        metadata=observations["metadata"]
        if self.normalize_context:
            metadata=metadata.clone()
            metadata[:,2:4]=torch.where(turn,observations["metadata"][:,2:4],observations["metadata"][:,4:6])
            metadata[:,4:6]=torch.where(turn,observations["metadata"][:,4:6],observations["metadata"][:,2:4])
            metadata[:,1]=(observations["metadata"][:,1]==observations["metadata"][:,0]).float()*(observations["rm_global"][:,0]>0)
            metadata[:,0]=1.
        context = torch.cat([metadata, observations["reward_machine"].flatten(1),
                             observations["rm_global"]], dim=1)
        if self.grammar_features:
            grammar=self.grammar_encoder(self.grammar_embedding(observations["grammar"].long()).transpose(1,2))
            context=torch.cat([context,grammar],dim=1)
        # RM features remain separate; the accumulator represents only placement.
        inputs = torch.cat([actor.clamp(0,1), other.clamp(0,1), self.context(context)], dim=1)
        return self.output(inputs)

    def finish(self, observations, white, black):
        logits=self.logits(observations,white,black)
        if self.head=="wdl":
            probabilities=logits.softmax(1)
            return probabilities[:,0]-probabilities[:,2]
        correction=logits.squeeze(-1)
        if self.parameterization=="heuristic_residual":
            base=(observations["board"][:,:12]*self.heuristic_scores).sum((1,2,3))
            base=base*(2*observations["metadata"][:,0]-1)
            correction=correction+base
        return correction.tanh()

    def outcome_loss(self, observations, targets):
        if self.head=="wdl":
            # Classes are win/draw/loss, always from the recorded actor's view.
            if not torch.all((targets==-1)|(targets==0)|(targets==1)):
                raise ValueError("WDL labels must be actual terminal outcomes")
            logits=self.logits(observations,*self.accumulators(observations["board"]))
            return nn.functional.cross_entropy(logits,(1-targets).long())
        return (self(observations)-targets).square().mean()

    def forward(self, observations):
        return self.finish(observations, *self.accumulators(observations["board"]))


def feature_ids(board, perspective, *, king_relative=False):
    king=board.king(perspective)
    if king_relative and king is None:
        raise ValueError("King-relative features require both kings")
    offset=((king if perspective else king ^ 56)*768) if king_relative else 0
    return frozenset(offset+(int(piece.color != perspective)*6+piece.piece_type-1)*64 +
                     (square if perspective else square ^ 56)
                     for square, piece in board.piece_map().items())


class AccumulatorCache:
    """Immutable-weight inference cache; one instance per evaluator/checkpoint.

    Position context (clocks, turn, RM state) is always recomputed. Only sparse
    placement sums are cached. Board changes include castling, promotion and EP.
    """
    def __init__(self, model, capacity=4096):
        if capacity < 1:
            raise ValueError("positive cache capacity required")
        self.model, self.capacity, self.cache = model, capacity, OrderedDict()
        self.full_refreshes = self.incremental_updates = 0
        self.versions = tuple(p._version for p in model.parameters())

    @torch.inference_mode()
    def get(self, board):
        if self.model.training or tuple(p._version for p in self.model.parameters()) != self.versions:
            raise RuntimeError("Accumulator cache requires unchanged eval-mode weights")
        key = board.board_fen()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][1]
        ids = tuple(feature_ids(board, color,king_relative=self.model.king_relative) for color in (True,False))
        parent = None
        if board.move_stack:
            previous = board.copy(stack=1)
            previous.pop()
            parent = self.cache.get(previous.board_fen())
        values = []
        for i, active in enumerate(ids):
            if parent is None:
                active_tensor=torch.tensor(sorted(active),device=self.model.pieces.weight.device)
                value = self.model.pieces.bias + self.model.embeddings(active_tensor).sum(0)
            else:
                old, accumulators = parent
                added, removed = sorted(active-old[i]), sorted(old[i]-active)
                value = accumulators[i].clone()
                if added:
                    value += self.model.embeddings(torch.tensor(added,device=value.device)).sum(0)
                if removed:
                    value -= self.model.embeddings(torch.tensor(removed,device=value.device)).sum(0)
            values.append(value)
        result = tuple(values)
        self.cache[key] = ids, result
        if parent is None:
            self.full_refreshes += 1
        else:
            self.incremental_updates += 1
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result
