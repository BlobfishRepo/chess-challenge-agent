"""Optional frozen 3/4-piece ordinary endgame advice and teacher data.

Tablebase capability is credited external knowledge, not neural learning. Never
filter constrained moves using orthodox tablebase claims. Actual RM/history
terminal results remain with ChessGame. No tablebase estimate becomes a solver
proof. Downloads are pinned and verified against upstream Git blob hashes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import urllib.request

import chess
import chess.syzygy


REPOSITORY='https://api.github.com/repos/niklasf/python-chess'


def download(output):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    def document(url):
        with urllib.request.urlopen(url,timeout=30) as response:return json.load(response)
    branch=document(REPOSITORY)['default_branch']
    commit=document(REPOSITORY+'/commits/'+branch)['sha']
    entries=document(REPOSITORY+'/contents/data/syzygy/regular?ref='+commit)
    entries=[r for r in entries if re.fullmatch(r'K[QRBNP]*vK[QRBNP]*\.rtb[wz]',r['name'])
        and len(r['name'].split('.')[0].replace('v',''))<=4]
    if not entries or sum(r['size'] for r in entries)>20_000_000:
        raise ValueError('Unexpected upstream 3/4-piece tablebase inventory')
    output.mkdir(parents=True,exist_ok=False)
    def fetch(row):
        name=row['name']
        url=f'https://raw.githubusercontent.com/niklasf/python-chess/{commit}/data/syzygy/regular/{name}'
        with urllib.request.urlopen(url,timeout=30) as response:data=response.read(2_000_001)
        blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if len(data)!=row['size'] or blob!=row['sha']:
            raise ValueError('Upstream tablebase verification failed: '+name)
        with (output/name).open('xb') as stream:stream.write(data)
        return {'name':name,'url':url,'bytes':len(data),'git_blob_sha1':blob,
            'sha256':hashlib.sha256(data).hexdigest()}
    with ThreadPoolExecutor(max_workers=8) as pool:files=list(pool.map(fetch,entries))
    manifest={'source':'https://github.com/niklasf/python-chess/tree/'+commit+'/data/syzygy/regular',
        'commit':commit,'credit':'Syzygy tablebases (Ronald de Man); upstream python-chess test data distribution',
        'scope':'Frozen ordinary 3/4-piece knowledge; not project-trained weights or RM outcome labels',
        'files':files}
    with (output/'manifest.json').open('x') as stream:json.dump(manifest,stream,indent=2)
    return manifest


_tables={}
def tables(directory):
    key=(os.getpid(),str(Path(directory).resolve()))
    if key not in _tables:
        root=Path(key[1]);manifest=json.loads((root/'manifest.json').read_text())
        for row in manifest['files']:
            path=root/row['name']
            if path.parent!=root or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Tablebase manifest verification failed')
        _tables[key]=chess.syzygy.open_tablebase(str(root),max_fds=80)
    return _tables[key]


def position_value(tablebase,board):
    if len(board.piece_map())>4 or board.castling_rights:return None
    try:
        wdl=tablebase.probe_wdl(board);dtz=tablebase.probe_dtz(board)
    except chess.syzygy.MissingTableError:return None
    # WDL assumes a fresh zeroing clock; rounded DTZ can be off by one. Skip
    # advice near that boundary instead of treating placement alone as enough.
    if abs(wdl)==2 and board.halfmove_clock+abs(dtz)+1>=100:return None
    return 0. if abs(wdl)<2 else (1. if wdl>0 else -1.)*(.98-.0005*min(abs(dtz),200))


def advice(tablebase,board,moves):
    """Return side-to-move static value and DTZ-ranked moves, with full history.

    Conservative WDL50 advice may underestimate wins with the controller's
    automatic 75-move rule. Immediate repetition/75-move draws are actual board
    outcomes and outrank abstract placement-only tablebase estimates.
    """
    if len(board.piece_map())>4 or board.castling_rights:return None
    value=position_value(tablebase,board)
    if value is None:return None
    try:
        rows=[];actor=board.turn
        for uci in moves:
            board.push_uci(uci)
            try:
                terminal=board.outcome(claim_draw=False)
                if terminal:
                    outcome=0 if terminal.winner is None else 2 if terminal.winner==actor else -2
                    distance=1 if outcome else 0
                else:
                    outcome=-tablebase.probe_wdl(board)
                    child_dtz=tablebase.probe_dtz(board)
                    distance=1 if board.halfmove_clock==0 else abs(child_dtz)+1
                rows.append((outcome,-distance if outcome>0 else distance if outcome<0 else 0,uci))
            finally:board.pop()
    except chess.syzygy.MissingTableError:return None
    peak=max((outcome,distance) for outcome,distance,_ in rows)
    best={move for outcome,distance,move in rows if (outcome,distance)==peak}
    return value,best


class EndgameEvaluator:
    def __init__(self,policy,directory):
        self.policy,self.directory=policy,str(directory)
        self.tablebase_hits=0

    @property
    def root_ply(self):return getattr(self.policy,'root_ply',None)

    @root_ply.setter
    def root_ply(self,value):self.policy.root_ply=value

    @property
    def nnue_prior_evaluations(self):return getattr(self.policy,'nnue_prior_evaluations',0)

    def evaluate(self,game,moves):
        priors,value=self.policy.evaluate(game,moves)
        # Orthodox move filtering cannot certify a temporal/challenge objective.
        if game.rules or len(game.board.piece_map())>4:return priors,value
        result=advice(tables(self.directory),game.board,moves)
        if result is None:return priors,value
        self.tablebase_hits+=1
        value,best=result
        total=sum(priors[move] for move in best)
        return ({move:(priors[move]/total if total else 1/len(best)) if move in best else 0.
                 for move in moves},value)

    def evaluate_value(self,game):
        if not game.rules and len(game.board.piece_map())<=4:
            value=position_value(tables(self.directory),game.board)
            if value is not None:
                self.tablebase_hits+=1
                return value
        callback=getattr(self.policy,'evaluate_value',None)
        return (callback(game) if callable(callback) else
                self.policy.evaluate(game,tuple(m.uci() for m in game.compliant_moves()))[1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',type=Path,required=True)
    args=parser.parse_args()
    result=download(args.download)
    print(json.dumps({'files':len(result['files']),'bytes':sum(r['bytes'] for r in result['files']),'commit':result['commit']}))
