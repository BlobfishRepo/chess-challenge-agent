"""Create a separate, reproducible SF18 static-NNUE helper source tree.

Run on Linux with a pristine extracted sf_18 tree and the official sf_18 binary.
The generated external source remains GPLv3; retain its Copying.txt and AUTHORS.
This does not alter the downloaded source, binary or existing experiments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def prepare(source, output, engine):
    source, output, engine = map(lambda p: Path(p).resolve(), (source, output, engine))
    if output.exists():
        raise FileExistsError(output)
    if 'nn-c288c895ea92.nnue' not in (source/'src/evaluate.h').read_text():
        raise ValueError('Expected official Stockfish sf_18 sources')
    shutil.copytree(source, output)
    changes = {}
    def replace(name, old, new):
        path = output/'src'/name
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError(f'Unexpected upstream patch location: {name}')
        changes[name] = {'before': hashlib.sha256(text.encode()).hexdigest()}
        path.write_text(text.replace(old, new))
        changes[name]['after'] = hashlib.sha256(path.read_bytes()).hexdigest()
    replace('engine.h', '    void trace_eval() const;',
            '    void trace_eval() const;\n    int frozen_value() const;')
    replace('engine.cpp', 'void Engine::trace_eval() const {', '''// Project adapter: static big-network inference only; no search or optimism.
int Engine::frozen_value() const {
    static thread_local auto stack = std::make_unique<NN::AccumulatorStack>();
    static thread_local auto caches = std::make_unique<NN::AccumulatorCaches>(*networks);
    stack->reset();
    auto [psqt, positional] = networks->big.evaluate(pos, *stack, caches->big);
    return UCIEngine::to_cp(psqt + positional, pos);
}

void Engine::trace_eval() const {''')
    # Replace the go handler rather than making full engine search an option.
    path = output/'src/uci.cpp'
    text = path.read_text()
    begin = text.index('        else if (token == "go")')
    end = text.index('        else if (token == "position")', begin)
    old = text[begin:end]
    replace('uci.cpp', old, '''        else if (token == "go" || token == "bench" || token == BenchmarkCommand)
            sync_cout << "search_disabled" << sync_endl;
        else if (token == "frozen_eval")
            sync_cout << "frozen_value cp " << engine.frozen_value() << sync_endl;
''')
    big, small = (output/'src'/name for name in ('nn-c288c895ea92.nnue','nn-37f18f62d772.nnue'))
    result = subprocess.run([str(engine)], input=f'export_net {big} {small}\nquit\n',
                            text=True, capture_output=True, check=True, timeout=60)
    for path in (big, small):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not path.name.startswith('nn-'+digest[:12]):
            raise ValueError(f'Network hash mismatch: {path.name}')
    document = {'upstream': 'https://github.com/official-stockfish/Stockfish/tree/sf_18',
        'license': 'GPL-3.0-or-later; see external Copying.txt and AUTHORS',
        'engine_sha256': hashlib.sha256(engine.read_bytes()).hexdigest(),
        'networks': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (big,small)},
        'patches': changes, 'value': 'big NNUE psqt+positional, UCI centipawns, side to move; no search',
        'export_output': result.stdout[-1000:]}
    (output/'frozen-adapter.json').write_text(json.dumps(document,indent=2))
    return document


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--engine',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.source,args.output,args.engine),indent=2))
