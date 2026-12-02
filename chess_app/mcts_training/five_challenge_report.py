"""Create-only, torch-free plots and a concise report for five-challenge runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from chess_app.mcts_training.reporting import plotting_available
from chess_app.mcts_training.five_challenge_live import step_reports


def challenge_series(initial, rows):
    """Fixed development positions only; probabilities are not game win rates."""
    points=[]
    updates=0
    for step, measurement, increment in [(0,initial,0)]+[
            (row['step'],row['validation_policy'],row['losses']['updates']) for row in rows]:
        updates+=increment
        for challenge in sorted({case['challenge'] for case in measurement['cases']}):
            cases=[case for case in measurement['cases'] if case['challenge']==challenge]
            points.append({'step':step,'optimizer_updates':updates,'challenge':challenge,
                           'positions':len(cases),
                           'proven_move_probability':statistics.mean(c['witness_probability'] for c in cases),
                           'proven_line_agreement':statistics.mean(c['witness_agreement'] for c in cases)})
    return points


def export(run, output):
    plotting_available()
    import matplotlib.pyplot as plt
    run, output = Path(run), Path(output)
    protocol = json.loads((run / 'protocol.json').read_text(encoding='utf-8'))
    initial = json.loads((run / 'initial_validation.json').read_text(encoding='utf-8'))
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in step_reports(run)]
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8')) if (run / 'summary.json').exists() else None
    from chess_app.mcts_training.reporting import load_run, dashboard_html
    live = load_run(run)
    mcts = summary if summary and 'final_mcts_test_games' in summary else (
        json.loads((run/'mcts-comparison.json').read_text(encoding='utf-8')) if (run/'mcts-comparison.json').exists() else None)
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'figure.dpi': 130, 'savefig.dpi': 180, 'font.size': 10})
    figures = []

    def save(fig, name):
        fig.tight_layout()
        for suffix in ('png','svg','pdf'):
            fig.savefig(output / f'{name}.{suffix}', bbox_inches='tight')
        plt.close(fig)
        figures.append(name)

    steps = [r['step'] for r in rows]
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(steps, [r['losses']['policy_loss'] for r in rows], 'o-', markersize=3)
    ax.set(xlabel='Optimization round', ylabel='Policy cross entropy', title='Policy training loss (training data only)')
    save(fig, 'training_loss')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for key, label in (('training_policy','Training'),('validation_policy','Development')):
        prefix = [initial['witness_nll']] if key == 'validation_policy' else []
        xs = [0]+steps if prefix else steps
        axes[0].plot(xs, prefix+[r[key]['witness_nll'] for r in rows], 'o-', label=label, markersize=3)
        prefix = [initial['witness_agreement']] if key == 'validation_policy' else []
        xs = [0]+steps if prefix else steps
        axes[1].plot(xs, prefix+[r[key]['witness_agreement'] for r in rows], 'o-', label=label, markersize=3)
    axes[0].set(xlabel='Optimization round', ylabel='Negative log probability of proven move', title='Fixed position sets; lower is better')
    axes[1].set(xlabel='Optimization round', ylabel='Proven-line agreement', ylim=(0,1), title='Network only; no tree search')
    for ax in axes: ax.legend()
    save(fig,'policy_learning')
    for metric, name, ylabel in [('witness_nll','fixed_policy_error','Proven-move NLL (nats)'),
                                  ('witness_agreement','proven_move_agreement','Proven-move agreement')]:
        fig, ax = plt.subplots(figsize=(7,4))
        ax.plot(steps, [r['training_policy'][metric] for r in rows], label='Fixed training reference')
        ax.plot([0]+steps, [initial[metric]]+[r['validation_policy'][metric] for r in rows], label='Development')
        ax.set(xlabel='Optimization round', ylabel=ylabel, title='Network only; fixed position sets')
        if metric == 'witness_agreement': ax.set_ylim(0,1)
        ax.legend()
        save(fig,name)
    metrics = live['iterations']
    fig, ax = plt.subplots(figsize=(7,4))
    for key, label in [('completed','Completed'),('cutoffs','Cutoff')]:
        ax.plot(steps, [r[key] for r in metrics], label=label)
    ax.set(xlabel='Optimization round', ylabel='Game attempts', title='Self-play completion; cutoffs are unresolved')
    ax.legend()
    save(fig,'selfplay_completion')
    fig, ax = plt.subplots(figsize=(7,4))
    for key, label in [('selfplay_seconds','Self-play'),('optimization_seconds','Optimization'),('probe_seconds','Probes')]:
        ax.plot(steps, [r[key] for r in metrics], label=label)
    ax.set(xlabel='Optimization round', ylabel='Wall seconds', title='Measured phase time; missing legacy timings remain missing')
    ax.legend()
    save(fig,'phase_time')
    if metrics:
        with (output/'round_metrics.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    detail=challenge_series(initial,rows)
    fig,ax=plt.subplots(figsize=(9,4.8))
    from matplotlib.ticker import PercentFormatter
    for challenge in protocol['challenges']:
        points=[p for p in detail if p['challenge']==challenge['name']]
        ax.plot([p['optimizer_updates'] for p in points],
                [p['proven_move_probability'] for p in points],
                'o-',markersize=3,label=challenge['name'])
    ax.set(xlabel='Cumulative optimizer updates',ylabel='Mean probability assigned to a proven winning move',
           title='Five challenges: fixed development positions, network only',ylim=(0,None))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=2)
    ax.grid(alpha=.2)
    save(fig,'challenge_learning')
    with (output/'challenge_learning.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    qrows = [(0,json.loads((run/'q-initial.json').read_text()))]
    qrows += [(r['step'],r['q_probes']) for r in rows if 'q_probes' in r]
    fig, ax = plt.subplots(figsize=(8,4.5))
    for challenge in protocol['challenges']:
        values = [(step,next(p for p in probes if p['challenge']==challenge['name'])['selected_q']) for step,probes in qrows]
        ax.plot([s for s,q in values],[q for s,q in values],'o-',markersize=3,label=challenge['name'])
    ax.set(xlabel='Optimization round',ylabel='Selected-action search Q = W/N',ylim=(-1.05,1.05),
           title='Fixed development probes and search budgets; not TD Q-learning')
    ax.legend(ncol=2)
    save(fig,'search_q')
    episodes = [(r['step'],e) for r in rows for e in r['episodes']]
    if episodes:
        rounds = sorted({s for s,e in episodes})
        fig, axes = plt.subplots(1,2,figsize=(11,4))
        completed_means=[]
        for step in rounds:
            returns = [e['reward_diagnostics']['terminal_return'] for s,e in episodes if s==step and e['outcome']=='completed']
            completed_means.append(statistics.mean(returns) if returns else float('nan'))
        axes[0].plot(rounds,completed_means,'o-')
        axes[0].set(xlabel='Optimization round',ylabel='Mean challenged-player terminal return',ylim=(-1.05,1.05),title='Completed self-play episodes only')
        for outcome in ('completed','truncated'):
            axes[1].plot(rounds,[sum(e['outcome']==outcome for s,e in episodes if s==step) for step in rounds],'o-',label=outcome)
        axes[1].set(xlabel='Optimization round',ylabel='Episode count',title='Unfinished episodes have no outcome labels')
        axes[1].legend()
        save(fig,'selfplay_returns')
        # Keep individual games visible. Smooth only recorded returns; cutoffs
        # remain missing outcomes and are counted in the separate completion curve.
        window=10
        rolling=[]
        for i in range(len(episodes)):
            recent=[e for _,e in episodes[max(0,i-window+1):i+1]]
            returns=[e['reward_diagnostics']['terminal_return'] for e in recent if e['outcome']=='completed']
            rolling.append({'attempt':i+1,'window_attempts':len(recent),'completed':len(returns),
                            'mean_completed_return':statistics.mean(returns) if len(returns)>=3 else None,
                            'completion_fraction':len(returns)/len(recent)})
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        completed=[(i+1,e['reward_diagnostics']['terminal_return']) for i,(_,e) in enumerate(episodes) if e['outcome']=='completed']
        axes[0].scatter([i for i,r in completed],[r for i,r in completed],alpha=.3,label='Individual completed game')
        axes[0].plot([r['attempt'] for r in rolling],[float('nan') if r['mean_completed_return'] is None else r['mean_completed_return'] for r in rolling],label='Trailing 10 attempts; completed returns only')
        axes[0].set(xlabel='Self-play game attempt',ylabel='Challenged-player return',ylim=(-1.05,1.05),title='Training returns; at least 3 completed games per window')
        axes[1].plot([r['attempt'] for r in rolling],[r['completion_fraction'] for r in rolling])
        axes[1].set(xlabel='Self-play game attempt',ylabel='Completed / attempted games',ylim=(0,1.05),title='Completion fraction over the same trailing window')
        axes[0].legend(fontsize=8)
        save(fig,'episode_learning')
        with (output/'episode_learning.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rolling[0]));writer.writeheader();writer.writerows(rolling)
    if summary:
        fig, axes = plt.subplots(1,2,figsize=(10,4))
        labels=['Frozen parent','Selected policy']
        axes[0].bar(labels,[summary['parent_test']['witness_agreement'],summary['final_test']['witness_agreement']])
        axes[0].set(ylabel='Proven-line agreement',ylim=(0,1),title='Final held-out test: policy only')
        bottom=[0,0]
        for key in ('wins','losses','draws','cutoffs'):
            vals=[summary['parent_test_games'][key],summary['final_test_games'][key]]
            axes[1].bar(labels,vals,bottom=bottom,label=key)
            bottom=[a+b for a,b in zip(bottom,vals)]
        axes[1].set(ylabel='Games',title='Same test tasks and frozen defender')
        axes[1].legend()
        save(fig,'parent_vs_trained')
    if mcts:
        fig,ax=plt.subplots(figsize=(7,4))
        bottom=[0,0]
        for key in ('wins','losses','draws','cutoffs'):
            values=[mcts['parent_mcts_test_games'][key],mcts['final_mcts_test_games'][key]]
            ax.bar(['Frozen parent MCTS','Trained MCTS'],values,bottom=bottom,label=key)
            bottom=[a+b for a,b in zip(bottom,values)]
        ax.set(ylabel='Games',title='MCTS enabled: same test tasks and simulation budgets')
        ax.legend()
        save(fig,'mcts_parent_vs_trained')
    with (output/'learning.csv').open('x',newline='',encoding='utf-8') as stream:
        fields=['step','stage','policy_loss','training_nll','validation_nll','training_agreement','validation_agreement','optimizer_updates']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow(dict(step=row['step'],stage=row['stage'],policy_loss=row['losses']['policy_loss'],
                training_nll=row['training_policy']['witness_nll'],validation_nll=row['validation_policy']['witness_nll'],
                training_agreement=row['training_policy']['witness_agreement'],validation_agreement=row['validation_policy']['witness_agreement'],optimizer_updates=row['losses']['updates']))
    with (output/'search_q.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['step','challenge','task','selected_q','witness_q','search_value']);writer.writeheader()
        for step,probes in qrows:
            for probe in probes:
                writer.writerow({'step':step,**{k:probe[k] for k in writer.fieldnames if k!='step'}})
    text=['# Five-challenge constrained-endgame experiment','',
          'Five human-approved grammars; synthetic four-piece positions with verified three-ply winning plans.',
          'Training, development and final test families are separate. Compliance is enforced by the engine.',
          '','The policy learns. The value evaluator remains the original fixed heuristic. This is not TD Q-learning.',
          'Search Q is a temporary average of backed-up returns (W/N), reset for each search. Increasing Q alone does not prove learning.','']
    text += ['The five-challenge learning curve shows probability assigned to one proven move on fixed development positions; it is not a game win-rate curve.',
             'Episode curves show training self-play and a trailing window of 10 attempts, with completed returns and completion rates reported separately.','']
    if protocol.get('benchmark_status'):
        text += [protocol['benchmark_status'], '']
    if summary and not summary.get('evaluation_complete', True):
        text += ['WARNING: Final evaluation was interrupted. Group game counts may differ; do not claim a strength improvement from these partial comparisons.', '']
    if summary:
        text += [f"Selected optimization round: {summary['selected_step']}; optimizer updates: {summary['optimizer_updates']}.",
            f"Development proven-move NLL: {initial['witness_nll']:.4f} → {summary['final_validation']['witness_nll']:.4f}.",
            f"Final test proven-line agreement: {summary['parent_test']['witness_agreement']:.1%} → {summary['final_test']['witness_agreement']:.1%}.",
            f"Final test NLL: {summary['parent_test']['witness_nll']:.4f} → {summary['final_test']['witness_nll']:.4f}.",'']
        for label,key in [('Parent','parent_test_games'),('Selected policy','final_test_games')]:
            game=summary[key];text.append(f"{label}: {game['wins']} wins, {game['losses']} losses, {game['draws']} draws, {game['cutoffs']} cutoffs / {game['games']} test games.")
        text += ['',f"Evidence flags: `{json.dumps(summary['learning_evidence'])}`."]
        if mcts:
            text += ['', 'With MCTS enabled, same fixed test tasks and search budgets:']
            for label,key in [('Parent MCTS','parent_mcts_test_games'),('Trained MCTS','final_mcts_test_games')]:
                game=mcts[key];text.append(f"{label}: {game['wins']} wins, {game['losses']} losses, {game['draws']} draws, {game['cutoffs']} cutoffs / {game['games']} games.")
    else:
        text += ['Training stopped before final game evaluation; checkpoints and training curves were saved.'
                 if live.get('stopped') else 'Run is in progress; final test has not been evaluated.']
    text += ['', 'These are small, selected endgame diagnostics. No Elo or general chess-strength claim. A single proven-line label may undercount other winning moves.','', '## Challenges','']
    text += [f"- {c['name']} ({c['annotation_id']}): {c['text']}" for c in protocol['challenges']]
    (output/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    html='<!doctype html><meta charset="utf-8"><title>Five challenge results</title><style>body{font:17px system-ui;max-width:1100px;margin:32px auto;padding:0 20px}img{width:100%}pre{white-space:pre-wrap}</style><h1>Five-challenge training</h1><pre>'
    import html as html_module
    html+=html_module.escape('\n'.join(text))+'</pre>'
    for figure in figures:
        html+=f'<h2>{figure.replace("_"," ")}</h2><img src="{figure}.png"><p><a href="{figure}.pdf">PDF</a> · <a href="{figure}.svg">SVG</a></p>'
    (output/'index.html').write_text(html,encoding='utf-8')
    (output/'dashboard.html').write_text(dashboard_html(live),encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps({'source_sha256':live['source_sha256'],
        'figures':figures, 'tasks_sha256':protocol['tasks_sha256'], 'parent_sha256':protocol['parent_sha256'],
        'formats':['png','svg','pdf'], 'notes':live['notes']},indent=2)+'\n',encoding='utf-8')
    print(output/'index.html')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run',type=Path)
    source.add_argument('--collection',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.run:
        export(args.run,args.output)
    else:
        aggregate(args.collection,args.output)


def aggregate(collection, output):
    """Report every seed; do not pick the best seed using the final test."""
    plotting_available()
    import matplotlib.pyplot as plt
    records=[]
    curves=[]
    for path in sorted(collection.glob('seed-*/summary.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        if not row.get('evaluation_complete', True):
            print('Skipping incomplete final evaluation:', path.parent.name)
            continue
        initial=json.loads((path.parent/'initial_validation.json').read_text(encoding='utf-8'))
        steps=[json.loads(p.read_text(encoding='utf-8')) for p in step_reports(path.parent)]
        curves.extend({'seed':path.parent.name,**point} for point in challenge_series(initial,steps))
        records.append({'run':path.parent.name,'selected_step':row['selected_step'],
            'parent_test_agreement':row['parent_test']['witness_agreement'],
            'trained_test_agreement':row['final_test']['witness_agreement'],
            'parent_test_nll':row['parent_test']['witness_nll'],
            'trained_test_nll':row['final_test']['witness_nll'],
            'parent_wins':row['parent_test_games']['wins'],'trained_wins':row['final_test_games']['wins'],
            'parent_mcts_wins':row['parent_mcts_test_games']['wins'] if 'parent_mcts_test_games' in row else None,
            'trained_mcts_wins':row['final_mcts_test_games']['wins'] if 'final_mcts_test_games' in row else None,
            'test_games':row['final_test_games']['games'],
            'trained_cutoffs':row['final_test_games']['cutoffs']})
    if not records: raise ValueError('No completed seed summaries found')
    output.mkdir(parents=True,exist_ok=False)
    (output/'seeds.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    with (output/'seeds.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    has_mcts=all(r['trained_mcts_wins'] is not None for r in records)
    fig,axes=plt.subplots(1,3 if has_mcts else 2,figsize=(15 if has_mcts else 10,4))
    for ax,metric,title in zip(axes[:2],('agreement','nll'),('Final test proven-line agreement','Final test proven-move NLL')):
        for i,r in enumerate(records):
            ax.plot([0,1],[r[f'parent_test_{metric}'],r[f'trained_test_{metric}']],'o-',label=r['run'])
        ax.set(xticks=[0,1],xticklabels=['Frozen parent','Selected policy'],title=title)
        ax.legend(fontsize=8)
    if has_mcts:
        for r in records:
            axes[2].plot([0,1],[r['parent_mcts_wins'],r['trained_mcts_wins']],'o-',label=r['run'])
        axes[2].set(xticks=[0,1],xticklabels=['Frozen parent MCTS','Trained MCTS'],ylabel='Wins',title='MCTS-enabled test games')
        axes[2].legend(fontsize=8)
    fig.tight_layout()
    for suffix in ('png','svg','pdf'):fig.savefig(output/f'learning_across_seeds.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8))
    from matplotlib.ticker import PercentFormatter
    combined=[]
    for challenge in sorted({p['challenge'] for p in curves}):
        points=[]
        for step in sorted({p['step'] for p in curves if p['challenge']==challenge}):
            values=[p['proven_move_probability'] for p in curves if p['challenge']==challenge and p['step']==step]
            points.append({'challenge':challenge,'step':step,'seeds':len(values),'mean':statistics.mean(values),
                           'standard_deviation':statistics.stdev(values) if len(values)>1 else 0.})
        combined.extend(points)
        line=ax.plot([p['step'] for p in points],[p['mean'] for p in points],label=challenge)[0]
        ax.fill_between([p['step'] for p in points],
                        [max(0,p['mean']-p['standard_deviation']) for p in points],
                        [min(1,p['mean']+p['standard_deviation']) for p in points],color=line.get_color(),alpha=.15)
    ax.set(xlabel='Optimization round',ylabel='Probability assigned to a proven winning move',ylim=(0,None),
           title='Fixed development tasks; shading = across-seed SD, not confidence interval')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(ncol=2);ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ('png','svg','pdf'):fig.savefig(output/f'challenge_learning_across_seeds.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    with (output/'challenge_learning_across_seeds.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
    n=len(records)
    changes=[r['trained_test_agreement']-r['parent_test_agreement'] for r in records]
    report=['# Five-challenge results across seeds','',
        f'Completed optimization seeds: {n}. Same fixed task splits in every run; all seeds reported.',
        f'Mean test proven-line agreement change: {100*statistics.mean(changes):+.1f} percentage points.',
        f'Across-seed sample standard deviation: {100*statistics.stdev(changes):.1f} percentage points.' if n>1 else 'Single-seed diagnostic only.','',
        '| Run | Parent agreement | Trained agreement | Policy parent / trained wins | MCTS parent / trained wins | Policy cutoffs |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    report += [f"| {r['run']} | {r['parent_test_agreement']:.1%} | {r['trained_test_agreement']:.1%} | {r['parent_wins']} / {r['trained_wins']} of {r['test_games']} | {r['parent_mcts_wins']} / {r['trained_mcts_wins']} | {r['trained_cutoffs']} |" for r in records]
    report += ['', 'Agreement checks a known proven move and can miss other winning plans. Game outcomes measure policy-only play against a frozen heuristic-MCTS defender.',
        'Synthetic constrained endgames, exact compliance masks, and a small fixed test set limit conclusions. No TD Q-learning or general chess-strength claim.']
    (output/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>All optimization seeds</h1><img style="max-width:100%" src="challenge_learning_across_seeds.png"><p>Proven-move probabilities on fixed development tasks, not win rates. Shading is across-seed standard deviation.</p><img style="max-width:100%" src="learning_across_seeds.png"><p><a href="RESULTS.md">Results</a> · <a href="seeds.csv">CSV</a></p>',encoding='utf-8')
    print(output/'RESULTS.md')


if __name__=='__main__': main()
