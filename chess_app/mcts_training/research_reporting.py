"""Create-only scientific figures and tables for bounded learning experiments."""
import argparse
import csv
import json
from pathlib import Path

from chess_app.mcts_training.core_stockfish_report import MODES as STOCKFISH_MODES


def read_stockfish_progress(root):
    if root is None:
        return []
    if (root / "benchmark.json").is_file():
        from chess_app.mcts_training.final_core_dashboard import read_final_progress
        return read_final_progress(root)
    results = []
    for mode in STOCKFISH_MODES:
        directory = root / mode
        try:
            row = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            row = {"mode": mode, "status": "waiting", "cells": []}
        results.append(row)
    return results


def read_progress(root):
    root=Path(root)
    def read(path,default):
        try:
            return json.loads(path.read_text())
        except (OSError,ValueError):
            return default
    results=root/"results"
    experiments=sorted(p for p in root.glob("mcts-research-*") if p.is_dir())
    if experiments and not results.exists():
        children=[(p.name,read_progress(p)) for p in experiments]
        return {"root":str(root.resolve()),
            "audit":{name:data["audit"] for name,data in children},
            "fits":[dict(row,variant=name+"/"+row["variant"]) for name,data in children for row in data["fits"]],
            "active_fits":[dict(row,variant=name+"/"+row.get("variant","pending"))
                for name,data in children for row in data["active_fits"]],
            "policy_histories":[dict(row,variant=name+"/"+row['variant'])
                for name,data in children for row in data.get('policy_histories',[])],
            "online_histories":[dict(row,variant=name+"/"+row['variant'])
                for name,data in children for row in data.get('online_histories',[])],
            "screens":{name+"/"+screen:value for name,data in children for screen,value in data["screens"].items()},
            "scope":"All research iterations; adaptive development, no automatic promotion or Elo claim."}
    teacher=read(root/"focused-teacher/progress.json",{})
    children=read(root/"value-distillation/progress.json",{})
    distillation=read(root/"value-distillation/fit/progress.json",{})
    teacher_runs=[]
    for directory in ('teacher','distilled'):
        data=read(root/directory/'progress.json',{})
        if data:
            teacher_runs.append(dict(data,variant=directory+' (supervised)',
                step=data.get('optimizer_updates',data.get('positions')),
                teacher_policy_kl=data.get('validation',data.get('final_validation',{})).get('policy_kl')))
    policy_histories=[]
    for path in sorted(root.glob('distill*/history.json')):
        history=read(path,[])
        if history and 'validation' in history[0]:
            policy_histories.append({'variant':path.parent.name,'history':history})
    def screen(path):
        data=read(path,{})
        pairs=read(path.parent/'configuration.json',{}).get('arguments',{}).get('pairs')
        if pairs:
            for cell in data.get('cells',[]):
                counts=cell.get('outcomes',{});points=counts.get('win',0)+.5*counts.get('draw',0)
                unresolved=2*pairs-sum(counts.get(key,0) for key in ('win','draw','loss'))
                cell.update(planned_games=2*pairs,attempt_score_lower=points/(2*pairs),
                    attempt_score_upper=(points+unresolved)/(2*pairs))
        return data
    online=online_rows(root)
    return {"root":str(root.resolve()),"audit":read(results/"audit.json",{}),
        "fits":read(results/"summary.json",{}).get("variants",[]),
        "active_fits":[read(p,{}) for p in sorted(results.glob("*/progress.json"))]+
            [dict(read(p,{}),variant=p.parent.name,
                step=read(p,{}).get("optimizer_updates")) for p in sorted(root.glob("online*/progress.json"))]+
            ([{"variant":"focused_teacher (supervised)","step":teacher.get("new_engine_positions",teacher.get("positions"))}] if teacher else [])+
            ([{"variant":"child value data (supervised)","step":children.get("positions")}] if children else [])+
            ([{"variant":"king-relative NNUE (supervised)","step":distillation.get("step",distillation.get("optimizer_updates")),
               "reserved_value_mse":distillation.get("validation_mse")}] if distillation else [])+teacher_runs,
        'policy_histories':policy_histories,
        'online_histories':[{'variant':name,'history':[row for row in online if row['run']==name]}
            for name in sorted({row['run'] for row in online})],
        "screens":{**{p.parent.relative_to(root).as_posix():screen(p) for p in sorted(
            list(root.glob("screen*/progress.json"))+list(root.glob('online*/screen*/progress.json')))},
            **{p.parent.name:{"completed_tasks":read(p,{}).get("games",0),
                "planned_tasks":read(p,{}).get("planned_games",0),
                "cells":[{"candidate":read(p,{}).get("label",p.parent.name),
                    "challenge":"winning endgame conversion (draw=0)","opponent":"heuristic MCTS defender",
                    **read(p,{})}]} for p in sorted(root.glob("convert*/progress.json"))}},
        "scope":"Adaptive development research. No automatic promotion or Stockfish-level strength claim."}


HTML="""<!doctype html><meta charset="utf-8"><title>MCTS learning research</title>
<style>body{font:16px system-ui;background:#edf2f6;color:#172536;margin:2rem;max-width:1400px}
section{background:white;padding:1.3rem;border-radius:14px;margin:1rem 0}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:.6rem;border-bottom:1px solid #ddd}small{color:#536679}pre{white-space:pre-wrap}</style>
<h1>MCTS learning research</h1><p id="root"></p><p id="status">Loading…</p>
<section id="stockfish" hidden><h2 id="stockfish-title">Core evaluation vs Stockfish</h2><div id="stockfish-results"></div></section>
<section id="final-figures" hidden><h2>Final policy training and value estimates</h2><div id="final-figure-links"></div></section>
<section><h2>Training and data progress</h2><div id="active"></div></section>
<section><h2>Teacher policy learning</h2><div id="teacherplots"></div>
<small>Reserved teacher KL measures imitation, not playing strength. Blue: new episode holdout; orange: earlier teacher retention.</small></section>
<section><h2>Self-play policy training</h2><div id="onlineplots"></div>
<small>Blue: MCTS visit KL (changing targets). Orange: reserved teacher KL (retention). Neither measures playing strength.</small></section>
<section><h2>RM residual training</h2><div id="rmplots"></div>
<small>Blue: residual training loss. Orange: mean absolute change from raw NNUE in optimizer batches. Neither measures playing strength.</small></section>
<section><h2>Selected prediction diagnostics</h2><div id="fits"></div>
<small>Lower prediction error does not establish stronger play. Calibration is a reused diagnostic.</small></section>
<section><h2>Frozen playing screens</h2><div id="screens"></div>
<small>Pair intervals are development diagnostics, not Elo. Attempt bounds allow every unresolved result to be a loss or win; they are not confidence intervals.</small></section>
<section><h2>Replay audit</h2><pre id="audit"></pre></section>
<script>
const number=x=>typeof x==='number'?(Number.isInteger(x)?x.toLocaleString():x.toFixed(4)):x??'—';
function table(target,headers,rows){const node=document.getElementById(target);node.replaceChildren();
const t=document.createElement('table'),head=t.insertRow();for(const h of headers){const c=document.createElement('th');c.textContent=h;head.append(c)}
for(const row of rows){const tr=t.insertRow();for(const v of row){const c=tr.insertCell();c.textContent=number(v)}}node.append(t)}
const evalTitles={'candidate-only':'Only our agent constrained','both-constrained':'Both players constrained','standard':'Ordinary chess'};
function reportLink(target, url, label){const link=document.createElement('a');link.href=url;link.textContent=label;
link.style.marginRight='1rem';target.append(link)}
function finalFigures(status){const section=document.getElementById('final-figures');section.hidden=!status;
if(!status)return;const target=document.getElementById('final-figure-links');target.replaceChildren();
if(status.training)reportLink(target,'/final/policy-training.pdf','Policy training (PDF)');
if(status.value)reportLink(target,'/final/value-calibration.pdf','Frozen value calibration (PDF)');
if(!status.training&&!status.value)target.textContent='Waiting for the training and value report job.';}
function stockfishResults(runs){const section=document.getElementById('stockfish');section.hidden=!runs.length;
document.getElementById('stockfish-title').textContent=runs.some(r=>r.final_benchmark)?'Final Core benchmark':'Core evaluation vs Stockfish';
const target=document.getElementById('stockfish-results');
const opened=new Map([...target.querySelectorAll('details')].map(e=>[e.dataset.mode,e.open]));target.replaceChildren();
for(const run of runs){const details=document.createElement('details');details.dataset.mode=run.mode;
details.open=opened.get(run.mode)??(run.mode==='candidate-only');
const summary=document.createElement('summary');summary.style.padding='.6rem 0';
summary.textContent=evalTitles[run.mode]+(run.policy_only?' · Rule value adjustment off':'')+' · '+run.status+(run.planned?' · '+run.recorded+' / '+run.planned+' recorded · '+run.truncated+' cutoffs':'');
if(run.final_benchmark)summary.textContent+=' · '+run.shards_complete+' / '+run.shards_planned+' batches complete';
details.append(summary);target.append(details);
if(run.planned){const bar=document.createElement('progress');bar.max=run.planned;bar.value=run.recorded;
bar.setAttribute('aria-label',evalTitles[run.mode]+' games recorded');bar.style.width='min(100%, 30rem)';details.append(bar,document.createElement('br'))}
if(run.chart_ready??(run.status==='complete'))reportLink(details,'/stockfish/'+run.mode+'/outcomes.pdf','Download outcome chart');
if(run.adherence_ready)reportLink(details,'/final/'+run.mode+'-adherence.pdf','Download rule adherence chart');
for(const split of new Set(run.cells.map(row=>row.split))){const label=document.createElement('h3');label.textContent=split==='standard'?'Ordinary chess':split[0].toUpperCase()+split.slice(1);
const cell=document.createElement('div');cell.id='stockfish-'+run.mode+'-'+split;details.append(label,cell);
table(cell.id,['Opponent','Checkpoint','Recorded','Wins','Draws','Losses','Cutoffs','Score¹','Rule losses (ours / theirs)'],run.cells.filter(r=>r.split===split).map(r=>[r.opponent,r.candidate,(r.planned-r.pending)+' / '+r.planned,r.win,r.draw,r.loss,r.truncated,r.score==null?'—':(100*r.score).toFixed(1)+'%',r.candidate_rule_losses+' / '+r.opponent_rule_losses]));}
if(run.cells.length){const note=document.createElement('small');note.textContent='¹ Score from games with a result. Cutoffs remain unresolved.';details.append(note)}}}
function teacherplots(histories,targetId='teacherplots',xLabel='Epoch'){const target=document.getElementById(targetId);target.replaceChildren();
if(!histories.length){target.textContent='Waiting for policy-fit measurements';return}
const ns='http://www.w3.org/2000/svg';
for(const entry of histories){const label=document.createElement('p');label.textContent=entry.variant;target.append(label);
const rows=entry.history,svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 700 230');svg.style.maxWidth='900px';svg.style.width='100%';
const values=rows.flatMap(r=>[r.validation?.policy_kl,r.retention?.policy_kl]).filter(Number.isFinite),maxY=Math.max(...values,.01)*1.1,maxX=Math.max(...rows.map(r=>r.epoch),1);
const elem=(tag,attrs)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);svg.append(e);return e};
elem('path',{d:'M55 15V190H680',fill:'none',stroke:'#9ba9b6'});
for(const [key,color] of [['validation','#2668c9'],['retention','#d56b22']]){const points=rows.filter(r=>Number.isFinite(r[key]?.policy_kl));
elem('polyline',{points:points.map(r=>(55+625*r.epoch/maxX)+','+(190-170*r[key].policy_kl/maxY)).join(' '),fill:'none',stroke:color,'stroke-width':2});
for(const r of points)elem('circle',{cx:55+625*r.epoch/maxX,cy:190-170*r[key].policy_kl/maxY,r:3,fill:color})}
for(const [x,y,s] of [[6,25,maxY.toFixed(3)],[25,194,'0'],[55,216,'0'],[600,216,xLabel+' '+number(maxX)]])elem('text',{x,y,'font-size':12}).textContent=s;
target.append(svg)}}
async function update(){try{const d=await(await fetch('/data.json',{cache:'no-store'})).json();
document.getElementById('root').textContent=d.root;
document.getElementById('status').textContent=d.scope+' Updated '+new Date().toLocaleTimeString();
stockfishResults(d.stockfish??[]);
finalFigures(d.final_figures);
table('active',['Variant','Phase','Completed / attempted games','Updates / teacher positions','Teacher policy KL','Unique terminal actor positions','Active terminal actor optimizer samples'],d.active_fits.map(r=>[r.variant,r.phase,r.attempts==null?'':(r.completed??0)+' / '+r.attempts,r.step,r.teacher_policy_kl??r.latest?.reserved_teacher_policy_kl,r.terminal_policy_label_positions,r.active_terminal_policy_observations]));
teacherplots(d.policy_histories??[]);
teacherplots((d.online_histories??[]).map(entry=>({variant:entry.variant,history:entry.history.map(r=>({epoch:r.elapsed_seconds/3600,validation:{policy_kl:r.policy_kl},retention:{policy_kl:r.reserved_teacher_policy_kl}}))})), 'onlineplots','Hours');
teacherplots((d.online_histories??[]).filter(entry=>entry.history.some(r=>Number.isFinite(r.rm_loss))).map(entry=>({variant:entry.variant,history:entry.history.map(r=>({epoch:r.elapsed_seconds/3600,validation:{policy_kl:r.rm_loss},retention:{policy_kl:r.rm_value_change_abs}}))})), 'rmplots','Hours');
table('fits',['Variant','Selected update','Game-disjoint MSE','Saved calibration MSE','Teacher policy KL'],d.fits.map(r=>[r.variant,r.best_step,r.validation?.all?.value_mse,r.calibration_diagnostic?.all?.value_mse,r.teacher_validation?.policy_kl]));
const rows=[];for(const [screen,data] of Object.entries(d.screens)){for(const r of data.cells??[])rows.push([screen+' '+(data.completed_tasks??0)+'/'+(data.planned_tasks??0),r.candidate,r.challenge,r.opponent,r.games,r.pair_interval?.mean,(r.attempt_score_lower==null?'—':number(r.attempt_score_lower)+' to '+number(r.attempt_score_upper)),(r.pair_interval?.low==null?'—':number(r.pair_interval.low)+' to '+number(r.pair_interval.high)),r.adequate?'complete':'pending / unresolved'])}
table('screens',['Screen','Candidate','Condition','Opponent','Games','Complete-pair score','Attempt score bounds (unresolved outcomes)','Pair interval','Coverage'],rows);
document.getElementById('audit').textContent=JSON.stringify(d.audit,null,2);
}catch(e){document.getElementById('status').textContent='Waiting for reports: '+e.message}}
update();setInterval(update,10000);
</script>"""


def server(root,port,eval_root=None):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    final_benchmark = eval_root is not None and (eval_root / "benchmark.json").is_file()
    if final_benchmark:
        from chess_app.mcts_training.final_core_dashboard import FIGURES, latest_figures
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/data.json":
                payload = dict(read_progress(root), stockfish=read_stockfish_progress(eval_root))
                if final_benchmark:
                    figures = latest_figures(eval_root)
                    payload["final_figures"] = {"training": "/final/policy-training.pdf" in figures,
                                                "value": "/final/value-calibration.pdf" in figures}
                data, content_type = json.dumps(payload, allow_nan=False).encode(), "application/json"
            elif self.path == "/":
                data, content_type = HTML.encode(), "text/html; charset=utf-8"
            elif final_benchmark and self.path in FIGURES:
                path = latest_figures(eval_root).get(self.path)
                try:
                    if path is None:
                        raise FileNotFoundError(self.path)
                    data, content_type = path.read_bytes(), "application/pdf"
                except OSError:
                    self.send_error(404)
                    return
            elif not final_benchmark and eval_root is not None and self.path in {f"/stockfish/{mode}/outcomes.pdf" for mode in STOCKFISH_MODES}:
                _, _, mode, filename = self.path.split("/")
                try:
                    data, content_type = (eval_root / mode / filename).read_bytes(), "application/pdf"
                except OSError:
                    self.send_error(404)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control","no-store")
            self.end_headers();self.wfile.write(data)
        def log_message(self,*_):
            pass
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)


def export(root,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root,output=Path(root),Path(output)
    if output.exists():
        raise FileExistsError("Preserve existing reports; choose a new output directory")
    fits=json.loads((root/"results/summary.json").read_text())["variants"]
    baselines=json.loads((root/"results/baselines.json").read_text())
    output.mkdir(parents=True)
    rows=[]
    for name,data in baselines.items():
        rows.append({"candidate":name,"calibration_mse":data["calibration"]["all"]["value_mse"],
            "teacher_policy_kl":data["teacher_validation"]["policy_kl"]})
    for row in fits:
        rows.append({"candidate":row["variant"],
            "calibration_mse":row["calibration_diagnostic"]["all"]["value_mse"],
            "teacher_policy_kl":row["teacher_validation"]["policy_kl"]})
    with (output/"prediction_metrics.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
    labels=[row["candidate"] for row in rows]
    axes[0].barh(labels,[r["calibration_mse"] for r in rows])
    reference=next(iter(baselines.values()))["calibration"]["all"]
    axes[0].axvline(reference["heuristic_mse"],color="orange",linestyle="--",label="heuristic")
    axes[0].axvline(reference["zero_mse"],color="black",linestyle=":",label="zero predictor")
    axes[0].set_title("Saved calibration outcome MSE (lower is better)")
    axes[0].legend()
    axes[1].barh(labels,[r["teacher_policy_kl"] for r in rows])
    axes[1].set_title("Reserved teacher policy KL (lower is better)")
    fig.suptitle("Adaptive development diagnostics — not playing strength or Elo")
    for suffix in ("png","svg","pdf"):
        fig.savefig(output/f"predictions.{suffix}",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
    for row in fits:
        history=json.loads((root/"results"/row["variant"]/"history.json").read_text())
        axes[0].plot([r["step"] for r in history],[r["reserved_value_mse"] for r in history],label=row["variant"])
        axes[1].plot([r["step"] for r in history],[r["teacher_policy_kl"] for r in history],label=row["variant"])
    axes[0].set_title("Reserved outcome fit")
    axes[1].set_title("Reserved teacher-policy retention")
    for axis in axes:
        axis.set_xlabel("Optimizer updates");axis.legend(fontsize=8)
    fig.suptitle("Offline fitting histories; whole games reserved for NEW ablations")
    for suffix in ("png","svg","pdf"):
        fig.savefig(output/f"learning.{suffix}",dpi=160)
    plt.close(fig)
    matches=[]
    for path in sorted(root.glob("screen*/summary.json")):
        for cell in json.loads(path.read_text())["cells"]:
            interval=cell["pair_interval"]
            matches.append({"screen":path.parent.name,"candidate":cell["candidate"],
                "challenge":cell["challenge"],"opponent":cell["opponent"],
                "games":cell["games"],"score":interval["mean"],"low":interval["low"],
                "high":interval["high"],"adequate":cell["adequate"]})
    if matches:
        with (output/"playing_metrics.csv").open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(matches[0]));writer.writeheader();writer.writerows(matches)
        plotted=[r for r in matches if r["score"] is not None and r["low"] is not None]
        if plotted:
            fig,ax=plt.subplots(figsize=(12,max(4,.35*len(plotted))),layout="constrained")
            labels=[f"{r['screen']}: {r['candidate']} vs {r['opponent']} ({r['challenge']})" for r in plotted]
            ax.errorbar([r["score"] for r in plotted],range(len(plotted)),
                xerr=[[r["score"]-r["low"] for r in plotted],[r["high"]-r["score"] for r in plotted]],fmt="o",capsize=3)
            ax.set_yticks(range(len(plotted)),labels)
            ax.axvline(.5,color="black",linestyle=":")
            ax.set_xlim(0,1);ax.set_xlabel("Completed-pair points score; unresolved games excluded")
            ax.set_title("Frozen development screens — uncorrected pair intervals, not Elo")
            for suffix in ("png","svg","pdf"):
                fig.savefig(output/f"playing.{suffix}",dpi=160)
            plt.close(fig)
    (output/"README.md").write_text(
        "# Learning research figures\n\nSource: "+str(root.resolve())+
        "\n\nThese are adaptive development diagnostics. Calibration is reused only for reporting; "
        "it was excluded from offline checkpoint selection. Old stopped models already trained on "
        "their retrospectively divided experience. Fresh match pair intervals are uncorrected "
        "and must not be used as automatic promotion or Elo claims. Inadequate cells are identified "
        "in playing_metrics.csv. No Stockfish-level strength is established by these plots.\n",encoding="utf-8")
    return {"output":str(output),"prediction_rows":len(rows),"playing_rows":len(matches)}


def conversion_rows(root):
    """Retain per-attempt counts and exact case/budget provenance for each cell."""
    import hashlib
    rows=[]
    for path in sorted(Path(root).glob('convert-*/summary.json')):
        summary=json.loads(path.read_text())
        config=json.loads((path.parent/'configuration.json').read_text())
        args=config['arguments'];counts=summary.get('outcomes',{})
        rows.append({'candidate':summary.get('label',path.parent.name),'games':summary['games'],
            'planned_games':summary['planned_games'],**{key:counts.get(key,0) for key in ('win','draw','loss','truncated')},
            'adequate':summary['adequate'],'external_endgame_hits':summary.get('external_endgame_hits',0),
            'variant':args['variant'],'simulations':args['simulations'],'move_seconds':args['move_seconds'],
            'game_seconds':args['game_seconds'],'max_plies':args['max_plies'],
            'case_sha256':hashlib.sha256(json.dumps(config['cases'],sort_keys=True).encode()).hexdigest(),
            'summary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':str(path.resolve())})
    return rows


def export_conversions(root,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=conversion_rows(root)
    if not rows:raise ValueError('No completed conversion reports')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with (output/'conversion_metrics.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with plt.rc_context({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42}):
        fig,axis=plt.subplots(figsize=(10,max(4,.65*len(rows))),layout='constrained')
        left=[0.]*len(rows)
        for key,color in [('win','#2b8c67'),('draw','#b9c3ca'),('loss','#c95151'),('truncated','#8f75ba')]:
            values=[row[key]/row['planned_games'] for row in rows]
            axis.barh(range(len(rows)),values,left=left,color=color,label=key)
            left=[a+b for a,b in zip(left,values)]
        axis.set_yticks(range(len(rows)),[f"{r['candidate']} (n={r['games']}/{r['planned_games']})" for r in rows])
        axis.invert_yaxis();axis.set_xlim(0,1)
        axis.set_xlabel('Fraction of planned attempts; draws fail conversion; cutoffs unresolved')
        axis.set_title('Reserved winning endgame development probes; not Elo or general chess strength')
        axis.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.08))
        for extension in ('png','svg','pdf'):fig.savefig(output/f'conversion_outcomes.{extension}',dpi=180)
        plt.close(fig)
    (output/'README.md').write_text('Per-run scientific export. Original games remain read-only. '
        'Compare case_sha256 and search/game budgets in the CSV before comparing rows. '
        'The probes reset clocks/history and reuse reserved teacher positions adaptively. '
        'Tablebase-assisted results are credited external knowledge, not neural learning. '
        'Missing planned attempts leave unfilled plot space; cutoffs are not draws.\n',encoding='utf-8')
    return {'output':str(output),'rows':len(rows)}


def online_rows(root):
    """Read completed iteration records without changing a run or its inputs."""
    import hashlib
    root=Path(root)
    paths=sorted(root.glob('online*/iteration-*.json'))
    if (root/'configuration.json').is_file():paths+=sorted(root.glob('iteration-*.json'))
    return [dict(json.loads(path.read_text()),run=path.parent.name,
                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths]


def export_online(root,output):
    import hashlib
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root,output=Path(root),Path(output)
    rows=online_rows(root)
    if not rows and not any(root.glob('screen*/summary.json')):raise ValueError('No completed online iterations or playing screens')
    output.mkdir(parents=True,exist_ok=False)
    if rows:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        with (output/'online_history.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    provenance={}
    with plt.rc_context({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42}):
        if rows:
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for name in sorted({row['run'] for row in rows}):
                history=[row for row in rows if row['run']==name]
                hours=[row['elapsed_seconds']/3600 for row in history]
                for axis,key,title in zip(axes.flat,
                    ['reserved_teacher_policy_kl','policy_kl','rm_loss' if any('rm_loss' in r for r in rows) else 'outcome_mse','completed'],
                    ['Reserved teacher KL (retention)','MCTS visit KL (changing targets)',
                     'RM residual fit loss (not playing strength)' if any('rm_loss' in r for r in rows) else 'Auxiliary outcome MSE (not used in search)','Completed self-play games (not playing strength)']):
                    axis.plot(hours,[row.get(key) for row in history],marker='o',label=name)
                    axis.set_title(title);axis.set_xlabel('Active training hours');axis.legend(fontsize=8)
            fig.suptitle('Frozen NNUE online RL diagnostics; frozen playing comparisons decide skill')
            for suffix in ('png','svg','pdf'):fig.savefig(output/f'online_learning.{suffix}',dpi=180)
            plt.close(fig)
            if any(row.get('terminal_policy_observations',0)>0 for row in rows):
                fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
                for name in sorted({row['run'] for row in rows}):
                    history=[row for row in rows if row['run']==name]
                    hours=[row['elapsed_seconds']/3600 for row in history]
                    for axis,key,title in zip(axes.flat,
                        ['terminal_policy_label_positions','active_terminal_policy_observations','actor_ratio_mean','actor_clipped_fraction'],
                        ['Collected terminal actor positions (cumulative)','Active actor optimizer samples (per round; includes resampling)',
                         'Mean behavior importance ratio (per round)','Clipped actor sample fraction (per round)']):
                        axis.plot(hours,[row.get(key) for row in history],marker='o',label=name)
                        axis.set_title(title);axis.set_xlabel('Active training hours');axis.legend(fontsize=8)
                fig.suptitle('Direct terminal-return policy update diagnostics; not playing strength')
                for suffix in ('png','svg','pdf'):fig.savefig(output/f'terminal_actor.{suffix}',dpi=180)
                plt.close(fig)
        matches=[]
        for path in sorted(root.glob('screen*/summary.json')):
            configuration=path.parent/'configuration.json'
            document=json.loads(configuration.read_text())
            provenance[str(configuration.resolve())]={'sha256':hashlib.sha256(configuration.read_bytes()).hexdigest(),
                'configuration':document}
            for cell in json.loads(path.read_text()).get('cells',[]):
                interval=cell['pair_interval']
                counts=cell['outcomes'];planned=2*document['arguments']['pairs']
                points=counts.get('win',0)+.5*counts.get('draw',0)
                unresolved=planned-sum(counts.get(key,0) for key in ('win','draw','loss'))
                matches.append({'screen':path.parent.name,'candidate':cell['candidate'],
                    'condition':cell['challenge'],'opponent':cell['opponent'],'games':cell['games'],
                    'score':interval['mean'],'low':interval['low'],'high':interval['high'],
                    'adequate':cell['adequate'],'agent_errors':cell['agent_errors'],
                    'planned_games':planned,'attempt_score_lower':points/planned,
                    'attempt_score_upper':(points+unresolved)/planned,
                    **{key:cell.get(key) for key in ('rm_labelled_completed_games','rm_rules_satisfied_completed',
                        'rm_rule_satisfaction_rate','rm_failures_completed','challenge_win_rate_lower','challenge_win_rate_upper')},
                    **{key:cell['outcomes'].get(key,0) for key in ('win','draw','loss','truncated')}})
        if matches:
            with (output/'frozen_playing.csv').open('x',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(matches[0]));writer.writeheader();writer.writerows(matches)
            fig,axis=plt.subplots(figsize=(12,max(4,.5*len(matches))),layout='constrained')
            left=[0.]*len(matches)
            for key,label,color in [('win','Win','#2b8c67'),('draw','Draw','#b9c3ca'),
                    ('loss','Loss','#c95151'),('unresolved','Unresolved','#8f75ba')]:
                values=[((r['planned_games']-r['win']-r['draw']-r['loss']) if key=='unresolved' else r[key])/r['planned_games'] for r in matches]
                axis.barh(range(len(matches)),values,left=left,color=color,label=label)
                left=[a+b for a,b in zip(left,values)]
            axis.set_yticks(range(len(matches)),[f"{r['screen']}: {r['candidate']}, {r['condition']} vs {r['opponent']}" for r in matches])
            axis.invert_yaxis();axis.set_xlim(0,1)
            axis.set_xlabel('Fraction of planned games; unresolved includes cutoffs and missing attempts')
            axis.set_title('Frozen development outcomes; all planned attempts retained')
            axis.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.08))
            for suffix in ('png','svg','pdf'):fig.savefig(output/f'frozen_outcomes.{suffix}',dpi=180)
            plt.close(fig)
            plotted=[row for row in matches if row['adequate'] and row['score'] is not None and row['low'] is not None]
            if plotted:
                fig,axis=plt.subplots(figsize=(12,max(4,.5*len(plotted))),layout='constrained')
                for i,row in enumerate(plotted):
                    axis.errorbar(row['score'],i,
                        xerr=[[row['score']-row['low']],[row['high']-row['score']]],fmt='o',capsize=3,
                        markerfacecolor='#2668c9' if row['adequate'] else 'white',color='#2668c9')
                axis.set_yticks(range(len(plotted)),[
                    f"{r['screen']}: {r['candidate']}, {r['condition']} vs {r['opponent']} (n={r['games']})"
                    for r in plotted])
                axis.axvline(.5,color='black',linestyle=':');axis.set_xlim(0,1)
                axis.set_xlabel('Complete-coverage color-pair score; uncorrected pair interval; unresolved cells retained in CSV')
                axis.set_title('Frozen development screens; not Elo or Stockfish-level evidence')
                for suffix in ('png','svg','pdf'):fig.savefig(output/f'frozen_playing.{suffix}',dpi=180)
                plt.close(fig)
    for name in sorted({row['run'] for row in rows}):
        configuration=(root if root.name==name else root/name)/'configuration.json'
        provenance[str(configuration.resolve())]={'sha256':hashlib.sha256(configuration.read_bytes()).hexdigest(),
            'configuration':json.loads(configuration.read_text())}
    with (output/'provenance.json').open('x',encoding='utf-8') as stream:json.dump(provenance,stream,indent=2)
    (output/'README.md').write_text('Frozen NNUE receives no optimizer updates. Online targets come from '
        'our MCTS and actual controller terminal outcomes; cutoffs have no outcome label. '
        'The auxiliary value head is not deployed in search. Fit curves and completed-game counts '
        'do not establish playing strength. Frozen match comparisons remain adaptive, with '
        'uncorrected pair intervals and unresolved games explicitly retained. Check the configuration '
        'hashes and matched evaluator/search budgets in provenance.json before comparing policies.\n',encoding='utf-8')
    return {'output':str(output),'iterations':len(rows),'playing_cells':len(matches)}


def export_teacher(root,output):
    """Export immutable policy-only fit histories, including retention and selection."""
    import hashlib
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root,output=Path(root),Path(output)
    if output.exists():raise FileExistsError('Preserve existing reports; choose a new output directory')
    history=json.loads((root/'history.json').read_text())
    config=json.loads((root/'configuration.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    if not history:raise ValueError('No completed teacher epochs')
    output.mkdir(parents=True)
    rows=[]
    for row in history:
        rows.append({'epoch':row['epoch'],'optimizer_updates':row['optimizer_updates'],
            'elapsed_seconds':row['elapsed_seconds'],'reserved_policy_kl':row['validation']['policy_kl'],
            'reserved_top_move_agreement':row['validation']['teacher_top_move_agreement'],
            'old_teacher_policy_kl':(row.get('retention') or {}).get('policy_kl'),
            'eligible':row['eligible'],'selected':row['epoch']==summary['best_epoch']})
    with (output/'teacher_policy.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    epochs=[0]+[r['epoch'] for r in rows]
    axes[0].plot(epochs,[config['baseline_validation']['policy_kl']]+[r['reserved_policy_kl'] for r in rows],marker='o',label='New reserved episodes')
    if config.get('retention_baseline'):
        axes[0].plot(epochs,[config['retention_baseline']['policy_kl']]+[r['old_teacher_policy_kl'] for r in rows],marker='o',label='Earlier reserved teacher')
    axes[0].set_ylabel('Policy KL (lower is better)');axes[0].legend()
    axes[1].plot(epochs,[config['baseline_validation']['teacher_top_move_agreement']]+[r['reserved_top_move_agreement'] for r in rows],marker='o')
    axes[1].set_ylabel('Teacher top-move agreement');axes[1].set_ylim(0,1)
    for axis in axes:
        axis.set_xlabel('Epoch');axis.axvline(summary['best_epoch'],linestyle=':',color='black',label='Selected epoch');axis.grid(alpha=.2)
    fig.suptitle('Policy-only teacher imitation; separate frozen games determine playing strength')
    for suffix in ('png','svg','pdf'):fig.savefig(output/f'teacher_policy.{suffix}',dpi=180)
    plt.close(fig)
    with (output/'provenance.json').open('x') as stream:
        json.dump({'configuration':config,'summary':summary,'input_sha256':{
            str((root/name).resolve()):hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('configuration.json','summary.json','history.json')}},stream,indent=2)
    return {'output':str(output),'epochs':len(rows),'selected_epoch':summary['best_epoch']}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--serve",action="store_true")
    parser.add_argument("--conversions",action="store_true",help="Export conversion counts/provenance rather than offline-fit figures")
    parser.add_argument("--online",action="store_true",help="Export online RL histories and frozen playing comparisons")
    parser.add_argument('--teacher',action='store_true',help='Export policy-only teacher learning/retention curves')
    parser.add_argument("--port",type=int,default=8778)
    parser.add_argument("--eval-root", type=Path, help="Live Core Stockfish evaluation output root")
    args=parser.parse_args(argv)
    if args.serve:
        with server(args.root, args.port, args.eval_root) as dashboard:
            print(f"Read-only research dashboard: http://127.0.0.1:{dashboard.server_port}",flush=True)
            try:
                dashboard.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.output:
        print(json.dumps((export_teacher if args.teacher else export_online if args.online else export_conversions if args.conversions else export)(args.root,args.output)))
    else:
        parser.error("Use --serve or --output NEW_DIRECTORY")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
