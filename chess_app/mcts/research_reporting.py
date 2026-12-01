"""Create-only scientific figures and tables for bounded learning experiments."""
import argparse
import csv
import json
from pathlib import Path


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
            "screens":{name+"/"+screen:value for name,data in children for screen,value in data["screens"].items()},
            "scope":"All research iterations; adaptive development, no automatic promotion or Elo claim."}
    teacher=read(root/"focused-teacher/progress.json",{})
    children=read(root/"value-distillation/progress.json",{})
    distillation=read(root/"value-distillation/fit/progress.json",{})
    return {"root":str(root.resolve()),"audit":read(results/"audit.json",{}),
        "fits":read(results/"summary.json",{}).get("variants",[]),
        "active_fits":[read(p,{}) for p in sorted(results.glob("*/progress.json"))]+
            [dict(read(p,{}),variant=p.parent.name,
                step=read(p,{}).get("optimizer_updates")) for p in sorted(root.glob("online*/progress.json"))]+
            ([{"variant":"focused_teacher (supervised)","step":teacher.get("new_engine_positions",teacher.get("positions"))}] if teacher else [])+
            ([{"variant":"child value data (supervised)","step":children.get("positions")}] if children else [])+
            ([{"variant":"king-relative NNUE (supervised)","step":distillation.get("step",distillation.get("optimizer_updates")),
               "reserved_value_mse":distillation.get("validation_mse")}] if distillation else []),
        "screens":{**{p.parent.name:read(p,{}) for p in sorted(root.glob("screen*/progress.json"))},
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
<section><h2>Training and data progress</h2><div id="active"></div></section>
<section><h2>Selected prediction diagnostics</h2><div id="fits"></div>
<small>Lower prediction error does not establish stronger play. Calibration is a reused diagnostic.</small></section>
<section><h2>Frozen playing screens</h2><div id="screens"></div>
<small>Paired scores and intervals are development diagnostics, not Elo. Unresolved games remain unresolved.</small></section>
<section><h2>Replay audit</h2><pre id="audit"></pre></section>
<script>
const number=x=>typeof x==='number'?x.toFixed(4):x??'—';
function table(target,headers,rows){const node=document.getElementById(target);node.replaceChildren();
const t=document.createElement('table'),head=t.insertRow();for(const h of headers){const c=document.createElement('th');c.textContent=h;head.append(c)}
for(const row of rows){const tr=t.insertRow();for(const v of row){const c=tr.insertCell();c.textContent=number(v)}}node.append(t)}
async function update(){try{const d=await(await fetch('/data.json',{cache:'no-store'})).json();
document.getElementById('root').textContent=d.root;
document.getElementById('status').textContent=d.scope+' Updated '+new Date().toLocaleTimeString();
table('active',['Variant','Phase','Completed / attempted games','Updates / teacher positions','Teacher policy KL'],d.active_fits.map(r=>[r.variant,r.phase,r.attempts==null?'':(r.completed??0)+' / '+r.attempts,r.step,r.teacher_policy_kl??r.latest?.reserved_teacher_policy_kl]));
table('fits',['Variant','Selected update','Game-disjoint MSE','Saved calibration MSE','Teacher policy KL'],d.fits.map(r=>[r.variant,r.best_step,r.validation?.all?.value_mse,r.calibration_diagnostic?.all?.value_mse,r.teacher_validation?.policy_kl]));
const rows=[];for(const [screen,data] of Object.entries(d.screens)){for(const r of data.cells??[])rows.push([screen+' '+(data.completed_tasks??0)+'/'+(data.planned_tasks??0),r.candidate,r.challenge,r.opponent,r.games,r.pair_interval?.mean,(r.pair_interval?.low==null?'—':number(r.pair_interval.low)+' to '+number(r.pair_interval.high)),r.adequate?'complete':'pending / unresolved'])}
table('screens',['Screen','Candidate','Condition','Opponent','Games','Score','Pair interval','Coverage'],rows);
document.getElementById('audit').textContent=JSON.stringify(d.audit,null,2);
}catch(e){document.getElementById('status').textContent='Waiting for reports: '+e.message}}
update();setInterval(update,10000);
</script>"""


def server(root,port):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/","/data.json"):
                self.send_error(404);return
            data=json.dumps(read_progress(root),allow_nan=False).encode() if self.path=="/data.json" else HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json" if self.path=="/data.json" else "text/html; charset=utf-8")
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


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--serve",action="store_true")
    parser.add_argument("--conversions",action="store_true",help="Export conversion counts/provenance rather than offline-fit figures")
    parser.add_argument("--port",type=int,default=8778)
    args=parser.parse_args(argv)
    if args.serve:
        with server(args.root,args.port) as dashboard:
            print(f"Read-only research dashboard: http://127.0.0.1:{dashboard.server_port}",flush=True)
            try:
                dashboard.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.output:
        print(json.dumps((export_conversions if args.conversions else export)(args.root,args.output)))
    else:
        parser.error("Use --serve or --output NEW_DIRECTORY")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
