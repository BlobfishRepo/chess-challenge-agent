import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { ModelSelectors } from './ModelSelectors';
import type { BatchJob, Checkpoint, RuntimeCapabilities } from './types';

type Props={job:BatchJob|null;checkpoints:Checkpoint[];runtime:RuntimeCapabilities|null;checkpoint:string;setCheckpoint:(value:string)=>void;device:string;setDevice:(value:string)=>void;constrained:boolean;setConstrained:(value:boolean)=>void;onStart:()=>void;onStop:()=>void;count:number};

export function BatchPanel({job,checkpoints,runtime,checkpoint,setCheckpoint,device,setDevice,constrained,setConstrained,onStart,onStop,count}:Props){
 const[expanded,setExpanded]=useState(false),[targets,setTargets]=useState<{toolbar:Element;pane:Element}|null>(null);
 useEffect(()=>{const toolbar=document.querySelector('.table-pane .filters'),pane=document.querySelector('.table-pane');if(toolbar&&pane)setTargets({toolbar,pane})},[]);
 const active=!!job&&['queued','running','cancelling'].includes(job.status);
 if(!targets)return null;
 const button=createPortal(<button className="evaluation-toggle" aria-expanded={expanded} aria-controls="batch-evaluation-panel" onClick={()=>setExpanded(value=>!value)}>Evaluation <span>{count} selected{job?` · ${job.status}`:''}</span></button>,targets.toolbar);
 const panel=createPortal(<section id="batch-evaluation-panel" className={`batch-panel embedded-evaluation ${expanded?'':'evaluation-collapsed'}`} aria-hidden={!expanded}>
  <div className="batch-heading"><span className="eyebrow">Batch inference</span><h2>Evaluate current selection</h2><p>{count} challenges selected. Starting a new evaluation cancels the current task.</p></div>
  {checkpoints.length===0&&<p className="muted-status">No compatible model checkpoints found. Add one under artifacts/nlp to enable evaluation.</p>}
  <div className="batch-controls"><ModelSelectors compact checkpoints={checkpoints} checkpoint={checkpoint} setCheckpoint={setCheckpoint} device={device} setDevice={setDevice} runtime={runtime}/><label className="constraint-toggle"><input type="checkbox" checked={constrained} onChange={event=>setConstrained(event.target.checked)}/>Grammar-constrained</label>{active&&<button className="stop-task" disabled={job.status==='cancelling'} onClick={onStop}>{job.status==='cancelling'?'Stopping…':'Stop task'}</button>}<button disabled={!checkpoint||count===0} onClick={onStart}>{active?'Replace evaluation':`Evaluate ${count} challenges`}</button></div>
  {job&&<div className="job"><div className="progress"><span style={{width:`${job.total?job.completed/job.total*100:0}%`}}/></div><p>{job.status} · {job.completed}/{job.total}</p>{job.status==='cancelling'&&<p>Waiting for the current model inference to finish before stopping.</p>}{job.error&&<div className="error-banner">{job.error}</div>}{job.metrics&&<div className="metric-grid"><span><strong>{job.metrics.evaluated_examples}</strong> examples</span><span><strong>{(job.metrics.syntax_validity_rate*100).toFixed(1)}%</strong> valid syntax</span><span><strong>{job.metrics.exact_match_accuracy===null?'—':(job.metrics.exact_match_accuracy*100).toFixed(1)+'%'}</strong> exact match</span><span><strong>{job.metrics.mean_inference_latency.toFixed(2)}s</strong> mean latency</span></div>}{job.results.length>0&&<div className="batch-results"><table><thead><tr><th>Challenge</th><th>Variant</th><th>Valid</th><th>Exact</th><th>Latency</th><th>Error</th></tr></thead><tbody>{job.results.map((result,index)=><tr key={index}><td>{result.challenge_id}</td><td>{result.text_variant_id??'canonical'}</td><td>{result.grammar_valid?'Yes':'No'}</td><td>{result.exact_match===null?'N/A':result.exact_match?'Yes':'No'}</td><td>{result.duration_seconds.toFixed(2)}s</td><td>{result.validation_error??'—'}</td></tr>)}</tbody></table></div>}</div>}
 </section>,targets.pane);
 return <>{button}{panel}</>;
}
