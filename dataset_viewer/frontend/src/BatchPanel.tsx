import { ModelSelectors } from './ModelSelectors';
import type { BatchJob, Checkpoint, RuntimeCapabilities } from './types';

type Props = {
  job: BatchJob | null; checkpoints: Checkpoint[]; runtime: RuntimeCapabilities | null;
  checkpoint: string; setCheckpoint: (value: string) => void;
  device: string; setDevice: (value: string) => void; constrained: boolean; setConstrained: (value: boolean) => void;
  onStart: () => void; onStop: () => void; count: number;
};

export function BatchPanel({job,checkpoints,runtime,checkpoint,setCheckpoint,device,setDevice,constrained,setConstrained,onStart,onStop,count}: Props) {
  const active = !!job && ['queued','running','cancelling'].includes(job.status);
  return <section className="batch-panel">
    <div><span className="eyebrow">Batch inference</span><h2>Evaluate current selection</h2><p>Runs per input variant. Starting a new evaluation cancels the current task.</p></div>
    <div className="batch-controls">
      <ModelSelectors compact checkpoints={checkpoints} checkpoint={checkpoint} setCheckpoint={setCheckpoint} device={device} setDevice={setDevice} runtime={runtime}/>
      <label className="constraint-toggle"><input type="checkbox" checked={constrained} onChange={event=>setConstrained(event.target.checked)}/>Grammar-constrained</label>
      {active&&<button className="stop-task" disabled={job.status==='cancelling'} onClick={onStop}>{job.status==='cancelling'?'Stopping…':'Stop task'}</button>}
      <button disabled={!checkpoint||count===0} onClick={onStart}>{active?'Replace with new evaluation':`Evaluate ${count} challenges`}</button>
    </div>
    {job&&<div className="job">
      <div className="progress"><span style={{width:`${job.total?job.completed/job.total*100:0}%`}}/></div>
      <p>{job.status} · {job.completed}/{job.total}</p>
      {job.status==='cancelling'&&<p>Waiting for the current model inference to finish before stopping.</p>}
      {job.error&&<div className="error-banner">{job.error}</div>}
      {job.metrics&&<div className="metric-grid"><span><strong>{job.metrics.evaluated_examples}</strong> examples</span><span><strong>{(job.metrics.syntax_validity_rate*100).toFixed(1)}%</strong> valid syntax</span><span><strong>{job.metrics.exact_match_accuracy===null?'—':(job.metrics.exact_match_accuracy*100).toFixed(1)+'%'}</strong> exact match</span><span><strong>{job.metrics.mean_inference_latency.toFixed(2)}s</strong> mean latency</span></div>}
      {job.results.length>0&&<div className="batch-results"><table><thead><tr><th>Challenge</th><th>Variant</th><th>Valid</th><th>Exact</th><th>Latency</th><th>Error</th></tr></thead><tbody>{job.results.map((result,index)=><tr key={index}><td>{result.challenge_id}</td><td>{result.text_variant_id??'canonical'}</td><td>{result.grammar_valid?'Yes':'No'}</td><td>{result.exact_match===null?'N/A':result.exact_match?'Yes':'No'}</td><td>{result.duration_seconds.toFixed(2)}s</td><td>{result.validation_error??'—'}</td></tr>)}</tbody></table></div>}
    </div>}
  </section>;
}
