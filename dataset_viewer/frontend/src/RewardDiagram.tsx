import type { Machine, RewardView } from './types';
import { machinePositions } from './rewardLayout';

function MachineDiagram({machine}:{machine:Machine}){
 const positions=machinePositions(machine);
 return <article className="machine-card"><header><strong>{machine.rule_id} · {machine.kind}</strong><details><summary>Complete rule expression</summary><code>{machine.expression}</code></details></header>
  <svg className="machine-svg" viewBox="0 0 560 240" role="img" aria-label={`${machine.kind} compiled-state schematic`}>
   <defs><marker id={`arrow-${machine.rule_id}`} markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z"/></marker></defs>
   {!positions.has(machine.initial_state)&&(()=>{const p=positions.get(machine.nodes.some(node=>node.id==='stage-0')?'stage-0':'active');return p?<path className="initial-arrow" d={`M ${p.x-88} ${p.y} L ${p.x-62} ${p.y}`} markerEnd={`url(#arrow-${machine.rule_id})`}/>:null})()}
   {machine.edges.map((edge,index)=>{const a=positions.get(edge.source),b=positions.get(edge.target);if(!a||!b)return null;const loop=edge.source===edge.target,reverse=b.x<a.x;const offset=(index%3-1)*22;const d=loop?`M ${a.x-30} ${a.y-29} C ${a.x-78} ${a.y-92}, ${a.x+78} ${a.y-92}, ${a.x+30} ${a.y-29}`:`M ${a.x+(reverse?-58:58)} ${a.y} Q ${(a.x+b.x)/2} ${(a.y+b.y)/2+offset} ${b.x+(reverse?58:-58)} ${b.y}`;const cx=loop?a.x:(a.x+b.x)/2,cy=loop?a.y-76:(a.y+b.y)/2+offset/2;return <g key={index}><path className={`edge ${edge.style}`} d={d} markerEnd={`url(#arrow-${machine.rule_id})`}/><circle className="edge-number" cx={cx} cy={cy} r="11"/><text className="edge-number-label" x={cx} y={cy+3} textAnchor="middle">{index+1}</text></g>})}
   {machine.nodes.map(node=>{const p=positions.get(node.id)!;return <g key={node.id}><rect className={`node ${node.kind}`} x={p.x-56} y={p.y-29} width="112" height="58" rx="13"/>{node.id===machine.initial_state&&<path className="initial-arrow" d={`M ${p.x-88} ${p.y} L ${p.x-62} ${p.y}`} markerEnd={`url(#arrow-${machine.rule_id})`}/>}<text className="node-label" x={p.x} y={p.y-5} textAnchor="middle"><tspan x={p.x}>{node.label.slice(0,18)}</tspan>{node.label.length>18&&<tspan x={p.x} dy="14">{node.label.slice(18,36)}</tspan>}</text></g>})}
  </svg>
  <div className="state-legend"><span><i className="state-dot active"/>Active/pending</span><span><i className="state-dot success"/>Success terminal</span><span><i className="state-dot failure"/>Failure terminal</span></div>
  <table className="transition-table"><thead><tr><th>#</th><th>Transition</th><th>Condition and behavior</th></tr></thead><tbody>{machine.edges.map((edge,index)=><tr key={index}><td>{index+1}</td><td><strong>{edge.label}</strong><small>{edge.source} → {edge.target}</small></td><td><span>{edge.explanation}</span><details><summary>Complete predicate</summary><code>{edge.condition??edge.label}</code></details></td></tr>)}</tbody></table>
  {machine.notes.map(note=><p className="diagram-note" key={note}>{note}</p>)}
 </article>;
}

export function RewardDiagram({view,title,generation}:{view?:RewardView|null;title:string;generation?:string|null}){
 return <section className="reward-view"><h3>{title}</h3>{generation&&<pre className="predicted-generation">{generation}</pre>}{!view?.valid?<div className="empty error-soft">{view?.error??(generation?'The predicted output could not be compiled into a Reward Machine.':'No grammar selected.')}</div>:<><p className="schematic-label"><strong>Compiled-state schematic.</strong> States correspond to runtime monitor states; numbered arrows summarize procedural transitions. Full event predicates are listed below.</p>{view.machines.map(machine=><MachineDiagram machine={machine} key={machine.rule_id}/>)}</>}</section>;
}
