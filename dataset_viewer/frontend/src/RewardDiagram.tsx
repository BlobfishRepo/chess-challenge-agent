import type { Machine, RewardView } from './types';

function MachineDiagram({machine}:{machine:Machine}) {
  const width = Math.max(560, machine.nodes.length * 150), y = 62;
  const positions = new Map(machine.nodes.map((node,index)=>[node.id,{x:75+index*140,y}]));
  return <article className="machine-card"><header><strong>{machine.rule_id} · {machine.kind}</strong><code>{machine.expression}</code></header>
    <svg className="machine-svg" viewBox={`0 0 ${width} 160`} role="img" aria-label={`${machine.kind} schematic`}>
      <defs><marker id={`arrow-${machine.rule_id}`} markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z"/></marker></defs>
      {machine.edges.map((edge,index)=>{const a=positions.get(edge.source),b=positions.get(edge.target);if(!a||!b)return null; const loop=edge.source===edge.target;
        const d=loop?`M ${a.x-22} ${a.y-25} C ${a.x-65} 5, ${a.x+65} 5, ${a.x+22} ${a.y-25}`:`M ${a.x+42} ${a.y} L ${b.x-42} ${b.y}`;
        return <g key={index}><path className={`edge ${edge.style}`} d={d} markerEnd={`url(#arrow-${machine.rule_id})`}/><text x={(a.x+b.x)/2} y={loop?16:y-12} textAnchor="middle">{edge.label.length>35?edge.label.slice(0,34)+'…':edge.label}</text></g>})}
      {machine.nodes.map(node=>{const p=positions.get(node.id)!;return <g key={node.id}><circle className={`node ${node.kind}`} cx={p.x} cy={p.y} r="40"/><text className="node-label" x={p.x} y={p.y-4} textAnchor="middle"><tspan x={p.x}>{node.label.slice(0,18)}</tspan>{node.label.length>18&&<tspan x={p.x} dy="15">{node.label.slice(18,36)}</tspan>}</text></g>})}
    </svg><p className="diagram-note">{machine.notes.join(' ')}</p></article>;
}
export function RewardDiagram({view,title,generation}:{view?:RewardView|null;title:string;generation?:string|null}) {
  return <section className="reward-view"><h3>{title}</h3>{generation&&<pre className="predicted-generation">{generation}</pre>}{!view?.valid?<div className="empty error-soft">{view?.error??(generation?'The predicted output could not be compiled into a Reward Machine.':'No grammar selected.')}</div>:<><p className="schematic-label">Schematic view · conditional transitions, not an exhaustive event graph</p>{view.machines.map(machine=><MachineDiagram machine={machine} key={machine.rule_id}/>)}</>}</section>;
}
