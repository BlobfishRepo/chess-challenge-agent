import type { Machine } from './types';

export function machinePositions(machine:Machine):Map<string,{x:number;y:number}>{
 const terminal=machine.nodes.filter(node=>node.kind==='success'||node.kind==='failure');
 const ordinary=machine.nodes.filter(node=>node.kind!=='success'&&node.kind!=='failure');
 const positions=new Map<string,{x:number;y:number}>();
 ordinary.forEach((node,index)=>positions.set(node.id,{x:80+(ordinary.length===1?0:index*(250/Math.max(1,ordinary.length-1))),y:120}));
 terminal.forEach((node,index)=>positions.set(node.id,{x:480,y:terminal.length===1?120:65+index*110}));
 return positions;
}
