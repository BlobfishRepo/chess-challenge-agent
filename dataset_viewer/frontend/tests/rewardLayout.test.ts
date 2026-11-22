import assert from 'node:assert/strict';
import test from 'node:test';
import { machinePositions } from '../src/rewardLayout.ts';
import type { Machine } from '../src/types.ts';

test('success and failure are parallel terminal outcomes, not ordered states',()=>{
 const machine={initial_state:'pending',nodes:[{id:'active',label:'Pending',kind:'state'},{id:'failed',label:'Failed',kind:'failure'},{id:'satisfied',label:'Satisfied',kind:'success'}]} as Machine;
 const positions=machinePositions(machine);
 assert.equal(positions.get('failed')?.x,positions.get('satisfied')?.x);
 assert.notEqual(positions.get('failed')?.y,positions.get('satisfied')?.y);
 assert.ok((positions.get('active')?.x??999)<(positions.get('failed')?.x??0));
});

test('layout remains within the responsive SVG view box',()=>{
 const machine={initial_state:'active',nodes:Array.from({length:8},(_,index)=>({id:`stage-${index}`,label:`Stage ${index}`,kind:index===7?'success':'state'}))} as Machine;
 for(const position of machinePositions(machine).values()){assert.ok(position.x>=0&&position.x<=560);assert.ok(position.y>=0&&position.y<=240)}
});
