import assert from 'node:assert/strict';
import test from 'node:test';
import { checkpointForFolder, defaultCheckpoint, folderFor } from '../src/modelSelection.ts';
import type { Checkpoint } from '../src/types.ts';

const checkpoints:Checkpoint[]=[
  {checkpoint_id:'a',name:'long/a',model_name:'google/flan-t5-small',size:'small',role:'best',experiment_folder:'.archive',display_name:'small-v1 / Best'},
  {checkpoint_id:'b',name:'long/b',model_name:'google/flan-t5-base',size:'base',role:'best',experiment_folder:'01_flan_smallandbase',display_name:'base-v1 / Best'},
  {checkpoint_id:'c',name:'long/c',model_name:'google/flan-t5-small',size:'small',role:'last',experiment_folder:'01_flan_smallandbase',display_name:'small-v1 / Last'},
];

test('folder follows retained checkpoint selection',()=>{
  assert.equal(folderFor(checkpoints,'b'),'01_flan_smallandbase');
  assert.equal(folderFor(checkpoints,'missing'),'.archive');
});

test('checkpoint selection is retained within a folder and falls back when changing folder',()=>{
  assert.equal(checkpointForFolder(checkpoints,'01_flan_smallandbase','c'),'c');
  assert.equal(checkpointForFolder(checkpoints,'.archive','c'),'a');
});

test('an empty checkpoint catalog has no selected folder or model',()=>{
  assert.equal(folderFor([], ''), '');
  assert.equal(checkpointForFolder([], '', ''), '');
});

test('corrective Qwen epoch 3 is the evaluation default',()=>{
  const choices=[...checkpoints,{...checkpoints[0],checkpoint_id:'corrective-qwen-checkpoint-003',recommended:false}];
  assert.equal(defaultCheckpoint(choices),'corrective-qwen-checkpoint-003');
  assert.equal(defaultCheckpoint(checkpoints),'a');
  assert.equal(defaultCheckpoint([]),'');
});
