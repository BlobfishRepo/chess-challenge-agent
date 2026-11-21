import type { Checkpoint } from './types';

export function folderFor(checkpoints:Checkpoint[], checkpointId:string):string {
  return checkpoints.find(item=>item.checkpoint_id===checkpointId)?.experiment_folder ?? checkpoints[0]?.experiment_folder ?? '';
}

export function checkpointForFolder(checkpoints:Checkpoint[], folder:string, current:string):string {
  const available=checkpoints.filter(item=>item.experiment_folder===folder);
  return available.some(item=>item.checkpoint_id===current)?current:(available[0]?.checkpoint_id??'');
}
