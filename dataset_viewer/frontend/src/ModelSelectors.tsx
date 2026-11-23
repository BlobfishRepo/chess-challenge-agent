import { useEffect, useMemo } from 'react';
import type { Checkpoint, RuntimeCapabilities } from './types';
import { checkpointForFolder, folderFor } from './modelSelection';

export function ModelSelectors({checkpoints,checkpoint,setCheckpoint,device,setDevice,runtime,compact=false}:{checkpoints:Checkpoint[];checkpoint:string;setCheckpoint:(value:string)=>void;device:string;setDevice:(value:string)=>void;runtime:RuntimeCapabilities|null;compact?:boolean}) {
  const folder=folderFor(checkpoints,checkpoint);
  const folders=useMemo(()=>[...new Set(checkpoints.map(item=>item.experiment_folder))],[checkpoints]);
  const available=checkpoints.filter(item=>item.experiment_folder===folder);
  useEffect(()=>{const selected=checkpointForFolder(checkpoints,folder,checkpoint);if(selected!==checkpoint)setCheckpoint(selected)},[checkpoints,folder,checkpoint,setCheckpoint]);
  return <div className={compact?'model-selectors compact':'model-selectors'}>
    <label><span>Experiment folder</span><select value={folder} disabled={!folders.length} onChange={event=>setCheckpoint(checkpointForFolder(checkpoints,event.target.value,''))}>{folders.length===0&&<option value="">No checkpoints</option>}{folders.map(value=><option value={value} key={value}>{value}</option>)}</select></label>
    <label><span>Checkpoint</span><select value={checkpoint} disabled={!available.length} onChange={event=>setCheckpoint(event.target.value)}>{available.length===0&&<option value="">No checkpoints</option>}{available.map(item=><option value={item.checkpoint_id} key={item.checkpoint_id}>{item.size.toUpperCase()} · {item.display_name}{item.recommended?' · Recommended':''}</option>)}</select></label>
    <label className="device-select"><span>Device</span><select value={device} onChange={event=>setDevice(event.target.value)}><option value="cpu">CPU</option><option value="cuda" disabled={runtime?.cuda_available===false}>CUDA{runtime?.cuda_device_name?` · ${runtime.cuda_device_name}`:''}</option></select></label>
  </div>;
}
