import os, sys, json, pathlib, traceback, time
import matplotlib
matplotlib.use('Agg')
import torch
# bounded CPU threads in isolated test environment
torch.set_num_threads(3)
from IPython.display import display
p=pathlib.Path(sys.argv[1]).resolve(); work=pathlib.Path(sys.argv[2]).resolve(); os.chdir(work)
ns={'__name__':'__main__','display':display}; d=json.loads(p.read_text()); start=time.time(); ran=[]
for i,c in enumerate(d['cells']):
 if c['cell_type']!='code': continue
 print('Executing cell',i,flush=True)
 try: exec(compile(''.join(c['source']),f'{p.name}:cell{i}','exec'),ns); ran.append(i)
 except Exception:
  traceback.print_exc(); print(f'FAIL cell={i}; ran={ran}',flush=True); sys.exit(1)
import cv2
out=ns['OUTPUT_PATH']; cap=cv2.VideoCapture(str(out)); frames=0
while True:
 ok, frame=cap.read()
 if not ok: break
 frames+=1
cap.release(); assert frames==ns['processed_frames']==ns['frame_count'],(frames,ns['processed_frames'],ns['frame_count'])
summary={'notebook':p.name,'executed_cells':ran,'frames':frames,'duration_s':round(time.time()-start,2),'output_bytes':out.stat().st_size,'status':'PASS'}
if 'counter' in ns: summary.update({'in':ns['counter'].in_count,'out':ns['counter'].out_count,'class_counts':ns['counter'].classwise_count})
if 'frames_with_detections' in ns: summary.update({'frames_with_detections':ns['frames_with_detections'],'max_tracks_in_frame':ns['max_tracks_in_frame']})
print(json.dumps(summary,indent=2)); pathlib.Path('smoke_result.json').write_text(json.dumps(summary,indent=2))
