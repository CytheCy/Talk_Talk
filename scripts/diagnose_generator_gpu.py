import json,time,gc
from pathlib import Path
import torch,numpy as np,openvino as ov
p=Path('artifacts/generator');core=ov.Core();m=core.read_model(p/'step.xml');selected=[]
for n in m.get_ordered_ops():
 if 'transformer_blocks.1.' in n.friendly_name:break
 if n.get_type_name() in ['MatMul','ScaledDotProductAttention','Convolution','Divide','Sin','Cos','MVN','RMSNorm','Add','Multiply'] and n.output(0).partial_shape.is_static:
  selected.append(n)
m=ov.Model([n.output(0) for n in selected],m.get_parameters());f=torch.load(p/'inputs.pt',weights_only=True)
cm=core.compile_model(m.clone(),'CPU',{'INFERENCE_PRECISION_HINT':'f32'});args={i.any_name:f[i.any_name].numpy() for i in cm.inputs};ref=[a.copy() for a in cm(args).values()];del cm;gc.collect()
cm=core.compile_model(m,'GPU',{'INFERENCE_PRECISION_HINT':'f32'});gpu=[a.copy() for a in cm(args).values()];rows=[]
for n,r,y in zip(selected,ref,gpu):
 row=dict(name=n.friendly_name,op=n.get_type_name(),shape=list(y.shape),relative_l2=float(np.linalg.norm(y-r)/max(np.linalg.norm(r),1e-12)),max_abs_error=float(np.abs(y-r).max()));rows.append(row)
(p/'gpu-intermediates.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
 if row['relative_l2']>.001:print(row,flush=True)
