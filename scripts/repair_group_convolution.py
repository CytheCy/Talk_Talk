"""Exact group convolution decomposition for the generator's GPU layout failure."""
from pathlib import Path
import json
import numpy as np,openvino as ov
from openvino import opset13 as op
p=Path('artifacts/generator');m=ov.Core().read_model(p/'step.xml');count=0
for n in m.get_ordered_ops():
 if n.get_type_name()!='GroupConvolution':continue
 x,w=n.input_value(0),n.input_value(1);g=w.get_shape()[0];attrs=n.get_attributes()
 xs=op.split(x,op.constant(np.int64(1)),g);ws=op.split(w,op.constant(np.int64(0)),g);ys=[]
 for i in range(g):
  weight=op.squeeze(ws.output(i),op.constant(np.array([0],np.int64)))
  ys.append(op.convolution(xs.output(i),weight,strides=attrs['strides'],pads_begin=attrs['pads_begin'],pads_end=attrs['pads_end'],dilations=attrs['dilations']))
 out=op.concat(ys,1);n.output(0).replace(out.output(0));count+=1
m.validate_nodes_and_infer_types();ov.save_model(m,p/'step-groups-split.xml',compress_to_fp16=False)
(p/'group-convolution-transform.json').write_text(json.dumps(dict(replaced_group_convolutions=count,groups=16))+'\n');print(count)
