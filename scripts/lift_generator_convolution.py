from pathlib import Path
import argparse
import numpy as np,openvino as ov
from openvino import opset13 as op
parser=argparse.ArgumentParser();parser.add_argument('--source',default='step.xml');parser.add_argument('--output',default='step-conv2d.xml');args=parser.parse_args()
p=Path('artifacts/generator');m=ov.Core().read_model(p/args.source)
for n in m.get_ordered_ops():
 if n.get_type_name()!='GroupConvolution':continue
 a=n.get_attributes();x=op.unsqueeze(n.input_value(0),op.constant(np.array([2],np.int64)));w=op.unsqueeze(n.input_value(1),op.constant(np.array([3],np.int64)))
 y=op.group_convolution(x,w,strides=[1]+a['strides'],pads_begin=[0]+a['pads_begin'],pads_end=[0]+a['pads_end'],dilations=[1]+a['dilations'])
 y=op.squeeze(y,op.constant(np.array([2],np.int64)));n.output(0).replace(y.output(0))
m.validate_nodes_and_infer_types();ov.save_model(m,p/args.output,compress_to_fp16=False)
