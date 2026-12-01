"""Replace SDPA by equivalent MatMul/scale/mask/Softmax/MatMul for GPU parity."""
from pathlib import Path
import math,json
import numpy as np,openvino as ov
from openvino import opset13 as op
p=Path('artifacts/generator');core=ov.Core();m=core.read_model(p/'step.xml');count=0
for node in m.get_ordered_ops():
    if node.get_type_name()!='ScaledDotProductAttention':continue
    q,k,v=[node.input_value(i) for i in range(3)]
    rank=k.get_partial_shape().rank.get_length();order=list(range(rank));order[-1],order[-2]=order[-2],order[-1]
    kt=op.transpose(k,op.constant(np.array(order,np.int64)))
    dtype=q.get_element_type()
    scale=node.input_value(4) if node.get_input_size()>4 else op.constant(1/math.sqrt(q.get_shape()[-1]),dtype=dtype)
    scores=op.multiply(op.matmul(q,kt,False,False),scale)
    if node.get_input_size()>3:
        mask=node.input_value(3)
        if mask.get_element_type()==ov.Type.boolean:
            mask=op.select(mask,op.constant(0,dtype=dtype),op.constant(float('-inf'),dtype=dtype))
        scores=op.add(scores,mask)
    if node.get_attributes().get('causal',False):raise RuntimeError('Causal SDPA requires separate validated transform')
    out=op.matmul(op.softmax(scores,-1),v,False,False)
    node.output(0).replace(out.output(0));count+=1
m.validate_nodes_and_infer_types();ov.save_model(m,p/'step-decomposed.xml',compress_to_fp16=False)
(p/'attention-transform.json').write_text(json.dumps(dict(replaced_sdpa=count))+'\n');print(count)
