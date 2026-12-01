"""Torch ~bool means logical negation; make that semantics explicit in IR."""
from pathlib import Path
import json,openvino as ov
from openvino import opset13 as op
p=Path('artifacts/generator');m=ov.Core().read_model(p/'step.xml');count=0
for n in m.get_ordered_ops():
 if n.get_type_name()=='BitwiseNot' and n.input_value(0).get_element_type()==ov.Type.boolean:
  n.output(0).replace(op.logical_not(n.input_value(0)).output(0));count+=1
m.validate_nodes_and_infer_types();ov.save_model(m,p/'step-maskfix.xml',compress_to_fp16=False)
(p/'boolean-mask-transform.json').write_text(json.dumps(dict(replaced_boolean_bitwise_not=count))+'\n');print(count)
