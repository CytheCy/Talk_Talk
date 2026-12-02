"""Explicit mixed precision: FP16 MatMul, FP32 normalization and attention."""
from pathlib import Path
import json
import openvino as ov
from openvino import opset13 as op
source=Path('artifacts/generator-blocks');target=Path('artifacts/generator-blocks-mixed');target.mkdir(exist_ok=True);core=ov.Core();records=[]
for index in range(30):
 model=core.read_model(source/f'block-{index}.xml');count=0
 for node in model.get_ordered_ops():
  if node.get_type_name()!='MatMul' or node.get_output_element_type(0)!=ov.Type.f32:continue
  attr=node.get_attributes();a=op.convert(node.input_value(0),ov.Type.f16);b=op.convert(node.input_value(1),ov.Type.f16)
  out=op.convert(op.matmul(a,b,attr['transpose_a'],attr['transpose_b']),ov.Type.f32);node.output(0).replace(out.output(0));count+=1
 model.validate_nodes_and_infer_types();ov.save_model(model,target/f'block-{index}.xml',compress_to_fp16=False)
 records.append(dict(index=index,fp16_matmuls=count,bytes=(target/f'block-{index}.bin').stat().st_size));print(index,count,flush=True)
(target/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
