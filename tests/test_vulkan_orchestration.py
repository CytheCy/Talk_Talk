"""Mock native worker protocol only; these are not GPU/model execution tests."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.vulkan import VulkanBatchEngine

class VulkanOrchestrationTests(unittest.TestCase):
    def test_uncommitted_old_native_output_is_not_treated_as_new_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);executable=root/'build/audio-vulkan/bin/audiocpp_cli';executable.parent.mkdir(parents=True)
            executable.write_text('#!'+sys.executable+'''\nimport sys,time,wave,struct
from pathlib import Path
args=sys.argv[1:];out=Path(args[args.index('--out-dir')+1]);log=Path(args[args.index('--log-file')+1])
print('Intel(R) Graphics (MTL)',file=sys.stderr,flush=True)
log.write_text('auk.stage.target_noise_external 1\\n')
time.sleep(.3)
with wave.open(str(out/'000000.wav'),'wb') as f:
 f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000);f.writeframes(struct.pack('<h',8192)*120000)
''');executable.chmod(0o755)
            cache=root/'cache';raw=cache/'vulkan-output';raw.mkdir(parents=True);sf.write(raw/'000000.wav',np.full(120000,.5,dtype=np.float32),24000,subtype='FLOAT')
            engine=object.__new__(VulkanBatchEngine);engine.generator_file='fixture.gguf';engine.weight_format='fixture';engine.encoder=None;engine.process_handle=None;engine.devices={'fixture':'mock worker'}
            with patch('auk_local.vulkan.ROOT',root):engine.run(np.zeros(120000,np.float32),24000,'Fixture protocol',42,[(0,120000)],cache,progress=lambda _:None)
            output,sr=sf.read(cache/'000000.wav',dtype='float32');np.testing.assert_array_equal(output,np.full(120000,.25,np.float32));self.assertEqual(sr,24000)
