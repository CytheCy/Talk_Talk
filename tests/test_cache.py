import os,tempfile,unittest
from pathlib import Path
from auk_local.cache import prune_cache

class CacheTests(unittest.TestCase):
    def test_old_entries_removed_without_following_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=root/'cache';cache.mkdir()
            old=cache/'old';old.write_bytes(b'a'*10);os.utime(old,(1,1))
            recent=cache/'recent';recent.write_bytes(b'b'*10);os.utime(recent,(2,2))
            outside=root/'source';outside.write_bytes(b'original');(cache/'link').symlink_to(outside)
            self.assertEqual(prune_cache(cache,10),10)
            self.assertFalse(old.exists());self.assertTrue(recent.exists());self.assertEqual(outside.read_bytes(),b'original')
