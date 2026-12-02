"""Bound generated compilation caches by file age and total size."""
from pathlib import Path

def prune_cache(directory,max_bytes):
    entries=[]
    for path in Path(directory).rglob('*'):
        if path.is_file() and not path.is_symlink():
            stat=path.stat();entries.append((stat.st_mtime,stat.st_size,path))
    total=sum(size for _,size,_ in entries)
    for _,size,path in sorted(entries):
        if total<=max_bytes:break
        path.unlink(missing_ok=True);total-=size
    return total
