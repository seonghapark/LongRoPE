"""Drop this node's page-cache pages of the ProLong Arrow cache (posix_fadvise DONTNEED).

Works only for pages no live process maps (checked 2026-12-25 on a login node:
after the reader exited, the same 100 rows went from 0.1 back to 38.6 ms/row).
"""

import glob
import os
import socket
import time

t0 = time.perf_counter()
count = 0
for path in glob.glob(os.environ["HF_DATASETS_CACHE"] + "/parquet/*/0.0.0/*/*.arrow"):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        count += 1
    finally:
        os.close(fd)
print(f"{socket.gethostname()}: evicted {count} Arrow files in {time.perf_counter() - t0:.1f} s",
      flush=True)
