"""Run titan_train.py with tp_coll_sync installed first (diagnostic; production untouched).

Usage (in place of .../titan_train.py in the production mpiexec command):
  python titan_train_collsync.py /path/to/titan_train.py <titan_train args...>
"""

import os
import runpy
import sys

import tp_coll_sync  # this directory is sys.path[0] when run as a script

titan = os.path.abspath(sys.argv[1])
sys.argv = [titan] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(titan))
message = tp_coll_sync.install()
if os.environ.get("PALS_RANKID", os.environ.get("RANK", "0")) == "0":
    print(f"TP_COLL_SYNC: {message}", flush=True)
runpy.run_path(titan, run_name="__main__")
