"""`python -m brillq_fuse` runs the same command line tool as `brillq-fuse`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
