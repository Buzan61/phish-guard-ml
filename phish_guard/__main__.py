"""Module entry point for `python -m phish_guard`."""

import sys

from phish_guard.cli import main

if __name__ == "__main__":
    sys.exit(main())
