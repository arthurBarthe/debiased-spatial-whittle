__version__ = "3.0.1"

import sys

sys.stdout.isatty = lambda: True
from rich import print
import builtins

builtins.print = print
