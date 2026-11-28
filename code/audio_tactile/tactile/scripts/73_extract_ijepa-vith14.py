"""S2 extraction entry for ijepa-vith14 (see s2_extract_main.py; adapter in src/touch_probe/, registry s2_registry.py)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_extract_main import entry

if __name__ == "__main__":
    entry("ijepa-vith14")
