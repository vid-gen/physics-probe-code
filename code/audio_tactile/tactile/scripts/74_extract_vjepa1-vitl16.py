"""S2 extraction entry for vjepa1-vitl16 (see s2_extract_main.py; adapter in src/touch_probe/, registry s2_registry.py)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_extract_main import entry

if __name__ == "__main__":
    entry("vjepa1-vitl16")
