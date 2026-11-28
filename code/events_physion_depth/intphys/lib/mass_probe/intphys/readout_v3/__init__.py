"""Frozen IntPhys readout protocol.

Modules are intentionally loaded on demand so feature validation and the queue
watcher do not import Torch or initialize CUDA. See scripts/intphys/earlier stage/README.md.
"""
