"""Locate Genesis predictions written using the arXiv or original release filenames."""
from pathlib import Path


def prediction_file(directory, task):
    filenames = {
        "states": ("table4_table13_per_sample_predictions.csv", "table3_table14_per_sample_predictions.csv"),
        "direction": ("table14_direction_per_sample_predictions.csv", "table15_direction_per_sample_predictions.csv"),
    }
    current_name, original_name = filenames[task]
    current = Path(directory) / current_name
    original = Path(directory) / original_name
    if current.is_file() or not original.is_file():
        return current
    return original
