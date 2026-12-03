"""Print the noise-level tag (e.g. s0.420) of the key selected on validation by the full-set unified evaluation, for the layerwise / last-layer / neural-network readouts."""
import json, sys
k = json.load(open(sys.argv[1]))["selected_key"]
print(k.split("_", 1)[1])
