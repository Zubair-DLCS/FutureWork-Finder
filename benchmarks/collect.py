"""Read machine-readable results from console output or downloaded CI logs."""
import json
import sys

results = {}
for path in sys.argv[1:]:
    with open(path, encoding="utf8") as stream:
        for line in stream:
            if "FWS_RESULT {" not in line:
                continue
            item = json.loads(line.split("FWS_RESULT ", 1)[1])
            key = item.pop("paper")
            if key in results:
                raise ValueError(f"Duplicate result for {key}")
            results[key] = item
if len(results) != 60:
    raise ValueError(f"Expected 60 results, found {len(results)}")
print(json.dumps(results, sort_keys=True, indent=1))
