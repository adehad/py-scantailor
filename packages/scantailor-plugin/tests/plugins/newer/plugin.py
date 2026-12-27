"""Speaks the protocol of a newer package, with the API number given as argument.

It is run as a script, so it does not use the package.
"""

import json
import sys

manifest = {"kind": "words", "id": "newer", "name": "Newer", "version": "9", "new": 1}
hello = {"type": "hello", "api": int(sys.argv[1]), "manifest": manifest, "new": 1}
print(json.dumps(hello), flush=True)
input()
box = {"left": 1, "top": 1, "right": 9, "bottom": 9, "angle": 3}
line = {
    "words": [{"text": "new", "box": box, "font": "serif", "color": "info"}],
    "column": 2,
}
print(json.dumps({"type": "progress", "request": 1, "done": 0.5}))
print(json.dumps({"type": "words", "request": 1, "lines": [line], "language": "eng"}))
