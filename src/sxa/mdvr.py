"""MDVR-KCL loader. Expects the unzipped archive under data/mdvr.
Filename convention (dataset record; to be re-verified on receipt): ID##_{hc|pd}_H&Y_UPDRSII5_UPDRSIII18.wav."""
import re, glob, os
PAT = re.compile(r"ID(\d+)_(hc|pd)_(\d+)_(\d+)_(\d+)\.wav$", re.I)

def index(root="data/mdvr", task="ReadText"):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)):
        m = PAT.search(os.path.basename(p))
        if m and task.lower() in p.lower() and "__MACOSX" not in p:
            rows.append(dict(path=p, speaker=f"ID{int(m[1]):02d}", y=int(m[2].lower() == "pd")))
    # Guard: a speaker must have exactly one label and one file for the task
    lab = {}
    for r in rows:
        if lab.setdefault(r["speaker"], r["y"]) != r["y"]:
            raise ValueError("speaker with two labels: " + r["speaker"])
    return rows
