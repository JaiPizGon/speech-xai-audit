"""NeuroVoz loader (DECISIONS 2026-12-10 "NeuroVoz replication"). Files are named {HC|PD}_{TASK}_{code}.wav with the
dataset's own numeric speaker code (not a name). Speakers: NV-HC#### / NV-PD####. Tasks: four read sentences."""
import os, re, glob
ROOT = "data/neurovoz_v3"
TASKS = ["PAN_VINO", "PATATA_BLANDA", "PETACA_BLANCA", "SOMBRA"]          # fixed concatenation order
PAT = re.compile(r"^(HC|PD)_(.+)_(\d+)\.wav$")

def index(root=ROOT):
    """[{speaker, y, task, path}] for the tasks in TASKS, wherever the wav sits under root; sorted by speaker, task order."""
    rows, seen = [], set()
    for p in glob.glob(os.path.join(root, "**", "*.wav"), recursive=True):
        m = PAT.match(os.path.basename(p))
        if not m or m[2] not in TASKS or os.path.basename(p) in seen: continue
        seen.add(os.path.basename(p))
        rows.append(dict(speaker=f"NV-{m[1]}{m[3]}", y=int(m[1] == "PD"), task=m[2], path=p))
    return sorted(rows, key=lambda r: (r["speaker"], TASKS.index(r["task"])))
