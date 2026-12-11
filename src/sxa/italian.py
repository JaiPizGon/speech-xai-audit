"""Italian Parkinson's Voice and Speech loader (DECISIONS 2026-12-09 ~23:30). Folder names are real people's names: they
are never printed, logged or written outside data/. Speakers get pseudonyms IT-HC## / IT-PD## (order: SHA-256 of the
folder path relative to the group directory). Groups used: elderly healthy controls (prefix "22") and PD (prefix "28");
young controls (prefix "15") are excluded. Tasks: reading passages B1, B2."""
import os, re, glob, json, hashlib, unicodedata, difflib

GROUPS = {"22": 0, "28": 1}
TASK = re.compile(r"^(B1|B2)[A-Z]", re.I)
MAP = "data/italian_pvs_pseudonyms.json"

def _norm(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(sorted(re.findall(r"[a-z]+", s)))

def folders(root="data/italian_pvs"):
    """{folder_path: (group, y)} for speaker folders = the directory directly containing the wavs."""
    out = {}
    for g, y in GROUPS.items():
        top = [d for d in glob.glob(os.path.join(root, g + "*")) if os.path.isdir(d)]
        assert len(top) == 1, g
        for w in glob.glob(os.path.join(top[0], "**", "*.wav"), recursive=True):
            out[os.path.dirname(w)] = (g, y)
    return out

def pseudonyms(root="data/italian_pvs", merge=None):
    """Folder -> pseudonym. merge: list of folder pairs (by pseudonym) judged to be one speaker."""
    F = folders(root); P = {}
    for g, y in GROUPS.items():
        fs = sorted([f for f in F if F[f][0] == g], key=lambda f: hashlib.sha256(os.path.relpath(f, root).encode()).hexdigest())
        for i, f in enumerate(fs):
            P[f] = f"IT-{'PD' if y else 'HC'}{i + 1:02d}"
    for a, b in (merge or []):                         # b's folder becomes speaker a
        for f in P:
            if P[f] == b: P[f] = a
    return P

def duplicate_candidates(root="data/italian_pvs", thr=0.8):
    """Pairs of pseudonyms (same group) whose normalised folder names are similar; names are not returned."""
    F = folders(root); P = pseudonyms(root); out = []
    fs = sorted(F, key=lambda f: P[f])
    for i, a in enumerate(fs):
        for b in fs[i + 1:]:
            if F[a][0] != F[b][0]: continue
            r = difflib.SequenceMatcher(None, _norm(os.path.basename(a)), _norm(os.path.basename(b))).ratio()
            if r >= thr: out.append((P[a], P[b], round(r, 3)))
    return out

def index(root="data/italian_pvs"):
    """Rows (path, speaker, y, task, folder_pseudonym) for B1/B2, after merging the pairs stored in MAP (data/, gitignored)."""
    merge = json.load(open(MAP))["merge"] if os.path.exists(MAP) else []
    F = folders(root); P0 = pseudonyms(root); P = pseudonyms(root, merge); rows = []
    for f in sorted(F, key=lambda f: P0[f]):
        for w in sorted(glob.glob(os.path.join(f, "*.wav"))):
            m = TASK.match(os.path.basename(w))
            if m:
                rows.append(dict(path=w, speaker=P[f], y=F[f][1], task=m[1].upper(), folder=P0[f]))
    return rows
