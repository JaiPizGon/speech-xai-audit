"""Runs in .venv-disvoice ONLY (Python 3.10). DisVoice @3d7a736 (MIT), no DisVoice file edited (DECISIONS 2026-12-09):
1. disvoice/__init__.py cannot import on a case-sensitive file system (it imports .glottal.glottal / .prosody.prosody,
   the files are Glottal.py / Prosody.py) and pulls in the phonological module (phonet, TensorFlow), which we do not use.
   We register `disvoice` as a bare package (its __path__ only, __init__ not executed) and load the four module files.
2. praat_formants() shells out to a `praat` binary; here the SAME script (disvoice/praat/FormantsPraat.praat, same
   argument list) is run through Parselmouth 0.4.5 (Praat 6.1.38, GPLv3; user decision 2026-12-09).
Usage: from sxa_disvoice import Glottal, Phonation, Prosody, Articulation"""
import os, sys, types, importlib.util, warnings
warnings.filterwarnings("ignore")
DV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "DisVoice", "disvoice"))
pkg = types.ModuleType("disvoice"); pkg.__path__ = [DV]; sys.modules["disvoice"] = pkg
import parselmouth.praat
import disvoice.praat.praat_functions as PF_pkg            # used by articulation
sys.path.append(DV)
import praat.praat_functions as PF_top                      # used by phonation / prosody (only with pitch_method 'praat')
_SCRIPT = os.path.join(DV, "praat", "FormantsPraat.praat")

def praat_formants(audio_filename, results_filename, sizeframe, step, n_formants=5, max_formant=5500):
    """Same arguments, in the same order, as DisVoice's command string."""
    parselmouth.praat.run_file(_SCRIPT, audio_filename, results_filename, n_formants, max_formant, float(sizeframe) / 2, float(step))

def _no_praat(*a, **k):
    raise RuntimeError("praat_vuv called: pitch_method must stay 'rapt' (DisVoice default)")

for m in (PF_pkg, PF_top):
    m.praat_formants = praat_formants; m.praat_vuv = _no_praat

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(DV, rel)); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

Glottal = _load("dv_glottal", "glottal/Glottal.py").Glottal
Phonation = _load("dv_phonation", "phonation/phonation.py").Phonation
Prosody = _load("dv_prosody", "prosody/Prosody.py").Prosody
Articulation = _load("dv_articulation", "articulation/articulation.py").Articulation
