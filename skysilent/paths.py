"""Where things live, and the one place that points Lipflow at this repo instead of the user's own Lipflow data."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SKYSILENT_DATA", ROOT / "data"))  # your recordings, tuned readers and logs; SKYSILENT_DATA moves it
MODELS, SCRIPT = ROOT / "models", ROOT / "script"
TAKES = DATA / "takes"

# Must be set before anything from lipflow is imported: lipflow.paths reads it at import time.
os.environ["LIPFLOW_HOME"] = str(DATA / "lipflow_home")

import lipflow.vsr as _vsr  # noqa: E402

_vsr.MODELS = str(MODELS)
import lipflow.train_lm as _train_lm  # noqa: E402

_train_lm.SPM = str(MODELS / "lm" / "unigram5000.model")
FACE_MODEL = str(MODELS / "face_landmarker.task")

import lipflow.bench as _bench  # noqa: E402
from lipflow.face import FaceTracker as _FaceTracker  # noqa: E402

_FaceTracker.__init__.__defaults__ = (FACE_MODEL,)
_bench.SAMPLES, _bench.CACHE = str(DATA / "samples"), str(DATA / "samples" / "bench.npz")
