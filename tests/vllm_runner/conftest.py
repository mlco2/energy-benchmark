"""utils.logging opens a FileHandler on ./events.jsonl at import time; import it once
from a scratch directory so the suite never writes into the repo root."""
import os
import tempfile

_cwd = os.getcwd()
_tmp = tempfile.mkdtemp(prefix="vllm-runner-tests-")
os.chdir(_tmp)
try:
    import utils.logging  # noqa: F401
except Exception:
    pass
finally:
    os.chdir(_cwd)
