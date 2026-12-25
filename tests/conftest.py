"""Test-only execution settings.

The frozen random forests use joblib's threading backend inside sklearn.
Some sandboxed Windows environments block the named pipes that joblib's
ThreadPool needs. The model predictions are deterministic, so tests run the
same trees sequentially without changing any model, feature or threshold.
"""

import joblib.parallel as _joblib_parallel

_joblib_parallel.DEFAULT_BACKEND = "sequential"
_joblib_parallel.DEFAULT_THREAD_BACKEND = "sequential"
