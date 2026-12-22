import os

from debiased_spatial_whittle.backend import BackendManager

backend = os.environ.get("SDW_TEST_BACKEND")
if backend is not None:
    BackendManager.set_backend(backend)
    if BackendManager.backend_name != backend:
        raise RuntimeError(
            f"Requested {backend} backend, but {BackendManager.backend_name} was selected"
        )
