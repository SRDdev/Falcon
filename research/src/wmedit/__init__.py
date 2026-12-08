"""Protect Hugging Face Hub downloads on Google Drive FUSE mounts in Colab.

Google Drive FUSE mounts (`/content/drive/...`) have flush-lag and poor concurrent `mmap` behaviour when `hf_xet`
reconstructs multi-GB model weights directly on Drive, causing `SafetensorError: header too large` or truncated
pickle reads. Redirect `HF_HOME` onto local disk (`/content/hf_cache`) unless `FALCON_KEEP_DRIVE_HF_CACHE=1`, and
disable `hf_xet` by default.
"""
import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
_hf_home = os.environ.get("HF_HOME", "")
if _hf_home.startswith("/content/drive") and not os.environ.get("FALCON_KEEP_DRIVE_HF_CACHE"):
    _local_cache = "/content/hf_cache"
    os.makedirs(_local_cache, exist_ok=True)
    os.environ["HF_HOME"] = _local_cache
    os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
    os.environ.pop("TRANSFORMERS_CACHE", None)
    warnings.warn(
        f"Redirected HF_HOME from Drive FUSE ({_hf_home}) to local SSD ({_local_cache}) to prevent "
        "safetensors/xet corruption. Experiment outputs remain on Drive."
    )
