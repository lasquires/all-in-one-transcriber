"""Launch the bundled app without a system Python or FFmpeg installation."""
import os
import sys
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
libs = root / "Lib" / "site-packages"
dirs = [root, root / "DLLs", libs / "torch" / "lib", libs / "ctranslate2"]
os.environ["PATH"] = os.pathsep.join([*(str(p) for p in dirs), os.environ.get("PATH", "")])
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
handles = [os.add_dll_directory(str(p)) for p in dirs if p.is_dir()]
import torch
import torchaudio
import transcribe

if "--smoke-test" in sys.argv:
    import urllib.request
    import ctranslate2
    assert transcribe.HAVE_PYANNOTE, "Pyannote could not load"
    subprocess.run([str(root / "ffmpeg.exe"), "-version"], check=True, stdout=subprocess.DEVNULL)
    assert "int8" in ctranslate2.get_supported_compute_types("cpu")
    _, url, _ = transcribe.demo.launch(server_name="127.0.0.1", inbrowser=False, share=False, prevent_thread_lock=True)
    try:
        with urllib.request.urlopen(url + "config", timeout=30) as response:
            assert response.status == 200
        print("Standalone smoke test passed.")
    finally:
        transcribe.demo.close()
else:
    transcribe.demo.launch(server_name="127.0.0.1", inbrowser=True, share=False)
