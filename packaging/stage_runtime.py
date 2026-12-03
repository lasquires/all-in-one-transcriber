import os
import shutil
import sys
from pathlib import Path
import imageio_ffmpeg

source = Path(sys.base_prefix)
root = Path("runtime")
root.mkdir(exist_ok=True)
for name in ("Lib", "DLLs"):
    shutil.copytree(source / name, root / name, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for path in source.glob("*.dll"):
    shutil.copy2(path, root / path.name)
for name in ("python.exe", "pythonw.exe", "LICENSE.txt"):
    if (source / name).exists():
        shutil.copy2(source / name, root / name)
system = Path(os.environ["SystemRoot"]) / "System32"
for name in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll"):
    if not (root / name).exists() and (system / name).exists():
        shutil.copy2(system / name, root / name)
(root / "python311._pth").write_text(".\nLib\nDLLs\nLib\\site-packages\nimport site\n", encoding="ascii")
shutil.copy2("transcribe.py", root / "transcribe.py")
shutil.copy2("packaging/launch.py", root / "launch.py")
shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), root / "ffmpeg.exe")
