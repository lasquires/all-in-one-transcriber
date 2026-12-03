import hashlib
import shutil
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

runtime, launcher, output = map(Path, sys.argv[1:])
output.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as temp:
    archive = Path(temp) / "payload.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        for path in sorted(runtime.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                z.write(path, path.relative_to(runtime).as_posix())
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    with output.open("wb") as out:
        with launcher.open("rb") as f:
            shutil.copyfileobj(f, out)
        with archive.open("rb") as f:
            shutil.copyfileobj(f, out)
        out.write(struct.pack("<Q", archive.stat().st_size) + digest.digest() + b"AIOSTT01")
print(f"{output}: {output.stat().st_size / 1024**2:.1f} MiB")
