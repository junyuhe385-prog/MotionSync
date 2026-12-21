"""Run with Python 3.10+ in the source checkout."""
from pathlib import Path
import zipfile, hashlib

FORBIDDEN_EXTS = {'.task', '.onnx', '.ckpt', '.pth', '.pt', '.bin', '.xml', '.pkl'}
root = Path(__file__).resolve().parent
target = root / 'MotionSync_R155.zip'
with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted((root / 'motionsync_r155').iterdir()):
        if p.is_file() and p.suffix in ('.py', '.json', '.txt'):
            assert p.suffix.lower() not in FORBIDDEN_EXTS, f'Forbidden weight file: {p}'
            item = zipfile.ZipInfo(p.relative_to(root).as_posix())
            z.writestr(item, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

with zipfile.ZipFile(target, 'r') as z:
    names = z.namelist()
    for n in names:
        assert Path(n).suffix.lower() not in FORBIDDEN_EXTS, f'Forbidden file in zip: {n}'

print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name, f'({target.stat().st_size} bytes, {len(names)} files)')
