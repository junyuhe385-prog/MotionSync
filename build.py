"""Build distributable MotionSync ZIP packages (zero engine / zero weights).

Usage:
    python build.py            # builds MotionSync_R187_1.zip from motionsync_full160/
    python build.py --r155     # builds legacy MotionSync_R155.zip from motionsync_r155/
"""
from pathlib import Path
import hashlib
import sys
import zipfile

FORBIDDEN_EXTS = {'.task', '.onnx', '.ckpt', '.pth', '.pt', '.safetensors', '.bin', '.xml', '.pkl'}
ALLOWED_FULL_EXTS = {'.py', '.json', '.txt', '.blend'}
ALLOWED_R155_EXTS = {'.py', '.json', '.txt'}


def build_package(src_name: str, zip_name: str, allowed_exts: set, out_dir: Path | None = None) -> Path:
    root = Path(__file__).resolve().parent
    src_dir = root / src_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f'Missing source package directory: {src_dir}')
    target = (out_dir or root) / zip_name
    files = sorted(
        p for p in src_dir.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() != '.pyc'
    )
    packed = []
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            ext = p.suffix.lower()
            if ext in FORBIDDEN_EXTS:
                raise RuntimeError(f'Forbidden weight/binary file detected: {p}')
            if ext not in allowed_exts:
                raise RuntimeError(f'Unexpected file extension in {src_name}: {p}')
            arc = p.relative_to(root).as_posix()
            info = zipfile.ZipInfo(arc)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
            packed.append(arc)

    with zipfile.ZipFile(target, 'r') as z:
        for name in z.namelist():
            if Path(name).suffix.lower() in FORBIDDEN_EXTS:
                raise RuntimeError(f'Forbidden file found in archive: {name}')

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f'{digest}  {target.name}  ({target.stat().st_size} bytes, {len(packed)} files)')
    return target


if __name__ == '__main__':
    if '--r155' in sys.argv[1:]:
        build_package('motionsync_r155', 'MotionSync_R155.zip', ALLOWED_R155_EXTS)
    else:
        build_package('motionsync_full160', 'MotionSync_R187_1.zip', ALLOWED_FULL_EXTS)
