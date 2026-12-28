"""Offline compliance, syntax, version, and packaging smoke check for MotionSync R187.1."""
import ast
import py_compile
import tempfile
import zipfile
from pathlib import Path

from build import FORBIDDEN_EXTS, ALLOWED_FULL_EXTS, ALLOWED_R155_EXTS, build_package

root = Path(__file__).resolve().parent

# 1. Verify zero forbidden neural network weights anywhere in repo
for p in root.rglob('*'):
    if '.git' in p.parts or '__pycache__' in p.parts or not p.is_file():
        continue
    assert p.suffix.lower() not in FORBIDDEN_EXTS, f'Forbidden weight file in repo: {p}'

# 2. Verify R187.1 version tuple in motionsync_full160/__init__.py
init_text = (root / 'motionsync_full160' / '__init__.py').read_text(encoding='utf-8')
tree = ast.parse(init_text)
version = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'bl_info' for t in node.targets):
        bl_info = ast.literal_eval(node.value)
        version = bl_info.get('version')
assert version == (0, 187, 1), f'Unexpected motionsync_full160 version: {version}'

# 3. Compile all Python files in both add-on packages
compiled = 0
for pkg in ('motionsync_full160', 'motionsync_r155'):
    for py_file in sorted((root / pkg).rglob('*.py')):
        py_compile.compile(str(py_file), doraise=True)
        compiled += 1

# 4. Verify required assets exist
assert (root / 'motionsync_full160' / 'cd29_assets' / 'nan.blend').is_file()
assert (root / 'motionsync_full160' / 'cd29_assets' / 'nv.blend').is_file()
animals = list((root / 'assets' / 'animals').rglob('*.blend')) + list((root / 'assets' / 'animals').rglob('*.glb'))
assert len(animals) == 11, f'Expected 11 animal sample models, found {len(animals)}'

# 5. Test deterministic build into a temp directory
with tempfile.TemporaryDirectory() as tmp:
    out_full = build_package('motionsync_full160', 'MotionSync_R187_1.zip', ALLOWED_FULL_EXTS, Path(tmp))
    with zipfile.ZipFile(out_full) as z:
        names = z.namelist()
    assert len(names) == 74, f'Expected 74 files in R187.1 zip, got {len(names)}'

    out_r155 = build_package('motionsync_r155', 'MotionSync_R155.zip', ALLOWED_R155_EXTS, Path(tmp))
    with zipfile.ZipFile(out_r155) as z:
        assert len(z.namelist()) >= 7

print(f'SMOKE PASS | version={version} | compiled_py={compiled} | r187_1_files=74 | animal_models={len(animals)}')
