import sys, os, json, tempfile, hashlib, subprocess, concurrent.futures, shutil, importlib.metadata
from pathlib import Path

here = Path(__file__).resolve().parent
packages = json.loads((here / 'wheels.json').read_text('utf8'))

DEFAULT_VARIANT = 'full'
MODELS = {
    'lite': (
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
        '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a',
        5777746,
    ),
    'full': (
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
        '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1',
        9398198,
    ),
    'heavy': (
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
        '64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b',
        30664242,
    ),
}


def validate_variant(variant):
    v = (variant or DEFAULT_VARIANT).lower()
    if v not in MODELS:
        raise ValueError(f'Unknown model variant: {variant!r} (expected one of {sorted(MODELS)})')
    return v


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def model_file(d, variant=DEFAULT_VARIANT):
    v = validate_variant(variant)
    p = d / f'pose_{v}.task'
    if p.exists():
        return p
    if v == 'full' and (d / 'pose.task').exists():
        return d / 'pose.task'
    return p


def wheels_ok(d):
    lib = d / 'lib'
    if not lib.is_dir():
        return False
    found = {m.name.lower(): m.version for m in importlib.metadata.distributions(path=[str(lib)])}
    return all(found.get(name.lower()) == v for name, v, *_ in packages)


def _fetch_file(url, h, cache, tmp_dir):
    dst = cache / url.split('/')[-1]
    if not dst.exists() or digest(dst) != h:
        tmp = tmp_dir / dst.name
        subprocess.run(
            [str(Path(os.environ['SystemRoot']) / 'System32/curl.exe'), '-q', '-fsSL', '--proto', '=https', '--retry', '3', '--max-time', '240', url, '-o', str(tmp)],
            check=True,
        )
        if digest(tmp) != h:
            raise ValueError('SHA256 failed ' + dst.name)
        tmp.replace(dst)
    print('Verified', dst.name, flush=True)
    return str(dst)


def verify(d, variant=DEFAULT_VARIANT):
    v = validate_variant(variant)
    mf = model_file(d, v)
    if not mf.is_file() or digest(mf) != MODELS[v][1]:
        raise ValueError(f'Model SHA256 error ({v}): {mf}')
    lib = d / 'lib'
    found = {m.name.lower(): m.version for m in importlib.metadata.distributions(path=[str(lib)])}
    for name, ver, *_ in packages:
        if found.get(name.lower()) != ver:
            raise RuntimeError('Repair required: ' + name)
    sys.path.insert(0, str(lib))
    import mediapipe as mp, cv2, numpy
    for mod in (mp, cv2, numpy):
        if not Path(mod.__file__).resolve().is_relative_to(lib.resolve()):
            raise RuntimeError('Dependency isolation error')
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=mf.read_bytes())
    )
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts):
        pass
    print(f'OK variant={v} mp={mp.__version__} numpy={numpy.__version__} cv2={cv2.__version__}', flush=True)


def install(root, variant=DEFAULT_VARIANT):
    v = validate_variant(variant)
    if sys.version_info[:2] != (3, 13) or sys.platform != 'win32' or sys.maxsize < 2**32:
        raise RuntimeError('Windows x64 Blender 5.3.1 Python 3.13 required')
    root.mkdir(parents=True, exist_ok=True)
    cache = root / 'downloads'
    cache.mkdir(exist_ok=True)
    url, h, _ = MODELS[v]

    # Fast model-switch path: reuse existing verified 18 Python wheels if active env is intact.
    active_file = root / 'active'
    if active_file.is_file():
        existing_name = active_file.read_text().strip()
        existing = root / existing_name
        if existing.is_dir() and wheels_ok(existing):
            print(f'Reusing active environment {existing_name} for model={v}', flush=True)
            with tempfile.TemporaryDirectory(dir=root, prefix='dl-') as tmp_s:
                tmp_dir = Path(tmp_s)
                fetched = _fetch_file(url, h, cache, tmp_dir)
                target_tmp = existing / f'pose_{v}.task.tmp'
                shutil.copyfile(fetched, target_tmp)
                if digest(target_tmp) != h:
                    target_tmp.unlink(missing_ok=True)
                    raise ValueError(f'Copy SHA256 failed for {v}')
                target_tmp.replace(existing / f'pose_{v}.task')
            subprocess.run([sys.executable, '-I', __file__, 'check', str(existing), v], check=True)
            return

    d = Path(tempfile.mkdtemp(dir=root, prefix='env-'))
    try:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            files = list(pool.map(lambda pair: _fetch_file(pair[0], pair[1], cache, d), [x[2:] for x in packages] + [(url, h)]))
        shutil.copyfile(files[-1], d / f'pose_{v}.task')
        wheel = next((Path(sys.prefix) / 'Lib/ensurepip/_bundled').glob('pip-*.whl'), None)
        cmd = [sys.executable, '-I']
        if wheel:
            cmd += ['-c', "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')", str(wheel)]
        else:
            cmd += ['-m', 'pip']
        subprocess.run(cmd + ['--isolated', 'install', '--no-index', '--no-deps', '--no-compile', '--target', str(d / 'lib'), *files[:-1]], check=True)
        subprocess.run([sys.executable, '-I', __file__, 'check', str(d), v], check=True)
        tmp = root / (d.name + '.tmp')
        tmp.write_text(d.name)
        tmp.replace(active_file)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise


if __name__ == '__main__':
    cmd = sys.argv[1]
    root = Path(sys.argv[2]).resolve()
    if cmd == 'install':
        variant = validate_variant(sys.argv[3] if len(sys.argv) > 3 else DEFAULT_VARIANT)
        install(root, variant)
    elif cmd == 'check':
        variant = validate_variant(sys.argv[3] if len(sys.argv) > 3 else DEFAULT_VARIANT)
        verify(root, variant)
    elif cmd == 'verify':
        variant = validate_variant(sys.argv[3] if len(sys.argv) > 3 else DEFAULT_VARIANT)
        d = root / (root / 'active').read_text().strip()
        verify(d, variant)
    elif cmd == 'extract':
        video, out, n = sys.argv[3], sys.argv[4], sys.argv[5]
        variant = validate_variant(sys.argv[6] if len(sys.argv) > 6 else DEFAULT_VARIANT)
        d = root / (root / 'active').read_text().strip()
        verify(d, variant)
        sys.path.insert(0, str(here))
        from worker import run
        run(d, video, out, n, variant)
    else:
        raise ValueError(f'Unknown command: {cmd!r}')
