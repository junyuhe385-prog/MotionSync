"""Blender background smoke test. Run in an empty temporary profile only."""
import bpy, sys, os
from pathlib import Path

assert bpy.app.background and os.environ.get("BLENDER_USER_SCRIPTS") and os.environ.get("BLENDER_USER_CONFIG")
root = Path(__file__).resolve().parent
assert bpy.ops.preferences.addon_install(filepath=str(root / 'MotionSync_R155.zip'), overwrite=True) == {'FINISHED'}
assert bpy.ops.preferences.addon_enable(module='motionsync_r155') == {'FINISHED'}
import motionsync_r155 as m

c = bpy.context
# Verify 3-tier model selector property
assert c.scene.ms155.model_variant == 'full', c.scene.ms155.model_variant
for v in ('lite', 'heavy', 'full'):
    c.scene.ms155.model_variant = v
    assert c.scene.ms155.model_variant == v
print('MODEL SELECTOR PASS (lite/full/heavy)')

c.scene.frame_set(6)
assert bpy.ops.ms155.demo() == {'FINISHED'}
assert len(c.active_object.pose.bones) == 22
assert bpy.ops.ms155.jump(idx=1) == {'FINISHED'} and c.scene.frame_current == 100
assert bpy.ops.ms155.restore() == {'FINISHED'} and c.scene.frame_current == 6
assert bpy.ops.ms155.local(mode='install', consent=False) == {'CANCELLED'}

if '--' in sys.argv:
    args = sys.argv[sys.argv.index('--') + 1:]
    if args:
        variant = 'full'
        if '--variant' in args:
            vi = args.index('--variant')
            variant = args[vi + 1]
            args = args[:vi] + args[vi + 2:]
        assert len(args) == 2 and args[0] == '--accept-personal-evaluation'
        c.scene.ms155.model_variant = variant
        c.scene.ms155.video = str(Path(args[1]).resolve(strict=True))
        for mode in ['install', 'verify', 'extract']:
            assert bpy.ops.ms155.local(mode=mode, consent=True) == {'FINISHED'}
            assert m.proc.wait(timeout=900) == 0, m.logpath
        assert bpy.ops.ms155.person(person=1) == {'FINISHED'}
        assert c.scene.frame_end >= 2
        print('CPU PASS', variant, c.scene.frame_end)

assert bpy.ops.preferences.addon_disable(module='motionsync_r155') == {'FINISHED'}
print('SMOKE PASS')
