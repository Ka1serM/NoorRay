import bpy

from . import export, helpers, noorray, ui
from .engine import NoorRayRenderEngine, Previews, register_motion, unregister_motion
from .properties import NoorRaySettings


def register():
    noorray.set_helpers(helpers)
    bpy.utils.register_class(NoorRaySettings)
    bpy.types.Scene.noorray = bpy.props.PointerProperty(type=NoorRaySettings)
    bpy.utils.register_class(NoorRayRenderEngine)
    register_motion()
    ui.register()
    export.register()
    #! The Vulkan device and viewport kernels take seconds, so they are made on a thread at load and a starting viewport only opens a session.
    if not bpy.app.background:
        bpy.app.timers.register(noorray.prepare, first_interval=0.0)


def unregister():
    export.unregister()
    ui.unregister()
    Previews.release()
    unregister_motion()
    bpy.utils.unregister_class(NoorRayRenderEngine)
    del bpy.types.Scene.noorray
    bpy.utils.unregister_class(NoorRaySettings)
    noorray.set_helpers(None)
