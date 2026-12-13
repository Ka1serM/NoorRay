import bpy

from . import export, helpers, node_badges, noorray, ui
from .engine import (NoorRayRenderEngine, Previews, register_lighting, register_motion, register_render_jobs, unregister_lighting, unregister_motion,
                     unregister_render_jobs)
from .properties import NoorRaySettings, register_node_settings, unregister_node_settings


def register():
    noorray.set_helpers(helpers)
    bpy.utils.register_class(NoorRaySettings)
    bpy.types.Scene.noorray = bpy.props.PointerProperty(type=NoorRaySettings)
    register_node_settings()
    bpy.utils.register_class(NoorRayRenderEngine)
    register_motion()
    register_lighting()
    register_render_jobs()
    ui.register()
    node_badges.register()
    export.register()
    #! The Vulkan device and viewport kernels take seconds, so they are made on a thread at load and a starting viewport only opens a session.
    if not bpy.app.background:
        bpy.app.timers.register(noorray.prepare, first_interval=0.0)


def unregister():
    export.unregister()
    node_badges.unregister()
    ui.unregister()
    Previews.release()
    unregister_render_jobs()
    unregister_lighting()
    unregister_motion()
    bpy.utils.unregister_class(NoorRayRenderEngine)
    unregister_node_settings()
    del bpy.types.Scene.noorray
    bpy.utils.unregister_class(NoorRaySettings)
    noorray.set_helpers(None)
