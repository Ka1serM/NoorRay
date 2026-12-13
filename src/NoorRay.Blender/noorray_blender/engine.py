import collections
import math
import threading
import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from gpu_extras.presets import draw_texture_2d

from . import noorray
from .properties import cycles_settings

#! Updates of these data-blocks change nothing that the session holds.
IGNORED_UPDATES = (bpy.types.Screen, bpy.types.WorkSpace)
SHUTTER_CURVE_SAMPLES = 256
FINAL_UPDATE_INTERVAL = 1.0
MAX_REPORTED_WARNINGS = 8
#! The seconds between two checks of a viewport that waits for the GPU; Blender runs its timers at most about every 5 ms.
READY_POLL_INTERVAL = 0.002
#! The seconds over which the viewport counts the frames that it showed for its frame rate.
FRAME_RATE_WINDOW = 1.0
#! The seconds that the view must keep one size before the film takes it; until then the view stretches the film of the old size.
RESIZE_SETTLE = 0.25
#! The seconds without a change after which the viewport reads the motion keys again; each read evaluates the scene once per key.
MOTION_SETTLE = 0.15
#! Updates of these data-blocks keep the transforms and the vertices that the motion keys hold.
MOTION_KEEPING_UPDATES = (bpy.types.Material, bpy.types.World, bpy.types.Image, bpy.types.NodeTree, bpy.types.Texture, bpy.types.Light, bpy.types.Camera)
#! The samples of a material preview; the denoiser cleans the rest.
PREVIEW_SAMPLES = 32
#! Blender is Z-up and NoorRay is Y-up.
Y_UP = np.array(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


def rows(matrix):
    return tuple(float(value) for value in matrix[:3].reshape(-1))


#! The border as pixel columns and rows, left to right and bottom to top; at least one pixel.
def border_pixels(border, width, height):
    left, right, bottom, top = border
    x = min(max(int(left * width), 0), width - 1)
    y = min(max(int(bottom * height), 0), height - 1)
    return x, y, max(min(int(right * width), width), x + 1), max(min(int(top * height), height), y + 1)


#! The part of the scene camera's image that the view covers: left, top, right, bottom.
def camera_window(projection, scene):
    corners = np.array([tuple(corner) + (1.0,) for corner in scene.camera.data.view_frame(scene=scene)], dtype=np.float64)
    clip = corners @ projection.T
    frame = clip[:, :2] / clip[:, 3:]
    (left, bottom), (right, top) = frame.min(axis=0), frame.max(axis=0)
    return tuple(float(value) for value in ((-1.0 - left) / (right - left), (top - 1.0) / (top - bottom), (1.0 - left) / (right - left),
                                            (top + 1.0) / (top - bottom)))


#! Reads the camera out of the projection matrix, so that the zoom and offset of a camera view carry over.
def view_camera(region_data, scene, projection):
    camera_to_world = Y_UP @ np.array(region_data.view_matrix.inverted(), dtype=np.float64)
    view = {}
    if region_data.is_perspective:
        view["vertical_fov"] = 2.0 * math.atan(1.0 / projection[1][1])
        view["shift_x"], view["shift_y"] = projection[0][2], projection[1][2]
        view["near"] = projection[2][3] / (projection[2][2] - 1.0)
        view["far"] = projection[2][3] / (projection[2][2] + 1.0)
    else:
        view["orthographic"] = True
        view["orthographic_height"] = 2.0 / projection[1][1]
        view["shift_x"], view["shift_y"] = -projection[0][3], -projection[1][3]
        near = (projection[2][3] + 1.0) / projection[2][2]
        far = (projection[2][3] - 1.0) / projection[2][2]
        #! An orthographic view clips from a negative near plane, but NoorRay starts its rays at the camera.
        camera_to_world = camera_to_world @ np.array(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -near), (0, 0, 0, 1)), dtype=np.float64)
        view["near"], view["far"] = 0.0, far - near
    #! The aspect of the view, which the film does not have while it keeps its old size during a resize.
    view["aspect"] = projection[1][1] / projection[0][0]
    camera = scene.camera
    if region_data.view_perspective == "CAMERA" and camera is not None and camera.type == "CAMERA":
        view["through_camera"] = True
        if camera.data.type == "PANO":
            view["window"] = camera_window(projection, scene)
    view["transform"] = rows(camera_to_world)
    return view


#! The settings of the shading popover that light a rendered viewport, as Cycles reads them.
LIGHTING_PROPERTIES = ("use_scene_world_render", "use_scene_lights_render", "studio_light", "studiolight_rotate_z", "studiolight_intensity",
                       "studiolight_background_alpha")
#! Counts the changes of those settings; the popover changes no data-block, so a viewport learns of a change only through this count.
LIGHTING_CHANGES = [0]


def count_lighting_change():
    LIGHTING_CHANGES[0] += 1
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


#! Blender drops the subscriptions of the message bus when it loads a file.
@bpy.app.handlers.persistent
def subscribe_lighting(*arguments):
    bpy.msgbus.clear_by_owner(LIGHTING_CHANGES)
    for name in LIGHTING_PROPERTIES:
        bpy.msgbus.subscribe_rna(key=(bpy.types.View3DShading, name), owner=LIGHTING_CHANGES, args=(), notify=count_lighting_change)


def register_lighting():
    subscribe_lighting()
    bpy.app.handlers.load_post.append(subscribe_lighting)


def unregister_lighting():
    bpy.app.handlers.load_post.remove(subscribe_lighting)
    bpy.msgbus.clear_by_owner(LIGHTING_CHANGES)


#! Final renders keep their engine between frames like Persistent Data, so animations denoise as one stream and sync only changes.
RENDER_JOBS = [0]
PERSISTENT_DATA = {}


@bpy.app.handlers.persistent
def keep_render_engine(scene, *arguments):
    RENDER_JOBS[0] += 1
    if scene.render.engine != "NOORRAY" or scene.render.use_persistent_data:
        return
    PERSISTENT_DATA[scene.name] = False
    scene.render.use_persistent_data = True


@bpy.app.handlers.persistent
def restore_render_engine(scene, *arguments):
    if PERSISTENT_DATA.pop(scene.name, None) is not None:
        scene.render.use_persistent_data = False


def register_render_jobs():
    bpy.app.handlers.render_init.append(keep_render_engine)
    bpy.app.handlers.render_complete.append(restore_render_engine)
    bpy.app.handlers.render_cancel.append(restore_render_engine)


def unregister_render_jobs():
    bpy.app.handlers.render_cancel.remove(restore_render_engine)
    bpy.app.handlers.render_complete.remove(restore_render_engine)
    bpy.app.handlers.render_init.remove(keep_render_engine)


#! Cycles' lighting of a rendered viewport from the shading popover: the scene world and lights, or a studio light in place of the world.
def viewport_lighting(space):
    shading = space.shading
    lighting = {"scene_world": shading.use_scene_world_render, "scene_lights": shading.use_scene_lights_render}
    if not shading.use_scene_world_render:
        lighting.update(studio_light=shading.selected_studio_light.path, rotation=shading.studiolight_rotate_z, intensity=shading.studiolight_intensity,
                        background_alpha=shading.studiolight_background_alpha)
    return lighting


#! What the film placement reads from the view each frame; the scene part of it changes only with a view update. RNA matrices read live, so they are copied.
def placement_key(context):
    region, data, space = context.region, context.region_data, context.space_data
    return (data.window_matrix.copy(), data.view_matrix.copy(), data.view_perspective, region.width, region.height, space.use_render_border,
            space.render_border_min_x, space.render_border_max_x, space.render_border_min_y, space.render_border_max_y)


#! A selection change updates objects without a change of their transform, geometry or shading.
def changes_scene(update):
    if isinstance(update.id, IGNORED_UPDATES):
        return False
    if not isinstance(update.id, bpy.types.Object):
        return True
    return update.is_updated_transform or update.is_updated_geometry or update.is_updated_shading


#! An update that can move an object or a vertex at another time of the shutter; the frame and the shutter of a scene are in the motion signature.
def changes_motion(update):
    if isinstance(update.id, IGNORED_UPDATES + MOTION_KEEPING_UPDATES + (bpy.types.Scene,)):
        return False
    if not isinstance(update.id, bpy.types.Object):
        return True
    return update.is_updated_transform or update.is_updated_geometry


#! The viewports with motion blur; each reads new keys once its changes settle, and at once on a frame change, before it draws the frame.
MOTION_VIEWPORTS = []


#! Blender calls the frame change handlers before the view updates of the new frame, once for the depsgraph of each view layer; a final render calls them for its own.
@bpy.app.handlers.persistent
def read_frame_motion(scene, depsgraph):
    if NoorRayRenderEngine.sampling_motion or depsgraph is None or depsgraph.mode != "VIEWPORT":
        return
    for engine in list(MOTION_VIEWPORTS):
        try:
            if engine.motion_source == (scene.name, depsgraph.view_layer.name):
                engine.read_frame_motion(scene, depsgraph)
        except ReferenceError:
            MOTION_VIEWPORTS.remove(engine)


def register_motion():
    if read_frame_motion not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(read_frame_motion)


def unregister_motion():
    if read_frame_motion in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(read_frame_motion)
    MOTION_VIEWPORTS.clear()


#! The film rows run top down and Blender's bottom up; foreach_set copies in milliseconds where an assignment of rect takes seconds.
def show(combined, pixels):
    combined.rect.foreach_set(pixels[::-1].ravel())


#! Cycles' mist falls from 1 in the distance to 0 at the camera.
def mist(scene, depth):
    settings = scene.world.mist_settings if scene.world is not None else None
    start, length, falloff = (settings.start, settings.depth, settings.falloff) if settings is not None else (5.0, 25.0, "QUADRATIC")
    value = np.clip((depth - start) / max(length, 1e-6), 0.0, 1.0)
    if falloff == "LINEAR":
        return value
    return value * value if falloff == "QUADRATIC" else np.sqrt(value)


def write_passes(scene, session, passes, view):
    shape = (session.height, session.width)
    for name, channels in (("Normal", 3), ("Diffuse Color", 3), ("Noisy Image", 4)):
        if (target := passes.find_by_name(name, view)) is not None:
            values = np.empty((*shape, channels), np.float32)
            session.read_pass(name, values)
            show(target, values)
    depth_pass, mist_pass = passes.find_by_name("Depth", view), passes.find_by_name("Mist", view)
    if depth_pass is None and mist_pass is None:
        return
    depth = np.empty((*shape, 1), np.float32)
    session.read_pass("Depth", depth)
    if depth_pass is not None:
        show(depth_pass, depth)
    if mist_pass is not None:
        show(mist_pass, np.ascontiguousarray(mist(scene, depth)))


#! The sensor side in millimetres that Blender measures the shift along; Auto fits the sensor width to the larger image side.
def fitted_sensor(camera):
    return camera.sensor_height if camera.sensor_fit == "VERTICAL" else camera.sensor_width


#! The size of the final image in pixels.
def scene_size(scene):
    scale = scene.render.resolution_percentage / 100.0
    return max(int(scene.render.resolution_x * scale), 1), max(int(scene.render.resolution_y * scale), 1)


#! Blender binds the texture of a GPUTexture when it draws with it, and the session finds the OpenGL texture by that binding.
def bind_texture(texture):
    shader = gpu.shader.from_builtin("IMAGE")
    corner = ((0.0, 0.0),) * 3
    batch = batch_for_shader(shader, "TRIS", {"pos": corner, "texCoord": corner})
    shader.uniform_sampler("image", texture)
    batch.draw(shader)


#! The CPU copy of a Blender that cannot share images: a storage buffer takes the film as half floats and a shader unpacks it into an RGBA16F texture.
class FilmCopy:
    def __init__(self, session, width, height):
        session.open_copy()
        self.size = width, height
        self.words = gpu.types.Buffer("UINT", width * height * 2)
        self.storage = gpu.types.GPUStorageBuf(self.words)
        self.offscreen = gpu.types.GPUOffScreen(width, height, format="RGBA16F")
        self.shader = film_copy_shader()
        self.batch = batch_for_shader(self.shader, "TRIS", {"pos": ((-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0))})
        self.shown = False

    #! Takes the newest finished frame and returns True; the texture keeps the last frame until a new one is finished.
    def update(self, session):
        if not session.read_copy(self.words):
            return False
        self.storage.update(self.words)
        with self.offscreen.bind():
            self.shader.bind()
            self.shader.uniform_int("width", self.size[0])
            self.shader.storage_block("packed", self.storage)
            self.batch.draw(self.shader)
        self.shown = True
        return True

    @property
    def texture(self):
        return self.offscreen.texture_color if self.shown else None


FILM_COPY_SHADER = None


def film_copy_shader():
    global FILM_COPY_SHADER
    if FILM_COPY_SHADER is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("INT", "width")
        info.storage_buf(0, "uint", "packed[]", qualifiers={"READ"})
        info.vertex_in(0, "VEC2", "pos")
        info.fragment_out(0, "VEC4", "color")
        info.vertex_source("void main() { gl_Position = vec4(pos, 0.0, 1.0); }")
        info.fragment_source("void main() {\n"
                             "  int index = (int(gl_FragCoord.y) * width + int(gl_FragCoord.x)) * 2;\n"
                             "  color = vec4(unpackHalf2x16(packed[index]), unpackHalf2x16(packed[index + 1]));\n"
                             "}")
        FILM_COPY_SHADER = gpu.shader.create_from_info(info)
    return FILM_COPY_SHADER


#! The frame offsets of the motion keys, evenly over the shutter interval, and the times in [0, 1] of it at evenly spaced quantiles of the shutter curve.
def shutter(scene):
    render = scene.render
    if not render.use_motion_blur or render.motion_blur_shutter <= 0.0:
        return [], []
    mapping = render.motion_blur_shutter_curve
    mapping.initialize()
    positions = (np.arange(SHUTTER_CURVE_SAMPLES) + 0.5) / SHUTTER_CURVE_SAMPLES
    weights = np.array([max(mapping.evaluate(mapping.curves[0], position), 0.0) for position in positions])
    if weights.sum() <= 0.0:
        return [], []
    area = np.concatenate(((0.0,), np.cumsum(weights) / weights.sum()))
    quantiles = np.interp(np.linspace(0.0, 1.0, SHUTTER_CURVE_SAMPLES + 1), area, np.linspace(0.0, 1.0, SHUTTER_CURVE_SAMPLES + 1))
    start = {"START": 0.0, "CENTER": -0.5, "END": -1.0}[render.motion_blur_position]
    keys = (np.linspace(0.0, 1.0, scene.noorray.motion_steps) + start) * render.motion_blur_shutter
    return list(keys), list(quantiles)


#! Blender renders the previews on a job thread, one after another or at the same time; one session renders them in turn.
class Previews:
    lock = threading.Lock()
    session = None

    #! A new viewport or final render engine takes over the idle preview session's memory and compiled kernels.
    @classmethod
    def release(cls):
        if cls.lock.acquire(blocking=False):
            cls.session = None
            cls.lock.release()


def report_warnings(engine, session):
    warnings = list(dict.fromkeys(session.warnings))
    for warning in warnings[:MAX_REPORTED_WARNINGS]:
        engine.report({"WARNING"}, f"NoorRay: {warning}")
    if len(warnings) > MAX_REPORTED_WARNINGS:
        engine.report({"WARNING"}, f"NoorRay: {len(warnings) - MAX_REPORTED_WARNINGS} more warnings")


class NoorRayRenderEngine(bpy.types.RenderEngine):
    #! True while a viewport moves the scene through the shutter; every viewport ignores the updates of those frame changes, which end at the frame of before.
    sampling_motion = False
    bl_idname = "NOORRAY"
    bl_label = "NoorRay"
    bl_use_preview = True
    bl_use_shading_nodes_custom = False
    bl_use_eevee_viewport = True

    def __init__(self, *arguments, **keywords):
        super().__init__(*arguments, **keywords)
        self.session = None
        self.settings = None
        self.view = None
        self.pixels = None
        self.texture = None
        #! The last shared texture that holds a frame, drawn while a new texture of another size has none.
        self.shown = None
        #! The size of the film, and the new size of the view with the time it first had it while it is changing.
        self.film = None
        self.resizing = None
        #! Only a drawing OpenGL Blender shares the film on the GPU; after a failure the film goes through the CPU until the region size changes.
        self.shares = not bpy.app.background and gpu.platform.backend_type_get() == "OPENGL"
        #! Blender's Vulkan backend cannot share images with another Vulkan device, so the viewport says that its copy goes through the CPU.
        self.backend_warning = None if bpy.app.background or self.shares else "Slow CPU copy: GPU Backend Vulkan, use OpenGL"
        self.film_copy = None
        self.fast_copy = True
        self.unshared = None
        self.reported = set()
        self.error = None
        #! False until a sync succeeds; a failed sync clears the scene, so the next update syncs all of it again.
        self.synced = False
        #! The lighting of the shading popover that the session holds, and the count of LIGHTING_CHANGES that it reflects.
        self.lighting = None
        self.lighting_changes = -1
        #! The frame of the settings that the session holds.
        self.settings_frame = None
        #! The inputs of the film placement and the placement they give, read again only when an input or the scene changes.
        self.placement_key = None
        self.placement = None
        #! The times at which the viewport rendered a frame, over the last FRAME_RATE_WINDOW seconds.
        self.frame_times = collections.deque()
        #! True while a timer waits for the session to have work for a redraw.
        self.polling = False
        #! Whether the viewport was paused at the last update, and the last drawn texture with its place, which a paused viewport keeps showing.
        self.paused = False
        self.drawn = None
        #! The frame and the shutter of the motion keys that the viewport session holds, or None without keys.
        self.motion = None
        #! The time from which the viewport may read stale motion keys, the scene and the view layer to read, and whether a timer waits for that time.
        self.motion_due = None
        self.motion_source = None
        self.motion_waiting = False
        #! Whether the keys come from the frame change that the next view update syncs; that update moves the objects to the frame of the keys.
        self.motion_fresh = False
        #! Whether read_motion sets the frame of the view again; the view update of that frame syncs the scene, since no later update lists its changes.
        self.motion_restoring = False
        #! The time of the last frame change; a frame change soon after it scrubs or plays, and its keys wait until the frame stays.
        self.frame_changed = -math.inf

    def update_render_passes(self, scene, render_layer):
        self.register_pass(scene, render_layer, "Combined", 4, "RGBA", "COLOR")
        if render_layer.use_pass_z:
            self.register_pass(scene, render_layer, "Depth", 1, "Z", "VALUE")
        if render_layer.use_pass_mist:
            self.register_pass(scene, render_layer, "Mist", 1, "Z", "VALUE")
        if render_layer.use_pass_normal:
            self.register_pass(scene, render_layer, "Normal", 3, "XYZ", "VECTOR")
        if render_layer.use_pass_diffuse_color:
            self.register_pass(scene, render_layer, "Diffuse Color", 3, "RGB", "COLOR")
        #! As in Cycles, a denoised render also has its noisy image, which the compositor can mix back.
        if scene.noorray.denoiser != "OFF":
            self.register_pass(scene, render_layer, "Noisy Image", 4, "RGBA", "COLOR")

    def render(self, depsgraph):
        scene = depsgraph.scene
        if scene.camera is None:
            self.report({"ERROR"}, "NoorRay: the scene has no active camera")
            return
        width, height = scene_size(scene)
        if self.is_preview:
            try:
                self.render_preview(depsgraph, width, height)
            except RuntimeError as error:
                print(f"NoorRay: the preview failed: {error}")
            return
        border = None
        if scene.render.use_border:
            border = border_pixels((scene.render.border_min_x, scene.render.border_max_x, scene.render.border_min_y, scene.render.border_max_y), width, height)
        try:
            self.render_film(depsgraph, width, height, border)
        except RuntimeError as error:
            self.report({"ERROR"}, f"NoorRay: {error}")

    def render_film(self, depsgraph, width, height, border):
        scene = depsgraph.scene
        settings = scene.noorray.engine_settings(final=True)
        left, bottom, right, top = border or (0, 0, width, height)
        #! With Persistent Data Blender keeps this engine for the next frame, whose sync reads only what changed.
        session = self.session
        if session is None:
            Previews.release()
            session = noorray.Engine(right - left, top - bottom)
        elif border is None:
            border = (0, 0, width, height)
        session.resize(right - left, top - bottom)
        self.session = session if scene.render.use_persistent_data else None
        session.configure(**settings)
        times = shutter(scene)
        frame = scene.frame_current_final
        pixels = np.empty((top - bottom, right - left, 4), np.float32)
        result = self.begin_result(0, 0, right - left, top - bottom, layer=depsgraph.view_layer.name)
        finished = False
        #! Blender crashes on a result left open.
        try:
            passes = result.layers[0].passes
            #! A stereo render renders each view with the camera of its eye; the others have one view, whose passes have no view name.
            views = [view.name for view in result.views] if scene.render.use_multiview else [""]
            for view in views:
                if self.test_break():
                    break
                self.render_view(depsgraph, session, settings, times, frame, border, view, result, pixels)
                write_passes(scene, session, passes, view)
            finished = not self.test_break() or len(views) == 1
        finally:
            self.end_result(result, cancel=not finished)

    def render_view(self, depsgraph, session, settings, times, frame, border, view, result, pixels):
        scene = depsgraph.scene
        if view:
            self.active_view_set(view)
        #! Animation films keep the denoiser history of the frame before; stereo eyes and sessions Blender does not keep denoise alone.
        history = self.is_animation and not view and scene.render.use_persistent_data and scene.noorray.animation_history
        animation = (RENDER_JOBS[0], scene.frame_current // max(scene.frame_step, 1)) if history else None
        if animation and not session.continues_animation(animation):
            self.preroll(depsgraph, session, settings, times, frame, border, animation)
        self.sync_frame(depsgraph, session, times, frame, border, view)
        session.set_animation_frame(animation)
        limit = cycles_settings(scene).time_limit
        started = time.monotonic()
        deadline = started + limit if limit > 0.0 else math.inf
        self.accumulate(session, settings["samples"], settings["samples"], deadline, result, pixels, view)
        #! Like Cycles, a final render denoises once at the end, also when the time limit stopped it.
        if not self.test_break():
            session.denoise()
        session.read(pixels)
        show(result.layers[0].passes.find_by_name("Combined", view), pixels)

    #! The first film of an animation warms the denoiser history by rendering the frames before it unseen, unless it continues the last frame.
    def preroll(self, depsgraph, session, settings, times, frame, border, animation):
        job, sequence = animation
        count = depsgraph.scene.noorray.animation_preroll
        step = max(depsgraph.scene.frame_step, 1)
        for index in range(count, 0, -1):
            if self.test_break():
                break
            moment = frame - index * step
            self.set_time(moment)
            self.sync_frame(depsgraph, session, times, moment, border, "")
            session.set_animation_frame((job, sequence - index))
            label = f"Pre-roll {count - index + 1}/{count}"

            def poll():
                self.update_stats("", f"{label}, sample {session.samples}/{settings['samples']}")
                return not self.test_break()

            if self.test_break() or not session.render_film(poll):
                break
            session.denoise()
        self.set_time(frame)

    def sync_frame(self, depsgraph, session, times, frame, border, view):
        scene = depsgraph.scene
        width, height = scene_size(scene)
        session.sync(depsgraph, approximate=True)
        #! Motion blur reads the transforms at each key once; each ray then sees the objects at the time of its sample in the shutter.
        keys, quantiles = times
        if keys:
            for key, offset in enumerate(keys):
                self.set_time(frame + offset)
                session.sync_motion(depsgraph, key, len(keys))
            self.set_time(frame)
        session.set_shutter(quantiles)
        self.set_eye(session, scene, view)
        if border is not None:
            left, bottom, right, top = border
            session.crop(left / width, 1.0 - top / height, right / width, 1.0 - bottom / height)
        report_warnings(self, session)

    #! Blender gives the camera of each eye of a stereo view, with the shift that converges it.
    def set_eye(self, session, scene, view):
        if not view or scene.camera is None:
            return
        camera = scene.camera
        spherical = self.use_spherical_stereo(camera)
        matrix = np.array(self.camera_model_matrix(camera, use_spherical_stereo=spherical), dtype=np.float64)
        session.set_eye(rows(Y_UP @ matrix), self.camera_shift_x(camera, use_spherical_stereo=spherical) * fitted_sensor(camera.data) / 1000.0)

    def render_preview(self, depsgraph, width, height):
        settings = dict(depsgraph.scene.noorray.engine_settings(final=True), samples=PREVIEW_SAMPLES)
        with Previews.lock:
            if Previews.session is None:
                Previews.session = noorray.Engine(width, height)
            session = Previews.session
            session.resize(width, height)
            session.configure(**settings)
            session.sync(depsgraph, approximate=True)
            pixels = np.empty((height, width, 4), np.float32)
            result = self.begin_result(0, 0, width, height)
            finished = False
            try:
                self.accumulate(session, PREVIEW_SAMPLES, PREVIEW_SAMPLES, math.inf, result, pixels)
                if self.test_break():
                    return
                session.denoise()
                session.read(pixels)
                show(result.layers[0].passes["Combined"], pixels)
                finished = True
            finally:
                self.end_result(result, cancel=not finished)

    def set_time(self, moment):
        frame = math.floor(moment)
        self.frame_set(frame, moment - frame)

    #! Cycles' Time Limit is in seconds, and 0 has none.
    def accumulate(self, session, samples, target, deadline, result, pixels, view=""):
        combined = result.layers[0].passes.find_by_name("Combined", view)
        shown = [time.monotonic()]

        #! The frames render in NoorRay without the GIL; between them it asks here, a few times a second, for the progress and the stop.
        def poll():
            self.update_stats("", f"Sample {session.samples}/{samples}")
            self.update_progress(session.samples / samples)
            if time.monotonic() - shown[0] >= FINAL_UPDATE_INTERVAL:
                session.read(pixels)
                show(combined, pixels)
                self.update_result(result)
                shown[0] = time.monotonic()
            return not self.test_break() and session.samples < target and time.monotonic() < deadline

        if not self.test_break():
            session.render_film(poll)
            self.update_stats("", f"Sample {session.samples}/{samples}")
            self.update_progress(session.samples / samples)

    def view_update(self, context, depsgraph):
        if NoorRayRenderEngine.sampling_motion and not self.motion_restoring:
            return
        try:
            paused = depsgraph.scene.noorray.preview_pause
            #! The pause button tags the scene, which must not restart the film; a paused viewport keeps its changes for later.
            toggled, self.paused = paused != self.paused, paused
            changed = any(changes_scene(update) for update in depsgraph.updates if not (toggled and isinstance(update.id, bpy.types.Scene)))
            if self.session is None:
                Previews.release()
                self.session = noorray.Engine(context.region.width, context.region.height)
            if paused:
                self.synced = self.synced and not changed
                return
            #! The settings are properties of the scene and the animated seed follows the frame; a frame change does not list the scene as updated.
            frame = depsgraph.scene.frame_current
            if self.settings is None or frame != self.settings_frame or any(isinstance(update.id, bpy.types.Scene) for update in depsgraph.updates):
                self.settings_frame = frame
                settings = depsgraph.scene.noorray.engine_settings(final=False)
                if settings != self.settings:
                    self.session.configure(**settings)
                    self.settings = settings
            relit = False
            if self.lighting_changes != LIGHTING_CHANGES[0]:
                self.lighting_changes = LIGHTING_CHANGES[0]
                lighting = viewport_lighting(context.space_data)
                relit = lighting != self.lighting
                if relit:
                    self.session.set_lighting(**lighting)
                    self.lighting = lighting
            if self.synced and not changed and not relit:
                return
            self.placement_key = None
            moved = not self.synced or any(changes_motion(update) for update in depsgraph.updates)
            self.synced = False
            self.session.sync(depsgraph, approximate=True)
            self.synced = True
            self.error = None
            report_warnings(self, self.session)
            if not self.motion_restoring:
                self.update_motion(depsgraph, moved)
        except RuntimeError as error:
            self.error = f"NoorRay: {error}"

    #! Like a final render, the viewport reads motion keys over the shutter; stale keys go at once, and new keys come once the changes settle.
    def update_motion(self, depsgraph, moved):
        scene = depsgraph.scene
        keys, quantiles = shutter(scene)
        signature = (scene.frame_current_final, tuple(keys), tuple(quantiles)) if keys else None
        fresh, self.motion_fresh = self.motion_fresh, False
        if signature == self.motion and (fresh or not moved):
            return
        if self.motion is not None:
            self.session.set_shutter([])
            self.motion = None
        if signature is None:
            self.motion_due = None
            if self in MOTION_VIEWPORTS:
                MOTION_VIEWPORTS.remove(self)
            return
        self.motion_due = time.monotonic() + MOTION_SETTLE
        self.motion_source = (scene.name, depsgraph.view_layer.name)
        if self not in MOTION_VIEWPORTS:
            MOTION_VIEWPORTS.append(self)
        if not self.motion_waiting:
            self.motion_waiting = True
            bpy.app.timers.register(self.wait_for_motion, first_interval=MOTION_SETTLE)

    #! The frame changes in a timer, outside the depsgraph evaluation that calls view_update.
    def wait_for_motion(self):
        try:
            if self.session is None or self.motion_due is None:
                self.motion_waiting = False
                return None
            wait = self.motion_due - time.monotonic()
            if wait > 0.0:
                return wait
            scene = bpy.data.scenes.get(self.motion_source[0])
            view_layer = scene.view_layers.get(self.motion_source[1]) if scene is not None else None
            depsgraph = view_layer.depsgraph if view_layer is not None else None
            self.motion_waiting = False
            if depsgraph is None:
                return None
            if scene.noorray.preview_pause:
                self.motion_waiting = True
                return MOTION_SETTLE
            self.read_stale_motion(scene, depsgraph)
        except ReferenceError:
            if self in MOTION_VIEWPORTS:
                MOTION_VIEWPORTS.remove(self)
        return None

    def read_stale_motion(self, scene, depsgraph):
        if self.session is None or self.motion_due is None or scene.noorray.preview_pause:
            return
        self.motion_due = None
        self.read_motion(scene, depsgraph)
        self.tag_redraw()

    #! A frame change reads the keys of the new frame before the view update and the draws of that frame, so that no draw is without keys.
    def read_frame_motion(self, scene, depsgraph):
        changed, self.frame_changed = self.frame_changed, time.monotonic()
        if self.session is None or scene.noorray.preview_pause or self.frame_changed - changed < MOTION_SETTLE:
            return
        keys, quantiles = shutter(scene)
        if not keys or (self.motion_due is None and self.motion == (scene.frame_current_final, tuple(keys), tuple(quantiles))):
            return
        self.motion_due = None
        self.read_motion(scene, depsgraph)
        self.motion_fresh = self.motion is not None
        self.tag_redraw()

    def read_motion(self, scene, depsgraph):
        keys, quantiles = shutter(scene)
        if not keys:
            return
        frame, subframe = scene.frame_current, scene.frame_subframe
        NoorRayRenderEngine.sampling_motion = True
        try:
            for key, offset in enumerate(keys):
                self.set_scene_time(scene, frame + subframe + offset)
                self.session.sync_motion(depsgraph, key, len(keys))
            failed = None
        except RuntimeError as error:
            failed = error
        finally:
            self.motion_restoring = True
            scene.frame_set(frame, subframe=subframe)
            self.motion_restoring = False
            NoorRayRenderEngine.sampling_motion = False
        if failed is not None:
            self.session.set_shutter([])
            self.report({"WARNING"}, f"NoorRay: the viewport has no motion blur: {failed}")
            return
        self.session.set_shutter(quantiles)
        self.motion = (scene.frame_current_final, tuple(keys), tuple(quantiles))
        report_warnings(self, self.session)

    @staticmethod
    def set_scene_time(scene, moment):
        frame = math.floor(moment)
        scene.frame_set(frame, subframe=moment - frame)

    def view_draw(self, context, depsgraph):
        self.motion_fresh = False
        if self.lighting_changes != LIGHTING_CHANGES[0]:
            self.tag_update()
        if self.error is not None or self.session is None:
            self.update_stats("", self.error or "")
            return
        if depsgraph.scene.noorray.preview_pause:
            if self.drawn is not None:
                self.draw_film(depsgraph.scene, *self.drawn)
            self.update_stats("", f"Sample {self.session.samples}\nPaused")
            return
        key = placement_key(context)
        if key != self.placement_key:
            self.placement_key = key
            self.placement = self.place_film(context, depsgraph.scene)
        left, top, width, height, camera = self.placement
        film_width, film_height = self.film_size((width, height))
        try:
            self.session.resize(film_width, film_height)
            if (camera, film_width, film_height) != self.view:
                self.session.set_camera(**camera)
                self.view = (camera, film_width, film_height)
            texture = self.share(film_width, film_height) if self.shares else None
            copies = texture is None and self.open_film_copy(film_width, film_height)
            #! Past the time limit render skips instead of holding Blender's interface; the viewport redraws once the GPU is done.
            rendered = False
            if not self.session.complete:
                rendered = self.session.render()
                if rendered:
                    self.count_frame()
            else:
                self.frame_times.clear()
            if texture is not None:
                texture = self.present(texture)
            elif copies:
                self.film_copy.update(self.session)
                texture = self.film_copy.texture
            else:
                texture = self.copy(film_width, film_height)
            if rendered and not copies:
                self.tag_redraw()
            elif not self.session.complete or self.session.copy_pending:
                self.redraw_when_ready()
        except RuntimeError as error:
            self.error = f"NoorRay: {error}"
            self.update_stats("", self.error)
            return
        if texture is not None:
            self.drawn = (texture, left, top, width, height)
            self.draw_film(depsgraph.scene, *self.drawn)
        #! The viewport draws each line of the stats text under the last.
        stats = f"Sample {self.session.samples}"
        if (frame_rate := self.frame_rate()) is not None:
            stats += f"\n{frame_rate:.0f} fps"
        if self.backend_warning is not None:
            stats += f"\n{self.backend_warning}"
        if self.session.compiling:
            stats += f"\n{self.session.compiling}"
        self.update_stats("", stats)

    #! The part of the view that the film covers and the camera of that part.
    def place_film(self, context, scene):
        region = context.region
        projection = np.array(context.region_data.window_matrix, dtype=np.float64)
        left, bottom, right, top = self.view_border(context, scene, projection)
        width, height = right - left, top - bottom
        #! A film of a part of the view has the part of the projection.
        scale = np.array((region.width / width, region.height / height))
        centre = np.array(((left + right) / region.width - 1.0, (bottom + top) / region.height - 1.0))
        crop = np.diag((scale[0], scale[1], 1.0, 1.0))
        crop[:2, 3] = -centre * scale
        return left, top, width, height, view_camera(context.region_data, scene, crop @ projection)

    def draw_film(self, scene, texture, left, top, width, height):
        gpu.state.blend_set("ALPHA_PREMULT")
        self.bind_display_space_shader(scene)
        draw_texture_2d(texture, (left, top), width, -height)
        self.unbind_display_space_shader()
        gpu.state.blend_set("NONE")

    #! The pixels of the region that the film covers: a render border in a camera view or a render region in the others.
    def view_border(self, context, scene, projection):
        region = context.region
        size = region.width, region.height
        if context.region_data.view_perspective != "CAMERA":
            space = context.space_data
            if not space.use_render_border:
                return 0, 0, *size
            border = space.render_border_min_x, space.render_border_max_x, space.render_border_min_y, space.render_border_max_y
            return border_pixels(border, *size)
        if not scene.render.use_border or scene.camera is None or scene.camera.type != "CAMERA":
            return 0, 0, *size
        left, top, right, bottom = camera_window(projection, scene)
        return border_pixels(((scene.render.border_min_x - left) / (right - left), (scene.render.border_max_x - left) / (right - left),
                              (scene.render.border_min_y - 1.0 + bottom) / (bottom - top), (scene.render.border_max_y - 1.0 + bottom) / (bottom - top)), *size)

    #! While the view keeps changing size, the film keeps its size, so a drag does not close and open the film at each step.
    def film_size(self, size):
        if self.film is None or size == self.film:
            self.film, self.resizing = size, None
            return size
        now = time.monotonic()
        if self.resizing is None or self.resizing[0] != size:
            self.resizing = (size, now)
        if now - self.resizing[1] < RESIZE_SETTLE:
            self.tag_redraw()
            return self.film
        self.film, self.resizing = size, None
        return size

    #! Polls the session on a timer, which needs no OpenGL context, and redraws once it has a frame to show or room for the next.
    def redraw_when_ready(self):
        if self.polling:
            return
        self.polling = True

        def poll():
            try:
                session = self.session
                if session is None or self.error is not None or (session.complete and not session.copy_pending):
                    self.polling = False
                    return None
                if not session.ready:
                    return READY_POLL_INTERVAL
                self.polling = False
                self.tag_redraw()
            except ReferenceError:
                pass
            return None

        bpy.app.timers.register(poll, first_interval=READY_POLL_INTERVAL)

    def count_frame(self):
        self.frame_times.append(time.monotonic())

    #! The frames shown per second over the last window: the intervals between its frames over their span; None without two frames in it.
    def frame_rate(self):
        times = self.frame_times
        while times and times[0] < time.monotonic() - FRAME_RATE_WINDOW:
            times.popleft()
        if len(times) < 2 or times[-1] <= times[0]:
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def share(self, width, height):
        if self.texture is not None and (self.texture.width, self.texture.height) == (width, height):
            return self.texture
        if self.unshared == (width, height):
            return None
        try:
            self.texture = gpu.types.GPUTexture((width, height), format="RGBA16F")
            bind_texture(self.texture)
            self.session.open_gl()
            return self.texture
        except RuntimeError as error:
            self.stop_sharing(error, width, height)
            return None

    #! A new texture holds no frame until the first copy, so the view draws the last texture that holds one, or nothing.
    def present(self, texture):
        try:
            if self.session.present_gl():
                self.shown = texture
            return self.shown
        except RuntimeError as error:
            self.stop_sharing(error, texture.width, texture.height)
            return None

    def stop_sharing(self, error, width, height):
        self.unshared = (width, height)
        self.texture = None
        message = f"NoorRay: the viewport copies the film through the CPU at {width}x{height}: {error}"
        if message in self.reported:
            return
        self.reported.add(message)
        print(message)
        self.report({"WARNING"}, message)

    #! A new size opens new images; a failure of the half-float copy leaves the float copy of read.
    def open_film_copy(self, width, height):
        if not self.fast_copy:
            return False
        if self.film_copy is not None and self.film_copy.size == (width, height):
            return True
        self.film_copy = None
        try:
            self.film_copy = FilmCopy(self.session, width, height)
            return True
        except (RuntimeError, ValueError, TypeError) as error:
            self.fast_copy = False
            message = f"NoorRay: the viewport copies the film as floats: {error}"
            print(message)
            self.report({"WARNING"}, message)
            return False

    def copy(self, width, height):
        if self.pixels is None or len(self.pixels) != width * height * 4:
            self.pixels = gpu.types.Buffer("FLOAT", width * height * 4)
        self.session.read(self.pixels)
        return gpu.types.GPUTexture((width, height), format="RGBA32F", data=self.pixels)
