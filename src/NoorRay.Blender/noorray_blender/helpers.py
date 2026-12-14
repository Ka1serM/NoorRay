import math
import re
import os
from functools import lru_cache

import bpy
import imbuf
import mathutils
from bpy_extras import anim_utils
import numpy as np


@lru_cache(maxsize=None)
def color_processor(space):
    import PyOpenColorIO

    path = os.environ.get("OCIO") or os.path.join(bpy.utils.system_resource("DATAFILES"), "colormanagement", "config.ocio")
    return PyOpenColorIO.Config.CreateFromFile(path).getProcessor(space, "scene_linear").getDefaultCPUProcessor()


#! Converts RGBA float texels of a Blender colour space in place; as Cycles, it converts the colours without alpha and multiplies them by it again.
def to_scene_linear(space, texels):
    values = np.frombuffer(texels, np.float32).reshape(-1, 4)
    alpha = values[:, 3:]
    partial = (alpha > 0.0) & (alpha < 1.0)
    np.divide(values[:, :3], alpha, out=values[:, :3], where=partial)
    color_processor(space).applyRGBA(values.reshape(-1))
    np.multiply(values[:, :3], alpha, out=values[:, :3], where=partial)


#! The entries of each channel's curve in a conversion that the GPU makes; matches Scene::conversionCurveSize.
CURVE_SIZE = 255 * 16 + 1


#! Rows of the 3x4 matrix, then the red, green and blue curves over stored values 0 to 1; None when the conversion is not of that form.
@lru_cache(maxsize=None)
def gpu_conversion(space):
    try:
        processor = color_processor(space)
    except Exception:
        return None

    def apply(rgb):
        texels = np.ones((len(rgb), 4), np.float32)
        texels[:, :3] = rgb
        processor.applyRGBA(texels.reshape(-1))
        return texels[:, :3].astype(np.float64)

    ramp = np.linspace(0.0, 1.0, CURVE_SIZE)
    offset = apply(np.zeros((1, 3)))[0]
    matrix = np.zeros((3, 4))
    curves = np.zeros((3, CURVE_SIZE))
    for channel in range(3):
        rgb = np.zeros((CURVE_SIZE, 3))
        rgb[:, channel] = ramp
        values = apply(rgb) - offset
        column = values[-1]
        length = column @ column
        if not np.isfinite(length) or length < 1e-12:
            return None
        matrix[:, channel] = column
        curves[channel] = values @ column / length
    matrix[:, 3] = offset
    #! The form holds when it gives what OCIO gives for colours that mix the channels.
    rgb = np.concatenate([np.random.default_rng(0).random((4096, 3)), np.eye(3), np.full((1, 3), 0.5)])
    curved = np.stack([np.interp(rgb[:, channel], ramp, curves[channel]) for channel in range(3)], 1)
    expected = apply(rgb)
    if not np.all(np.abs(curved @ matrix[:, :3].T + offset - expected) <= 1e-4 * (1.0 + np.abs(expected))):
        return None
    return np.concatenate([matrix.reshape(-1), curves.reshape(-1)]).astype(np.float32)


#! Writes the GPU conversion of a colour space into floats, or NaN first when there is none.
def color_conversion(space, values):
    target = np.frombuffer(values, np.float32)
    conversion = gpu_conversion(space)
    if conversion is None or conversion.size != target.size:
        target[0] = np.nan
    else:
        target[:] = conversion


#! The studio lights are EXR files with DWAB compression, which only Blender's decoder reads here; ImBuf.with_buffer came in Blender 5.
def file_texels(path):
    image = imbuf.load(path)
    if not hasattr(image, "with_buffer"):
        return None
    image.convert_buffer_type("FLOAT")
    with image.with_buffer() as buffer:
        texels = np.array(buffer, np.float32)
    height, width, channels = texels.shape
    rgba = np.ones((height, width, 4), np.float32)
    rgba[..., :3] = texels[::-1, :, :3] if channels >= 3 else texels[::-1, :, :1]
    if channels == 4:
        rgba[..., 3] = texels[::-1, :, 3]
    return (width, height), rgba.tobytes()


#! The file of a sequence at the frame of an image user.
def frame_path(image, user):
    return image.filepath_from_user(image_user=user)


#! The OpenVDB file of a volume data-block at its frame, or "" when geometry nodes or modifiers make its grids, which volume_save then writes.
def volume_path(object, volume):
    if not volume.filepath or volume == volume.original or any(modifier.show_viewport or modifier.show_render for modifier in object.modifiers):
        return ""
    if not volume.grids.load():
        return ""
    return bpy.path.abspath(volume.grids.frame_filepath or volume.filepath, library=volume.library)


#! Writes the evaluated grids of a volume to a new OpenVDB file in the temporary directory, which the caller removes; "" when it has none.
def volume_save(volume):
    import tempfile

    volume.grids.load()
    if len(volume.grids) == 0:
        return ""
    handle, path = tempfile.mkstemp(".vdb", "noorray-", bpy.app.tempdir or None)
    os.close(handle)
    if not volume.grids.save(path):
        os.remove(path)
        return ""
    return path


def fluid_domain(object):
    for modifier in object.modifiers:
        if modifier.type == "FLUID" and modifier.fluid_type == "DOMAIN" and modifier.domain_settings.domain_type == "GAS":
            return modifier.domain_settings
    return None


#! Values x fastest from the corner of voxel 0, None without the grid; as in Cycles, the colour grid is the RGB of its RGBA.
def fluid_grid(object, name):
    domain = fluid_domain(object)
    stored = {"density": 1, "flame": 1, "heat": 1, "temperature": 1, "color": 4, "velocity": 3}.get(name)
    if stored is None:
        return None
    property = getattr(domain, f"{name}_grid")
    size = tuple(domain.domain_resolution)
    if len(property) == 0 or 0 in size:
        return None
    scale = round((len(property) / stored / math.prod(size)) ** (1.0 / 3.0))
    cells = [side * scale for side in size]
    values = np.empty(len(property), np.float32)
    property.foreach_get(values)
    channels = 1 if stored == 1 else 3
    if stored == 4:
        values = np.ascontiguousarray(values.reshape(-1, 4)[:, :3])
    low, high = object.bound_box[0], object.bound_box[6]
    matrix = mathutils.Matrix.Identity(4)
    for axis in range(3):
        matrix[axis][axis] = (high[axis] - low[axis]) / cells[axis]
        matrix[axis][3] = low[axis]
    return (*cells, channels), matrix, values.tobytes()


#! The hair strands of the particle systems of an object: for each system the material slot, points per strand, positions in the object, and radii along a strand.
def particle_hair(object, render):
    strands = []
    inverse = object.matrix_world.inverted()
    for modifier in object.modifiers:
        if modifier.type != "PARTICLE_SYSTEM" or not (modifier.show_render if render else modifier.show_viewport):
            continue
        system = modifier.particle_system
        settings = system.settings
        if settings.type != "HAIR" or settings.render_type != "PATH":
            continue
        steps = 2 ** (settings.render_step if render else settings.display_step) + 1
        parents, children = len(system.particles), len(system.child_particles)
        first = 0 if children == 0 or settings.use_parent_particles else parents
        positions = np.array([system.co_hair(object, particle_no=particle, step=step) for particle in range(first, parents + children)
                              for step in range(steps)], np.float32).reshape(-1, 3)
        if len(positions) == 0:
            continue
        positions = (positions @ np.array(inverse.to_3x3(), np.float32).T + np.array(inverse.translation, np.float32)).astype(np.float32)
        along = np.linspace(1.0, 0.0, steps)
        shape = settings.shape
        curve = along if shape == 0.0 else along ** (1.0 + shape if shape < 0.0 else 1.0 / max(1.0 - shape, 1e-3))
        #! The radii of the particle settings are diameters.
        radius = 0.5 * settings.radius_scale * (settings.tip_radius + (settings.root_radius - settings.tip_radius) * curve)
        if settings.use_close_tip:
            radius[-1] = 0.0
        strands.append((max(settings.material - 1, 0), steps, positions.tobytes(), radius.astype(np.float32).tobytes()))
    return strands


#! A value of an attribute as RGBA; a name in brackets is a custom property, and any other name is one or a property path.
def rgba(value):
    if isinstance(value, (bool, int, float)):
        return (float(value),) * 3 + (1.0,)
    try:
        parts = [float(part) for part in value]
    except (TypeError, ValueError):
        return None
    return tuple(parts[:4] + [0.0] * (3 - len(parts)) + [1.0] * (len(parts) < 4)) if 1 < len(parts) else None


def lookup(owner, name):
    if owner is None:
        return None
    if name in owner.keys():
        return rgba(owner[name])
    try:
        return rgba(owner.path_resolve(name))
    except ValueError:
        return None


#! The exact flag is true when all values are custom properties or missing, which change only with an update of the object or its data.
def object_attributes(object, names):
    values = np.zeros((len(names), 4), dtype=np.float32)
    exact = True
    owners = [(owner, owner.keys()) for owner in (object, object.data) if owner is not None]
    for index, name in enumerate(names):
        if name is None:
            continue
        for owner, keys in owners:
            if name in keys:
                value = rgba(owner[name])
            else:
                try:
                    value = rgba(owner.path_resolve(name))
                    exact = False
                except ValueError:
                    value = None
            if value is not None:
                values[index] = value
                break
    return values.tobytes(), exact


def view_layer_attribute(depsgraph, name):
    layer = depsgraph.view_layer_eval
    return lookup(layer, name) or lookup(depsgraph.scene_eval, name) or lookup(depsgraph.scene_eval.world, name) or (0.0,) * 4


#! The field and width of each attribute type an instance can carry.
INSTANCE_FIELDS = {"FLOAT": ("value", 1), "INT": ("value", 1), "INT8": ("value", 1), "BOOLEAN": ("value", 1),
                   "FLOAT2": ("vector", 2), "INT32_2D": ("value", 2), "FLOAT_VECTOR": ("vector", 3),
                   "FLOAT_COLOR": ("color", 4), "BYTE_COLOR": ("color", 4), "QUATERNION": ("value", 4)}
GEOMETRY_TYPES = {"MESH", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL", "CURVE", "SURFACE", "FONT"}


#! The float32 RGBA values of each named attribute of each instance that geometry nodes make, None for a name without one, or None.
def instance_attributes(parent, names):
    if parent.type not in GEOMETRY_TYPES or not hasattr(parent, "evaluated_geometry"):
        return None
    try:
        #! The geometry set owns the point cloud, so it must live until the values are read.
        geometry = parent.evaluated_geometry()
        points = geometry.instances_pointcloud() if geometry else None
        if not points:
            return None
        result = []
        for name in names:
            attribute = points.attributes.get(name) if name is not None else None
            field, width = INSTANCE_FIELDS.get(attribute.data_type, (None, 0)) if attribute else (None, 0)
            if not field:
                result.append(None)
                continue
            values = np.empty(len(attribute.data) * width, dtype=np.float32)
            attribute.data.foreach_get(field, values)
            values = values.reshape(-1, width)
            padded = np.ones((len(values), 4), dtype=np.float32)
            padded[:, :3] = 0.0
            padded[:, :width] = values
            if width == 1:
                padded[:, 1:3] = values
            result.append(padded.tobytes())
        return result
    except (TypeError, ReferenceError, RuntimeError):
        return None


DRIVEN_SOCKET = re.compile(r'nodes\["((?:[^"\\]|\\.)*)"\]\.(inputs|outputs)\[(\d+)\]\.default_value')
#! A simple expression runs without Python, so it reads only its variables and the frame.
FRAME = re.compile(r"\bframe\b")


#! The prefixes of an RNA path that end at a step: "a.b[0]" gives "a" and "a.b".
def path_steps(path):
    depth, quoted = 0, False
    for index, char in enumerate(path):
        if char == '"' and (index == 0 or path[index - 1] != "\\"):
            quoted = not quoted
        elif not quoted and char == "[":
            if depth == 0 and index > 0:
                yield path[:index]
            depth += 1
        elif not quoted and char == "]":
            depth -= 1
        elif not quoted and depth == 0 and char == ".":
            yield path[:index]


#! The node name, output flag and index of a socket from an RNA path of its value, None for another path.
def socket_path(path):
    match = DRIVEN_SOCKET.fullmatch(path)
    if match is None:
        return None
    return re.sub(r"\\(.)", r"\1", match.group(1)), match.group(2) == "outputs", int(match.group(3))


#! The sockets that the drivers and keyframes set, the originals that they read and whether they follow the frame; None if they can set or read anything else.
def tree_animation(tree):
    data = tree.animation_data
    sockets, sources, timed = {}, set(), False
    if len(data.nla_tracks) > 0:
        return None
    if data.action is not None:
        channels = anim_utils.action_get_channelbag_for_slot(data.action, data.action_slot)
        for curve in channels.fcurves if channels is not None else ():
            socket = socket_path(curve.data_path)
            if socket is None:
                return None
            sockets[socket] = None
        sources.add(data.action.original.as_pointer())
        timed = True
    for curve in data.drivers:
        socket = socket_path(curve.data_path)
        driver = curve.driver
        if socket is None or driver.use_self:
            return None
        if driver.type == "SCRIPTED" and not driver.is_simple_expression:
            return None
        timed = timed or (driver.type == "SCRIPTED" and FRAME.search(driver.expression) is not None)
        sockets[socket] = None
        for variable in driver.variables:
            if variable.type not in {"SINGLE_PROP", "TRANSFORMS", "ROTATION_DIFF", "LOC_DIFF"}:
                return None
            for target in variable.targets:
                owner = target.id
                if owner is None:
                    continue
                found = [owner]
                if variable.type == "SINGLE_PROP":
                    for step in path_steps(target.data_path):
                        try:
                            value = owner.path_resolve(step)
                        except ValueError:
                            break
                        if isinstance(value, bpy.types.ID):
                            found.append(value)
                for block in found:
                    if isinstance(block, (bpy.types.NodeTree, bpy.types.Material)):
                        return None
                    sources.add(block.original.as_pointer())
    return list(sockets), sorted(sources), timed
