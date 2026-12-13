import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader

from .engine import NoorRayRenderEngine
from .properties import MIPMAP_NODES

#! Built-in nodes take no add-on buttons, so the Mipmaps checkbox is drawn over the empty half of the first output row; a click toggles it.

#! Node units before the interface scale: a 20 unit header, the first output row centred 34 units down, content 10 units in.
BADGE_WIDTH = 84.0
BADGE_HEIGHT = 18.0
FIRST_ROW = 34.0
INSET = 10.0
#! Below this height in pixels the checkbox would be unreadable, so a zoomed-out editor hides it.
MINIMUM_PIXELS = 7.0

draw_handle = None
keymaps = []


def shows_badges(context):
    space = context.space_data
    return (space is not None and space.type == "NODE_EDITOR" and space.tree_type == "ShaderNodeTree" and space.edit_tree is not None
            and space.overlay.show_overlays and context.engine == NoorRayRenderEngine.bl_idname)


#! The edited tree's checkboxes as (node, region rectangle); collapsed nodes and nodes without outputs get theirs on the header.
def badges(context):
    if not shows_badges(context):
        return []
    view = context.region.view2d
    scale = context.preferences.system.ui_scale
    result = []
    for node in context.space_data.edit_tree.nodes:
        if node.bl_idname not in MIPMAP_NODES:
            continue
        left, top = node.location_absolute
        inside = not node.hide and any(output.enabled and not output.hide for output in node.outputs)
        if inside:
            x, y = left + INSET, top - FIRST_ROW - BADGE_HEIGHT * 0.5
        else:
            x, y = left + node.width - BADGE_WIDTH, top
        x0, y0 = view.view_to_region(x * scale, y * scale, clip=False)
        x1, y1 = view.view_to_region((x + BADGE_WIDTH) * scale, (y + BADGE_HEIGHT) * scale, clip=False)
        if y1 - y0 >= MINIMUM_PIXELS:
            result.append((node, (x0, y0, x1, y1)))
    return result


def rectangle(shader, x0, y0, x1, y1, color):
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": ((x0, y0), (x1, y0), (x1, y1), (x0, y1))}, indices=((0, 1, 2), (0, 2, 3))).draw(shader)


def draw():
    context = bpy.context
    found = badges(context)
    if not found:
        return
    option = context.preferences.themes[0].user_interface.wcol_option
    accent = (*option.inner_sel[:3], 1.0)
    unchecked = (*option.inner[:3], 1.0)
    text = (*option.text[:3], 1.0)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    for node, (x0, y0, x1, y1) in found:
        height = y1 - y0
        pad = height * 0.2
        box = height - 2.0 * pad
        bx0, by0 = x0, y0 + pad
        rectangle(shader, bx0, by0, bx0 + box, by0 + box, accent if node.noorray_mipmaps else unchecked)
        if node.noorray_mipmaps:
            shader.uniform_float("color", (1.0, 1.0, 1.0, 1.0))
            gpu.state.line_width_set(max(1.0, box * 0.15))
            tick = ((bx0 + box * 0.2, by0 + box * 0.5), (bx0 + box * 0.42, by0 + box * 0.25), (bx0 + box * 0.42, by0 + box * 0.25),
                    (bx0 + box * 0.8, by0 + box * 0.78))
            batch_for_shader(shader, "LINES", {"pos": tick}).draw(shader)
            gpu.state.line_width_set(1.0)
        blf.size(0, height * 0.66)
        blf.color(0, *text)
        _, text_height = blf.dimensions(0, "Mipmaps")
        blf.position(0, bx0 + box + pad, y0 + (height - text_height) * 0.5, 0.0)
        blf.draw(0, "Mipmaps")
    gpu.state.blend_set("NONE")


class NOORRAY_OT_node_mipmaps(bpy.types.Operator):
    bl_idname = "noorray.node_mipmaps"
    bl_label = "Toggle Mipmaps"
    bl_description = "Toggle NoorRay's Mipmaps setting of the texture node under the cursor"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return shows_badges(context)

    #! A click away from every badge passes on to the node editor, so selecting and dragging nodes work as before.
    def invoke(self, context, event):
        x, y = event.mouse_region_x, event.mouse_region_y
        for node, (x0, y0, x1, y1) in reversed(badges(context)):
            if x0 <= x <= x1 and y0 <= y <= y1:
                node.noorray_mipmaps = not node.noorray_mipmaps
                context.area.tag_redraw()
                return {"FINISHED"}
        return {"PASS_THROUGH"}


def register():
    global draw_handle
    bpy.utils.register_class(NOORRAY_OT_node_mipmaps)
    draw_handle = bpy.types.SpaceNodeEditor.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        keymaps.append((keymap, keymap.keymap_items.new(NOORRAY_OT_node_mipmaps.bl_idname, "LEFTMOUSE", "PRESS")))


def unregister():
    global draw_handle
    for keymap, item in keymaps:
        keymap.keymap_items.remove(item)
    keymaps.clear()
    if draw_handle is not None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(draw_handle, "WINDOW")
        draw_handle = None
    bpy.utils.unregister_class(NOORRAY_OT_node_mipmaps)
