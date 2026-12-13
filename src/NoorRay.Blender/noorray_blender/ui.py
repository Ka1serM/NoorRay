import bpy

from . import noorray
from .engine import NoorRayRenderEngine
from .properties import MIPMAP_NODES, uses_dlss_rr


class NoorRayPanel:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {NoorRayRenderEngine.bl_idname}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def split_layout(self):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        return layout


#! A panel of Cycles' settings tells why it is empty when the Cycles add-on is off.
class CyclesPanel(NoorRayPanel):
    def draw(self, context):
        layout = self.split_layout()
        cycles = getattr(context.scene, "cycles", None)
        if cycles is None:
            layout.label(text="Enable the Cycles add-on for these settings", icon="ERROR")
            return
        self.draw_cycles(context, layout, cycles)


class NOORRAY_RENDER_PT_sampling(NoorRayPanel, bpy.types.Panel):
    bl_label = "Sampling"

    def draw(self, context):
        settings = context.scene.noorray
        layout = self.split_layout()
        layout.prop(settings, "denoiser")
        if settings.denoiser.lower() not in noorray.denoisers():
            layout.label(text="This build of NoorRay has no such denoiser", icon="ERROR")
        if uses_dlss_rr(settings.denoiser):
            layout.prop(settings, "animation_history")
            row = layout.row()
            row.active = settings.animation_history
            row.prop(settings, "animation_preroll")


class NOORRAY_RENDER_PT_sampling_viewport(NoorRayPanel, bpy.types.Panel):
    bl_label = "Viewport"
    bl_parent_id = "NOORRAY_RENDER_PT_sampling"

    def draw(self, context):
        self.split_layout().prop(context.scene.noorray, "viewport_samples", text="Max Samples")


class NOORRAY_RENDER_PT_sampling_render(CyclesPanel, bpy.types.Panel):
    bl_label = "Render"
    bl_parent_id = "NOORRAY_RENDER_PT_sampling"

    def draw_cycles(self, context, layout, cycles):
        heading = layout.row(heading="Noise Threshold")
        heading.prop(cycles, "use_adaptive_sampling", text="")
        threshold = heading.row()
        threshold.active = cycles.use_adaptive_sampling
        threshold.prop(cycles, "adaptive_threshold", text="")
        layout.prop(context.scene.noorray, "samples", text="Max Samples" if cycles.use_adaptive_sampling else "Samples")
        minimum = layout.row()
        minimum.active = cycles.use_adaptive_sampling
        minimum.prop(cycles, "adaptive_min_samples", text="Min Samples")
        layout.prop(cycles, "time_limit")


class NOORRAY_RENDER_PT_sampling_advanced(CyclesPanel, bpy.types.Panel):
    bl_label = "Advanced"
    bl_parent_id = "NOORRAY_RENDER_PT_sampling"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_cycles(self, context, layout, cycles):
        row = layout.row(align=True)
        row.prop(cycles, "seed")
        row.prop(cycles, "use_animated_seed", text="", icon="TIME")


class NOORRAY_RENDER_PT_realtime(NoorRayPanel, bpy.types.Panel):
    bl_label = "Realtime"

    def draw(self, context):
        settings = context.scene.noorray
        layout = self.split_layout()
        layout.prop(settings, "temporal")
        layout.prop(settings, "restir")


class NOORRAY_RENDER_PT_realtime_upscaling(NoorRayPanel, bpy.types.Panel):
    bl_label = "Upscaling"
    bl_parent_id = "NOORRAY_RENDER_PT_realtime"

    def draw(self, context):
        settings = context.scene.noorray
        layout = self.split_layout()
        if not uses_dlss_rr(settings.denoiser):
            layout.label(text="Only OpenDLSS-RR upscales; without it the view renders at full size", icon="INFO")
        layout.active = settings.temporal and uses_dlss_rr(settings.denoiser)
        layout.prop(settings, "upscale_quality")


class NOORRAY_RENDER_PT_light_paths(NoorRayPanel, bpy.types.Panel):
    bl_label = "Light Paths"

    def draw(self, context):
        self.split_layout().prop(context.scene.noorray, "radiance_cache")


class NOORRAY_RENDER_PT_light_paths_max_bounces(CyclesPanel, bpy.types.Panel):
    bl_label = "Max Bounces"
    bl_parent_id = "NOORRAY_RENDER_PT_light_paths"

    def draw_cycles(self, context, layout, cycles):
        column = layout.column()
        column.prop(cycles, "max_bounces", text="Total")
        column = layout.column(align=True)
        column.prop(cycles, "diffuse_bounces", text="Diffuse")
        column.prop(cycles, "glossy_bounces", text="Glossy")
        column.prop(cycles, "transmission_bounces", text="Transmission")
        column.prop(cycles, "volume_bounces", text="Volume")
        layout.prop(cycles, "transparent_max_bounces", text="Transparent")


class NOORRAY_RENDER_PT_light_paths_clamping(CyclesPanel, bpy.types.Panel):
    bl_label = "Clamping"
    bl_parent_id = "NOORRAY_RENDER_PT_light_paths"

    def draw_cycles(self, context, layout, cycles):
        column = layout.column(align=True)
        column.prop(cycles, "sample_clamp_direct", text="Direct Light")
        column.prop(cycles, "sample_clamp_indirect", text="Indirect Light")


class NOORRAY_RENDER_PT_light_paths_caustics(CyclesPanel, bpy.types.Panel):
    bl_label = "Caustics"
    bl_parent_id = "NOORRAY_RENDER_PT_light_paths"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_cycles(self, context, layout, cycles):
        layout.prop(cycles, "blur_glossy")


class NOORRAY_RENDER_PT_motion_blur(NoorRayPanel, bpy.types.Panel):
    bl_label = "Motion Blur"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.prop(context.scene.render, "use_motion_blur", text="")

    def draw(self, context):
        render = context.scene.render
        layout = self.split_layout()
        layout.active = render.use_motion_blur
        layout.prop(render, "motion_blur_position", text="Position")
        layout.prop(render, "motion_blur_shutter")
        layout.prop(context.scene.noorray, "motion_steps")


class NOORRAY_RENDER_PT_motion_blur_curve(NoorRayPanel, bpy.types.Panel):
    bl_label = "Shutter Curve"
    bl_parent_id = "NOORRAY_RENDER_PT_motion_blur"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        render = context.scene.render
        self.layout.active = render.use_motion_blur
        self.layout.template_curve_mapping(render, "motion_blur_shutter_curve")


class NOORRAY_RENDER_PT_film(NoorRayPanel, bpy.types.Panel):
    bl_label = "Film"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.split_layout()
        cycles = getattr(context.scene, "cycles", None)
        if cycles is not None:
            layout.prop(cycles, "film_exposure")
        layout.prop(context.scene.render, "filter_size", text="Pixel Filter")
        layout.prop(context.scene.render, "film_transparent", text="Transparent")


class NOORRAY_VIEWLAYER_PT_passes(NoorRayPanel, bpy.types.Panel):
    bl_label = "Passes"
    bl_context = "view_layer"

    def draw(self, context):
        layout = self.split_layout()
        column = layout.column(heading="Data")
        column.prop(context.view_layer, "use_pass_combined")
        column.prop(context.view_layer, "use_pass_z")
        column.prop(context.view_layer, "use_pass_mist")
        column.prop(context.view_layer, "use_pass_normal")
        layout.column(heading="Light").prop(context.view_layer, "use_pass_diffuse_color")


#! Draws the nodes behind one input of the output node that NoorRay renders, which is the Cycles one.
def draw_node_view(layout, tree, name):
    if tree is None:
        layout.label(text="No node tree")
        return
    node = tree.get_output_node("CYCLES")
    if node is None:
        layout.label(text="No output node")
        return
    socket = node.inputs.get(name)
    if socket is None:
        layout.label(text="Incompatible output node")
        return
    layout.template_node_view(tree, node, socket)


class NoorRayLightPanel(NoorRayPanel):
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.light is not None and super().poll(context)


def is_portal(light):
    cycles = getattr(light, "cycles", None)
    return light.type == "AREA" and cycles is not None and cycles.is_portal


class NOORRAY_LIGHT_PT_light(NoorRayLightPanel, bpy.types.Panel):
    bl_label = "Light"

    def draw(self, context):
        light = context.light
        layout = self.layout
        layout.row().prop(light, "type", expand=True)
        layout.use_property_split = True
        column = layout.column()
        row = column.column(align=True, heading="Temperature").row(align=True)
        row.use_property_decorate = False
        row.prop(light, "use_temperature", text="")
        sub = row.row()
        sub.active = light.use_temperature
        sub.prop(light, "temperature", text="")
        row.prop_decorator(light, "temperature")
        column.prop(light, "color", text="Tint" if light.use_temperature else "Color")
        layout.separator()
        column = layout.column()
        column.prop(light, "energy")
        column.prop(light, "exposure")
        column.prop(light, "normalize")
        layout.separator()
        column = layout.column()
        if light.type in {"POINT", "SPOT"}:
            column.prop(light, "shadow_soft_size", text="Radius")
            column.prop(light, "use_soft_falloff")
        elif light.type == "SUN":
            column.prop(light, "angle")
        elif light.type == "AREA":
            column.prop(light, "shape", text="Shape")
            sub = column.column(align=True)
            if light.shape in {"SQUARE", "DISK"}:
                sub.prop(light, "size")
            else:
                sub.prop(light, "size", text="Size X")
                sub.prop(light, "size_y", text="Y")


class NOORRAY_LIGHT_PT_beam_shape(NoorRayLightPanel, bpy.types.Panel):
    bl_label = "Beam Shape"
    bl_parent_id = "NOORRAY_LIGHT_PT_light"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.light.type in {"SPOT", "AREA"}

    def draw(self, context):
        light = context.light
        layout = self.split_layout()
        if light.type == "SPOT":
            layout.prop(light, "spot_size", text="Angle")
            layout.prop(light, "spot_blend", text="Blend", slider=True)
            layout.prop(light, "show_cone")
        else:
            layout.prop(light, "spread", text="Spread")


class NOORRAY_LIGHT_PT_settings(NoorRayLightPanel, bpy.types.Panel):
    bl_label = "Settings"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        light = context.light
        layout = self.split_layout()
        cycles = getattr(light, "cycles", None)
        if cycles is None:
            layout.prop(light, "use_shadow", text="Cast Shadow")
            layout.label(text="Enable the Cycles add-on for the other settings", icon="ERROR")
            return
        portal = is_portal(light)
        column = layout.column()
        if not portal:
            column.prop(cycles, "max_bounces")
        sub = column.column(align=True)
        sub.active = not portal
        sub.prop(light, "use_shadow", text="Cast Shadow")
        sub.prop(cycles, "use_multiple_importance_sampling", text="Multiple Importance")
        row = sub.row()
        row.active = False
        row.prop(cycles, "is_caustics_light", text="Shadow Caustics")
        if light.type == "AREA":
            column.prop(cycles, "is_portal", text="Portal")
            if portal:
                column.label(text="NoorRay skips portals; the world is sampled without them", icon="INFO")


class NOORRAY_LIGHT_PT_nodes(NoorRayLightPanel, bpy.types.Panel):
    bl_label = "Nodes"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and not is_portal(context.light)

    def draw(self, context):
        draw_node_view(self.split_layout(), context.light.node_tree, "Surface")


class NoorRayWorldPanel(NoorRayPanel):
    bl_context = "world"

    @classmethod
    def poll(cls, context):
        return context.world is not None and super().poll(context)


class NOORRAY_WORLD_PT_preview(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Preview"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        self.layout.template_preview(context.world)


class NOORRAY_WORLD_PT_surface(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Surface"

    def draw(self, context):
        draw_node_view(self.split_layout(), context.world.node_tree, "Surface")


class NOORRAY_WORLD_PT_volume(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Volume"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        draw_node_view(self.split_layout(), context.world.node_tree, "Volume")


class NOORRAY_WORLD_PT_mist(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Mist Pass"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return super().poll(context) and any(view_layer.use_pass_mist for view_layer in context.scene.view_layers)

    def draw(self, context):
        layout = self.split_layout()
        mist = context.world.mist_settings
        column = layout.column(align=True)
        column.prop(mist, "start")
        column.prop(mist, "depth")
        layout.prop(mist, "falloff")


class NOORRAY_WORLD_PT_ray_visibility(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Ray Visibility"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        column = self.split_layout().column()
        visibility = context.world.cycles_visibility
        for ray in ("camera", "diffuse", "glossy", "transmission", "scatter"):
            column.prop(visibility, ray)


#! Of Cycles' world settings, NoorRay reads only how the world is sampled.
class NOORRAY_WORLD_PT_settings(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Settings"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        pass


class NOORRAY_WORLD_PT_settings_surface(NoorRayWorldPanel, bpy.types.Panel):
    bl_label = "Surface"
    bl_parent_id = "NOORRAY_WORLD_PT_settings"

    def draw(self, context):
        layout = self.split_layout()
        cycles = getattr(context.world, "cycles", None)
        if cycles is None:
            layout.label(text="Enable the Cycles add-on for these settings", icon="ERROR")
            return
        layout.prop(cycles, "sampling_method", text="Sampling")


class NoorRayMaterialPanel(NoorRayPanel):
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        material = context.material
        return material is not None and not material.grease_pencil and super().poll(context)


#! Of Cycles' material settings, NoorRay reads the pass index, the displacement method and the emission sampling.
class NOORRAY_MATERIAL_PT_settings(NoorRayMaterialPanel, bpy.types.Panel):
    bl_label = "Settings"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        self.split_layout().prop(context.material, "pass_index")


class NOORRAY_MATERIAL_PT_settings_surface(NoorRayMaterialPanel, bpy.types.Panel):
    bl_label = "Surface"
    bl_parent_id = "NOORRAY_MATERIAL_PT_settings"

    def draw(self, context):
        layout = self.split_layout()
        material = context.material
        layout.prop(material, "displacement_method", text="Displacement")
        cycles = getattr(material, "cycles", None)
        if cycles is not None:
            layout.prop(cycles, "emission_sampling")


#! The built-in Visibility panel shows ray visibility only for EEVEE, so NoorRay draws its own, as Cycles does.
class NOORRAY_OBJECT_PT_visibility(NoorRayPanel, bpy.types.Panel):
    bl_label = "Visibility"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and super().poll(context)

    def draw(self, context):
        layout = self.split_layout()
        obj = context.object
        layout.prop(obj, "hide_select", text="Selectable", invert_checkbox=True, toggle=False)
        layout.prop(obj, "hide_surface_pick", text="Surface Picking", invert_checkbox=True, toggle=False)
        column = layout.column(heading="Show In")
        column.prop(obj, "hide_viewport", text="Viewports", invert_checkbox=True, toggle=False)
        column.prop(obj, "hide_render", text="Renders", invert_checkbox=True, toggle=False)
        if has_ray_visibility(obj) and obj.type != "LIGHT":
            layout.column(heading="Mask").prop(obj, "is_holdout", toggle=False)


#! Cycles' Shadow Terminator panel without the Shading Offset, which NoorRay does not render.
class NOORRAY_OBJECT_PT_shadow_terminator(NoorRayPanel, bpy.types.Panel):
    bl_label = "Shadow Terminator"
    bl_context = "object"
    bl_parent_id = "OBJECT_PT_shading"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.object is not None and context.object.type != "LIGHT"

    def draw(self, context):
        self.split_layout().prop(context.object, "shadow_terminator_geometry_offset", text="Geometry Offset")


#! NoorRay reads the motion of each object over the shutter, so an object can turn its motion blur off; it has no own number of steps.
class NOORRAY_OBJECT_PT_motion_blur(NoorRayPanel, bpy.types.Panel):
    bl_label = "Motion Blur"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (super().poll(context) and obj is not None and getattr(obj, "cycles", None) is not None and
                (obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "CAMERA", "CURVES", "POINTCLOUD", "VOLUME"} or
                 obj.instance_type == "COLLECTION" and obj.instance_collection is not None))

    def draw_header(self, context):
        self.layout.active = context.scene.render.use_motion_blur
        self.layout.prop(context.object.cycles, "use_motion_blur", text="")

    def draw(self, context):
        layout = self.split_layout()
        cycles = context.object.cycles
        layout.active = context.scene.render.use_motion_blur and cycles.use_motion_blur
        if context.object.type != "CAMERA":
            layout.prop(cycles, "use_deform_motion", text="Deformation")


def has_ray_visibility(obj):
    return obj is not None and (obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "LIGHT", "VOLUME", "POINTCLOUD", "CURVES"} or
                                (obj.instance_type == "COLLECTION" and obj.instance_collection is not None))


class NOORRAY_OBJECT_PT_visibility_ray_visibility(NoorRayPanel, bpy.types.Panel):
    bl_label = "Ray Visibility"
    bl_context = "object"
    bl_parent_id = "NOORRAY_OBJECT_PT_visibility"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and has_ray_visibility(context.object)

    def draw(self, context):
        layout = self.split_layout()
        obj = context.object
        column = layout.column()
        column.prop(obj, "visible_camera", text="Camera", toggle=False)
        column.prop(obj, "visible_diffuse", text="Diffuse")
        column.prop(obj, "visible_glossy", text="Glossy")
        column.prop(obj, "visible_transmission", text="Transmission")
        column.prop(obj, "visible_volume_scatter", text="Volume Scatter")
        if obj.type != "LIGHT":
            column.prop(obj, "visible_shadow", text="Shadow")


#! The settings of each panorama type, as the Lens panel draws them for Cycles.
PANORAMA_SETTINGS = {"FISHEYE_EQUIDISTANT": (("fisheye_fov", None),),
                     "FISHEYE_EQUISOLID": (("fisheye_lens", "Lens"), ("fisheye_fov", None)),
                     "EQUIRECTANGULAR": (("latitude_min", "Latitude Min"), ("latitude_max", "Max"), ("longitude_min", "Longitude Min"),
                                         ("longitude_max", "Max")),
                     "FISHEYE_LENS_POLYNOMIAL": (("fisheye_fov", None), ("fisheye_polynomial_k0", "K0"), ("fisheye_polynomial_k1", "K1"),
                                                 ("fisheye_polynomial_k2", "K2"), ("fisheye_polynomial_k3", "K3"), ("fisheye_polynomial_k4", "K4")),
                     "CENTRAL_CYLINDRICAL": (("central_cylindrical_range_v_min", "Height Min"), ("central_cylindrical_range_v_max", "Max"),
                                             ("central_cylindrical_range_u_min", "Longitude Min"), ("central_cylindrical_range_u_max", "Max"),
                                             ("central_cylindrical_radius", "Cylinder Radius"))}


#! The Lens panel shows the panorama settings only for Cycles, so NoorRay adds them below it.
def draw_panorama(self, context):
    camera = context.camera
    if context.engine != NoorRayRenderEngine.bl_idname or camera is None or camera.type != "PANO":
        return
    layout = self.layout
    layout.use_property_split = True
    column = layout.column()
    column.separator()
    column.prop(camera, "panorama_type")
    for name, text in PANORAMA_SETTINGS.get(camera.panorama_type, ()):
        column.prop(camera, name, text=text)


#! The Simplify panels show Cycles' texture settings only for Cycles, so NoorRay adds them, which it reads as Cycles does.
def draw_simplify_textures(suffix):
    def draw(self, context):
        cycles = getattr(context.scene, "cycles", None)
        if context.engine != NoorRayRenderEngine.bl_idname or cycles is None:
            return
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        column = layout.column()
        column.active = context.scene.render.use_simplify
        column.separator()
        if hasattr(cycles, "texture_resolution" + suffix):
            column.prop(cycles, "texture_resolution" + suffix, text="Texture Resolution")
        column.prop(cycles, "texture_limit" + suffix, text="Texture Size Limit")
    return draw


draw_simplify_viewport = draw_simplify_textures("")
draw_simplify_render = draw_simplify_textures("_render")


#! Cycles' lighting of a rendered viewport: the scene world and lights, or a studio light in place of the world.
class NOORRAY_VIEW3D_PT_shading_lighting(NoorRayPanel, bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_label = "Lighting"
    bl_parent_id = "VIEW3D_PT_shading"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.space_data.shading.type == "RENDERED"

    def draw(self, context):
        layout = self.layout
        shading = context.space_data.shading
        column = layout.column()
        column.prop(shading, "use_scene_lights_render")
        column.prop(shading, "use_scene_world_render")
        if shading.use_scene_world_render:
            return
        split = layout.column().split(factor=0.9)
        row = split.column().row()
        row.scale_y = 0.6
        row.template_icon_view(shading, "studio_light", scale_popup=3)
        split.column().operator("screen.userpref_show", emboss=False, text="", icon="PREFERENCES").section = "LIGHTS"
        column = layout.split(factor=0.9).column()
        column.prop(shading, "studiolight_rotate_z", text="Rotation")
        column.prop(shading, "studiolight_intensity")
        column.prop(shading, "studiolight_background_alpha")

#! A copy of a properties panel in the Options tab of the node editor's sidebar, as Cycles makes them.
def node_panel(cls):
    copy = type("NODE_" + cls.__name__, cls.__bases__, dict(cls.__dict__))
    copy.bl_space_type = "NODE_EDITOR"
    copy.bl_region_type = "UI"
    copy.bl_category = "Options"
    if hasattr(copy, "bl_parent_id"):
        copy.bl_parent_id = "NODE_" + copy.bl_parent_id
    return copy


classes = (NOORRAY_RENDER_PT_sampling, NOORRAY_RENDER_PT_sampling_viewport, NOORRAY_RENDER_PT_sampling_render,
           NOORRAY_RENDER_PT_sampling_advanced, NOORRAY_RENDER_PT_realtime, NOORRAY_RENDER_PT_realtime_upscaling, NOORRAY_RENDER_PT_light_paths,
           NOORRAY_RENDER_PT_light_paths_max_bounces, NOORRAY_RENDER_PT_light_paths_clamping, NOORRAY_RENDER_PT_light_paths_caustics,
           NOORRAY_RENDER_PT_motion_blur, NOORRAY_RENDER_PT_motion_blur_curve, NOORRAY_RENDER_PT_film, NOORRAY_VIEWLAYER_PT_passes,
           NOORRAY_LIGHT_PT_light, NOORRAY_LIGHT_PT_beam_shape, NOORRAY_LIGHT_PT_settings, NOORRAY_LIGHT_PT_nodes, NOORRAY_WORLD_PT_preview,
           NOORRAY_WORLD_PT_surface, NOORRAY_WORLD_PT_volume, NOORRAY_WORLD_PT_mist, NOORRAY_WORLD_PT_ray_visibility, NOORRAY_WORLD_PT_settings,
           NOORRAY_WORLD_PT_settings_surface, NOORRAY_MATERIAL_PT_settings, NOORRAY_MATERIAL_PT_settings_surface, NOORRAY_OBJECT_PT_motion_blur,
           NOORRAY_OBJECT_PT_visibility, NOORRAY_OBJECT_PT_visibility_ray_visibility, NOORRAY_OBJECT_PT_shadow_terminator, NOORRAY_VIEW3D_PT_shading_lighting,
           *map(node_panel, (NOORRAY_MATERIAL_PT_settings, NOORRAY_MATERIAL_PT_settings_surface, NOORRAY_WORLD_PT_ray_visibility,
                             NOORRAY_WORLD_PT_settings, NOORRAY_WORLD_PT_settings_surface, NOORRAY_LIGHT_PT_light, NOORRAY_LIGHT_PT_settings,
                             NOORRAY_LIGHT_PT_beam_shape)))


#! NoorRay draws these as Cycles does: the built-in ones show only the light type and hide the ray visibility.
replaced_panels = {"DATA_PT_light", "DATA_PT_spot", "OBJECT_PT_visibility"}


#! Built-in panels that Blender shows only for EEVEE, but whose settings NoorRay renders.
added_panels = {"DATA_PT_camera_dof", "DATA_PT_camera_dof_aperture", "MATERIAL_PT_preview", "EEVEE_MATERIAL_PT_context_material", "EEVEE_MATERIAL_PT_surface",
                "EEVEE_MATERIAL_PT_volume", "EEVEE_MATERIAL_PT_displacement"}


#! The built-in panels that list BLENDER_RENDER work for every engine; NODE_DATA_PT_light shares the engine set of DATA_PT_light, so sets are compared.
def compatible_panels():
    panels = bpy.types.Panel.__subclasses__()
    replaced = [panel.COMPAT_ENGINES for panel in panels if panel.__name__ in replaced_panels]
    return [panel for panel in panels if panel.__name__ in added_panels or
            "BLENDER_RENDER" in getattr(panel, "COMPAT_ENGINES", ()) and not any(panel.COMPAT_ENGINES is engines for engines in replaced)]


#! NoorRay's Mipmaps setting of an image or environment texture, under the node's own settings in the sidebar.
def draw_node_mipmaps(self, context):
    node = context.active_node
    if context.engine != NoorRayRenderEngine.bl_idname or node is None or node.bl_idname not in MIPMAP_NODES:
        return
    layout = self.layout
    layout.use_property_split = True
    layout.use_property_decorate = False
    layout.prop(node, "noorray_mipmaps")


#! Cycles' pause button in the header of a rendered viewport.
def draw_pause(self, context):
    if context.engine != NoorRayRenderEngine.bl_idname or context.space_data.shading.type != "RENDERED":
        return
    settings = context.scene.noorray
    self.layout.prop(settings, "preview_pause", icon="PLAY" if settings.preview_pause else "PAUSE", text="")


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    for panel in compatible_panels():
        panel.COMPAT_ENGINES.add(NoorRayRenderEngine.bl_idname)
    bpy.types.DATA_PT_lens.append(draw_panorama)
    bpy.types.RENDER_PT_simplify_viewport.append(draw_simplify_viewport)
    bpy.types.RENDER_PT_simplify_render.append(draw_simplify_render)
    bpy.types.VIEW3D_HT_header.append(draw_pause)
    bpy.types.NODE_PT_active_node_properties.append(draw_node_mipmaps)


def unregister():
    bpy.types.NODE_PT_active_node_properties.remove(draw_node_mipmaps)
    bpy.types.VIEW3D_HT_header.remove(draw_pause)
    bpy.types.RENDER_PT_simplify_render.remove(draw_simplify_render)
    bpy.types.RENDER_PT_simplify_viewport.remove(draw_simplify_viewport)
    bpy.types.DATA_PT_lens.remove(draw_panorama)
    for panel in compatible_panels():
        panel.COMPAT_ENGINES.discard(NoorRayRenderEngine.bl_idname)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
