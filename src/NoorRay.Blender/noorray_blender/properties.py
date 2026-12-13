import math

import bpy

#! The identifiers are the names of noorray.Engine.configure; the numbers stay fixed, so saved files keep their choice.
DENOISERS = (("OFF", "Off", "Show the film without a denoiser", 0),
             ("OPEN_DLSS_RR", "OpenDLSS-RR", "Denoise and upscale with OpenDLSS-RR, the Vulkan port of DLSS Ray Reconstruction", 3))
#! The DLSS modes whose scales OpenDLSS-RR checks against DLSS-RR, with render scales; fixed numbers keep the choice of saved files.
UPSCALE_QUALITIES = (("NATIVE", "Native AA", "Render at the display size; the upscaler only anti-aliases", 0, 1.0),
                     ("QUALITY", "Quality", "Render at 1/1.5 of the display size", 1, 1.0 / 1.5),
                     ("PERFORMANCE", "Performance", "Render at 1/2 of the display size", 3, 0.5),
                     ("ULTRA_PERFORMANCE", "Ultra Performance", "Render at 1/3 of the display size", 4, 1.0 / 3.0))
RENDER_SCALES = {key: scale for key, _, _, _, scale in UPSCALE_QUALITIES}


def uses_dlss_rr(denoiser):
    return denoiser == "OPEN_DLSS_RR"


#! The light paths, the light tree and the seed are Cycles' settings of the scene, so that a scene made for Cycles renders the same.
def cycles_settings(scene):
    cycles = getattr(scene, "cycles", None)
    if cycles is None:
        raise RuntimeError("NoorRay reads the light paths of Cycles: enable the Cycles add-on")
    return cycles


#! Cycles' Noise Threshold: 0 takes one over the samples, and Min Samples 0 takes Cycles' guess from the threshold.
def adaptive_settings(cycles, samples, final):
    if not final or not cycles.use_adaptive_sampling:
        return {"adaptive_threshold": 0.0, "adaptive_min_samples": 0}
    threshold = cycles.adaptive_threshold if cycles.adaptive_threshold > 0.0 else max(0.001, 1.0 / samples)
    minimum = cycles.adaptive_min_samples or max(4, math.ceil(16.0 / threshold ** 0.3))
    return {"adaptive_threshold": threshold, "adaptive_min_samples": minimum}


#! Blender redraws on its own only for a change in the UI, not for one from Python.
def redraw(self, context):
    self.id_data.update_tag()


#! The denoiser adds the Noisy Image pass, so the Render Layers nodes of the compositor update their sockets, as Cycles does.
def update_passes(self, context):
    redraw(self, context)
    for view_layer in self.id_data.view_layers:
        view_layer.update_render_passes()


class NoorRaySettings(bpy.types.PropertyGroup):
    #! Cycles' viewport pause: no update callback, as the button tags the scene itself, and the engine keeps its film.
    preview_pause: bpy.props.BoolProperty(name="Pause Preview", description="Pause all viewport preview renders", default=False)
    samples: bpy.props.IntProperty(name="Samples", description="The samples per pixel of a final render", default=1024, min=1, update=redraw)
    motion_steps: bpy.props.IntProperty(name="Steps", description="The transforms of each object and the vertices of each deforming mesh over the shutter "
                                        "interval that motion blur reads; each sample moves them to its own time", default=5, min=2, max=64, update=redraw)
    viewport_samples: bpy.props.IntProperty(name="Viewport Samples",
                                            description="The samples that the viewport accumulates once the view and the scene are still, before it stops; 0 renders without a limit", default=256, min=0, update=redraw)
    denoiser: bpy.props.EnumProperty(name="Denoiser", description="The denoiser of the film", items=DENOISERS, default="OPEN_DLSS_RR", update=update_passes)
    temporal: bpy.props.BoolProperty(name="Temporal Reuse", description="Reuse the denoiser history and the ReSTIR reservoirs of earlier frames",
                                     default=True, update=redraw)
    animation_history: bpy.props.BoolProperty(
        name="Temporal Animation",
        description="An animation render keeps the OpenDLSS-RR history from frame to frame, which stops the flicker of denoised noise",
        default=True)
    animation_preroll: bpy.props.IntProperty(
        name="Pre-roll Frames",
        description="The frames before the first frame of an animation render that render unseen, so that the first frame starts with a settled denoiser history",
        default=3, min=0, soft_max=8, max=32)
    restir: bpy.props.BoolProperty(name="ReSTIR PT",
                                   description="Resample whole paths of neighbouring pixels and earlier frames, the direct light included",
                                   default=False, update=redraw)
    radiance_cache: bpy.props.BoolProperty(name="Radiance Cache",
                                           description="End the paths after two bounces in the SHaRC radiance cache, in the viewport and in final renders; faster, but slightly biased",
                                           default=True, update=redraw)
    upscale_quality: bpy.props.EnumProperty(name="Quality", description="The render resolution of DLSS-RR as a share of the display size",
                                            items=[item[:4] for item in UPSCALE_QUALITIES], default="QUALITY", update=redraw)

    def engine_settings(self, final):
        scene = self.id_data
        cycles = cycles_settings(scene)
        seed = cycles.seed + (scene.frame_current if cycles.use_animated_seed else 0)
        #! A file saved with the removed NRD denoiser holds a value that is no longer an item, which Blender reads as an empty name.
        denoiser = self.denoiser.lower() or "off"
        return {"samples": self.samples if final else self.viewport_samples, "denoiser": denoiser, "temporal": self.temporal,
                "final": final, "max_bounces": cycles.max_bounces, "volume_bounces": cycles.volume_bounces,
                "transparent_bounces": cycles.transparent_max_bounces, "diffuse_bounces": cycles.diffuse_bounces,
                "glossy_bounces": cycles.glossy_bounces, "transmission_bounces": cycles.transmission_bounces, "filter_glossy": cycles.blur_glossy,
                "clamp_direct": cycles.sample_clamp_direct, "clamp_indirect": cycles.sample_clamp_indirect, "filter_width": scene.render.filter_size,
                "seed": seed % (1 << 32), "reuse": "pt" if self.restir else "off",
                "radiance_cache": self.radiance_cache, "render_scale": RENDER_SCALES.get(self.upscale_quality, RENDER_SCALES["QUALITY"]),
                "exposure": cycles.film_exposure, **adaptive_settings(cycles, self.samples, final)}


#! The node types whose lookups NoorRay can filter over mipmaps; Cycles has no such setting and always reads the full-resolution image.
MIPMAP_NODES = ("ShaderNodeTexImage", "ShaderNodeTexEnvironment")


#! Only undo steps mark the file modified, so once a change settles the timer pushes one if nothing has marked the file yet.
def mark_modified():
    if not bpy.data.is_dirty:
        try:
            bpy.ops.ed.undo_push(message="NoorRay Mipmaps")
        except RuntimeError:
            pass


#! A setting on a built-in node changes no socket, so the tree is tagged for the depsgraph to send the material again.
def update_node_tree(self, context):
    self.id_data.update_tag()
    if not bpy.app.background and not bpy.app.timers.is_registered(mark_modified):
        bpy.app.timers.register(mark_modified)


def register_node_settings():
    for name in MIPMAP_NODES:
        setattr(getattr(bpy.types, name), "noorray_mipmaps", bpy.props.BoolProperty(
            name="Mipmaps",
            description="Filter lookups over smaller copies of the image by their footprint, which removes the noise of distant detail. Off reads the "
                        "full-resolution image as Cycles does, so the texels of a neighbouring UV island never bleed in at a distance",
            default=True, update=update_node_tree))


def unregister_node_settings():
    for name in MIPMAP_NODES:
        delattr(getattr(bpy.types, name), "noorray_mipmaps")
