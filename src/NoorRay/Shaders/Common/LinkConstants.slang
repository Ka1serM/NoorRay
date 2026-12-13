import NoorRHI;

//! Set by each generated entry file; dead branches and their registers disappear in each variant.
extern static const bool hasGaussians;
extern static const bool hasVolumes;
extern static const bool hasDispersion;
extern static const bool hasAlphaTest;
extern static const bool litGaussians;
extern static const bool hasSubsurface;
//! Whether the kernel streams the light of the paths into the ReSTIR PT reservoirs, set by the generated entry file from the kernel name.
static const uint restirNever = 0;
static const uint restirAlways = 1;
static const uint restirByFrame = 2;
extern static const uint restirMode;

//! No instance moves and no mesh deforms over the shutter; a kernel that does not take this variant traces the moving geometry.
extern static const bool staticGeometry;

//! The scene traversal of the meshes at a ray time: static geometry has no moving instance, so its traversal has no motion loop and one filter call.
bool traceGeometry<F : IHitFilter>(AccelerationStructureHandle scene, uint flags, uint mask, RayDesc ray, float time, inout F filter, out RayHit hit) {
    if (staticGeometry)
        return traceRayInline(scene, flags, mask, ray, filter, hit);
    return traceRayInline(scene, flags, mask, ray, time, filter, hit);
}
