import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.PathState;
import Common.RayCone;
import Materials.Material;
import Scene.SceneSurface;

//! The material kernel of the materials without a graph, which never reaches the graph code.
[shader("compute")]
[numthreads(64, 1, 1)]
void evaluateFixedMaterials(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint bin = arguments.bin & ~materialSourceMask;
    if ((arguments.bin & materialSourceEmission) != 0 || id.x >= binnedCount(frame, bin))
        return;
    const uint slot = binnedSlot(frame, bin, id.x);
    const SceneRecord scene = SceneRecord(frame.scene);
    const PathHit hit = loadHit(frame.pool, slot);
    const RayCone cone = propagate(unpackRayCone(asuint(frame.pool.origin[slot].w)), hit.t);
    const Surface surface = loadSurface(scene, hit.instance, hit.primitive, hit.barycentrics, frame.pool.direction[slot].xyz, hit.t, cone, slotTime(frame, slot));
    frame.pool.closures[slot] = fixedClosure(scene, surface.context, surface.material);
}
