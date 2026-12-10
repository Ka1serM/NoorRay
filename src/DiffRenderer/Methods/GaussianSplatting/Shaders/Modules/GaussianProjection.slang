static const uint shCount = 16;
static const float dilation = 0.3;
static const float antialiasedDilation = 0.1;
static const float shC0 = 0.28209479177387814;
static const float shC1 = 0.4886025119029199;
static const float shC2[5] = { 1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396 };
static const float shC3[7] = { -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
                               -0.4570457994644658, 1.445305721320277, -0.5900435899266435 };

//! The variant that refines the camera poses, renders normals and filters as Mip-Splatting does; the entry file sets it.
extern static const bool refined;
//! The variant of Faster-GS (Hahlbohm et al. 2026): the Mip-Splatting filter with a detached compensation, tight tile culling and no alpha clamp.
extern static const bool faster;

struct CameraPose : IDifferentiable {
    float3x3 rotation;
    float3 translation;
}

struct PoseDelta : IDifferentiable {
    float3 rotation;
    float3 translation;
}

struct ProjectionView {
    float4 intrinsics;
    //! The range of x/z and y/z that the Jacobian of the projection clamps to.
    float2 low;
    float2 high;
}

struct GaussianInput : IDifferentiable {
    float3 mean;
    float3 logScale;
    float4 rotation;
    float logitOpacity;
    float3 sh[shCount];
}

struct Splat : IDifferentiable {
    float2 mean;
    float3 conic;
    float opacity;
    float3 color;
    float3 normal;
}

[Differentiable]
float3x3 getRotationMatrix(float4 quaternion) {
    const float4 q = quaternion / length(quaternion);
    const float r = q.x;
    const float x = q.y;
    const float y = q.z;
    const float z = q.w;
    return float3x3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y),
                    2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x),
                    2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y));
}

[Differentiable]
float3x3 getSkew(float3 v) {
    return float3x3(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0);
}

//! The Rodrigues formula with its Taylor series near zero, where the derivative of the angle is undefined.
[Differentiable]
float3x3 getExponential(float3 rotation) {
    const float angleSquared = dot(rotation, rotation);
    float first = 1.0 - angleSquared / 6.0;
    float second = 0.5 - angleSquared / 24.0;
    if (angleSquared > 1e-8) {
        const float angle = sqrt(angleSquared);
        first = sin(angle) / angle;
        second = (1.0 - cos(angle)) / angleSquared;
    }
    const float3x3 skew = getSkew(rotation);
    return float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) + first * skew + second * mul(skew, skew);
}

[Differentiable]
CameraPose applyDelta(PoseDelta delta, no_diff CameraPose base) {
    const float3x3 change = getExponential(delta.rotation);
    CameraPose pose;
    pose.rotation = mul(change, base.rotation);
    pose.translation = mul(change, base.translation) + delta.translation;
    return pose;
}

[Differentiable]
float3 getCovariance2d(float3 mean, float3 logScale, float4 rotation, CameraPose pose, no_diff ProjectionView view) {
    const float3x3 r = getRotationMatrix(rotation);
    const float3 scale = exp(logScale);
    const float3x3 m = float3x3(r[0] * scale, r[1] * scale, r[2] * scale);
    const float3x3 covariance = mul(pose.rotation, mul(mul(m, transpose(m)), transpose(pose.rotation)));
    const float3 t = mul(pose.rotation, mean) + pose.translation;
    const float2 clamped = min(view.high, max(view.low, t.xy / t.z)) * t.z;
    const float4 k = view.intrinsics;
    const float3 jx = float3(k.x / t.z, 0.0, -k.x * clamped.x / (t.z * t.z));
    const float3 jy = float3(0.0, k.y / t.z, -k.y * clamped.y / (t.z * t.z));
    const float3 cx = mul(covariance, jx);
    const float3 cy = mul(covariance, jy);
    const float kernel = refined || faster ? antialiasedDilation : dilation;
    return float3(dot(jx, cx) + kernel, dot(jx, cy), dot(jy, cy) + kernel);
}

[Differentiable]
float getDeterminant(float3 covariance) {
    return covariance.x * covariance.z - covariance.y * covariance.y;
}

//! Mip-Splatting scales the opacity by the ratio of the areas without and with the dilation.
[Differentiable]
float getOpacityScale(float3 covariance) {
    if (!refined && !faster)
        return 1.0;
    const float kernel = antialiasedDilation;
    const float undilated = (covariance.x - kernel) * (covariance.z - kernel) - covariance.y * covariance.y;
    return sqrt(max(undilated, 0.0) / getDeterminant(covariance));
}

[Differentiable]
float2 getMean2d(float3 mean, CameraPose pose, no_diff ProjectionView view) {
    const float3 t = mul(pose.rotation, mean) + pose.translation;
    return view.intrinsics.xy * t.xy / t.z + view.intrinsics.zw - 0.5;
}

[Differentiable]
float3 getColor(float3 mean, float3 sh[shCount], float3 cameraPosition, no_diff uint degree) {
    const float3 direction = normalize(mean - cameraPosition);
    const float x = direction.x;
    const float y = direction.y;
    const float z = direction.z;
    float3 result = shC0 * sh[0];
    if (degree > 0)
        result = result - shC1 * y * sh[1] + shC1 * z * sh[2] - shC1 * x * sh[3];
    if (degree > 1) {
        const float xx = x * x;
        const float yy = y * y;
        const float zz = z * z;
        result = result + shC2[0] * x * y * sh[4] + shC2[1] * y * z * sh[5] + shC2[2] * (2.0 * zz - xx - yy) * sh[6] + shC2[3] * x * z * sh[7]
                 + shC2[4] * (xx - yy) * sh[8];
        if (degree > 2)
            result = result + shC3[0] * y * (3.0 * xx - yy) * sh[9] + shC3[1] * x * y * z * sh[10] + shC3[2] * y * (4.0 * zz - xx - yy) * sh[11]
                     + shC3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[12] + shC3[4] * x * (4.0 * zz - xx - yy) * sh[13]
                     + shC3[5] * z * (xx - yy) * sh[14] + shC3[6] * x * (xx - 3.0 * yy) * sh[15];
    }
    return max(result + 0.5, float3(0.0));
}

//! The axis of the smallest scale in camera space, turned to face the camera.
[Differentiable]
float3 getNormal(float3 mean, float3 logScale, float4 rotation, CameraPose pose) {
    const float3x3 r = getRotationMatrix(rotation);
    const uint axis = logScale.x <= logScale.y && logScale.x <= logScale.z ? 0 : (logScale.y <= logScale.z ? 1 : 2);
    const float3 normal = mul(pose.rotation, float3(r[0][axis], r[1][axis], r[2][axis]));
    const float3 t = mul(pose.rotation, mean) + pose.translation;
    return dot(normal, t) > 0.0 ? -normal : normal;
}

[Differentiable]
Splat getSplat(GaussianInput gaussian, CameraPose pose, no_diff ProjectionView view, no_diff uint degree) {
    const float3 covariance = getCovariance2d(gaussian.mean, gaussian.logScale, gaussian.rotation, pose, view);
    const float determinant = getDeterminant(covariance);
    Splat splat;
    splat.mean = getMean2d(gaussian.mean, pose, view);
    splat.conic = float3(covariance.z, -covariance.y, covariance.x) / determinant;
    const float compensation = getOpacityScale(covariance);
    splat.opacity = (faster ? detach(compensation) : compensation) / (1.0 + exp(-gaussian.logitOpacity));
    //! The camera position follows the pose, so the view direction of the SH passes its gradient to the pose.
    splat.color = getColor(gaussian.mean, gaussian.sh, -mul(transpose(pose.rotation), pose.translation), degree);
    splat.normal = refined ? getNormal(gaussian.mean, gaussian.logScale, gaussian.rotation, pose) : float3(0.0);
    return splat;
}
