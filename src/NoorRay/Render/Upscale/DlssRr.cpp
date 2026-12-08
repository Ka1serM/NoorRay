#include "NoorRay/Render/Upscale/DlssRr.h"

#include <algorithm>
#include <cmath>

#include "NoorRay/Render/Denoise/DenoiserPlugin.h"

namespace NoorRay::Render {

namespace {

float halton(std::uint32_t index, const std::uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f / static_cast<float>(base);
    for (++index; index > 0; index /= base, fraction /= static_cast<float>(base))
        result += fraction * static_cast<float>(index % base);
    return result;
}

void storeColumnMajor(std::array<float, 16>& matrix, const std::array<std::array<float, 4>, 4>& rows) {
    for (std::size_t row = 0; row < 4; ++row)
        for (std::size_t column = 0; column < 4; ++column)
            matrix[column * 4 + row] = rows[row][column];
}

}

DlssRrView DlssRrView::fromCamera(const Shaders::CameraRecord& camera) {
    DlssRrView view;
    //! NoorRay cameras look along -z; the view space flips z so view depth is positive, and each row loses the camera scale, so it inverts as a rotation.
    std::array<std::array<float, 4>, 4> worldToView{};
    for (std::size_t row = 0; row < 3; ++row) {
        const NoorRHI::float4& source = camera.worldToCamera[row];
        const float sign = (row == 2 ? -1.0f : 1.0f) / std::max(std::sqrt(source.x * source.x + source.y * source.y + source.z * source.z), 1e-12f);
        worldToView[row] = {sign * source.x, sign * source.y, sign * source.z, sign * source.w};
    }
    worldToView[3] = {0.0f, 0.0f, 0.0f, 1.0f};
    storeColumnMajor(view.worldToView, worldToView);

    //! The projection of Camera.slang projectToClip without the jitter: clip y up, depth from 0 at near to 1 at far.
    const float sensorX = std::max(camera.sensor.x, 1e-9f);
    const float sensorY = std::max(camera.sensor.y, 1e-9f);
    const float near = std::max(camera.clip.x, 1e-4f);
    const float far = std::clamp(camera.clip.y, near * 2.0f, 1e7f);
    std::array<std::array<float, 4>, 4> viewToClip{};
    if (camera.meta.x == Shaders::cameraTypeOrthographic) {
        const float scale = sensorY / std::max(camera.projection.y, 1e-9f);
        viewToClip[0] = {2.0f * scale / sensorX, 0.0f, 0.0f, -2.0f * camera.sensor.z / sensorX};
        viewToClip[1] = {0.0f, 2.0f * scale / sensorY, 0.0f, -2.0f * camera.sensor.w / sensorY};
        viewToClip[2] = {0.0f, 0.0f, 1.0f / (far - near), -near / (far - near)};
        viewToClip[3] = {0.0f, 0.0f, 0.0f, 1.0f};
    } else if (camera.meta.x < Shaders::cameraTypeEquirectangular) {
        const float focal = std::max(camera.projection.x, 1e-6f);
        viewToClip[0] = {2.0f * focal / sensorX, 0.0f, -2.0f * camera.sensor.z / sensorX, 0.0f};
        viewToClip[1] = {0.0f, 2.0f * focal / sensorY, -2.0f * camera.sensor.w / sensorY, 0.0f};
        viewToClip[2] = {0.0f, 0.0f, far / (far - near), -far * near / (far - near)};
        viewToClip[3] = {0.0f, 0.0f, 1.0f, 0.0f};
    }
    //! A panorama keeps a zero projection, so DLSS-RR takes the motion of the surface for its reflections.
    storeColumnMajor(view.viewToClip, viewToClip);
    return view;
}

std::vector<std::string> DlssRrExtensions::getDeviceExtensions(const std::uintptr_t instance, const std::uintptr_t physicalDevice) const {
    std::vector<std::string> names;
    for (const DenoiserPlugin* plugin : getDenoiserPlugins())
        for (std::string& name : plugin->getDeviceExtensions(instance, physicalDevice))
            if (std::ranges::find(names, name) == names.end())
                names.push_back(std::move(name));
    return names;
}

DlssRr::DlssRr() = default;
DlssRr::~DlssRr() = default;
DlssRr::DlssRr(DlssRr&&) noexcept = default;
DlssRr& DlssRr::operator=(DlssRr&&) noexcept = default;

bool DlssRr::isBuilt() {
    return !getDenoiserPlugins().empty();
}

std::expected<void, Core::Error> DlssRr::resize(NoorRHI::Device& device, const std::uint32_t renderWidth, const std::uint32_t renderHeight,
                                                const std::uint32_t displayWidth, const std::uint32_t displayHeight) {
    if (!isBuilt())
        return Core::fail(Core::ErrorCode::Unsupported, "this build has no DLSS-RR denoiser plugin");
    if (output && creation.renderWidth == renderWidth && creation.renderHeight == renderHeight && creation.outputWidth == displayWidth
        && creation.outputHeight == displayHeight)
        return {};
    constexpr NoorRHI::ImageUsage usage = NoorRHI::ImageUsage::Storage | NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless;
    const auto open = [&](NoorRHI::Image& image, const std::uint32_t width, const std::uint32_t height, const NoorRHI::ImageFormat format,
                          const std::string_view name) {
        return Core::check(image.open(device, {.width = width, .height = height, .format = format, .usage = usage, .name = name}));
    };
    if (auto opened = open(color, renderWidth, renderHeight, NoorRHI::ImageFormat::Rgba16Float, "NoorRay DLSS-RR colour"); !opened)
        return opened;
    if (auto opened = open(diffuseAlbedo, renderWidth, renderHeight, NoorRHI::ImageFormat::Rgba16Float, "NoorRay DLSS-RR diffuse albedo"); !opened)
        return opened;
    if (auto opened = open(specularAlbedo, renderWidth, renderHeight, NoorRHI::ImageFormat::Rgba16Float, "NoorRay DLSS-RR specular albedo"); !opened)
        return opened;
    if (auto opened = open(normals, renderWidth, renderHeight, NoorRHI::ImageFormat::Rgba16Float, "NoorRay DLSS-RR normals"); !opened)
        return opened;
    if (auto opened = open(roughness, renderWidth, renderHeight, NoorRHI::ImageFormat::R16Float, "NoorRay DLSS-RR roughness"); !opened)
        return opened;
    if (auto opened = open(depth, renderWidth, renderHeight, NoorRHI::ImageFormat::R32Float, "NoorRay DLSS-RR depth"); !opened)
        return opened;
    if (auto opened = open(motion, renderWidth, renderHeight, NoorRHI::ImageFormat::Rg16Float, "NoorRay DLSS-RR motion"); !opened)
        return opened;
    if (auto opened = open(specularHitDistance, renderWidth, renderHeight, NoorRHI::ImageFormat::R16Float, "NoorRay DLSS-RR specular hit distance"); !opened)
        return opened;
    if (auto opened = open(output, displayWidth, displayHeight, NoorRHI::ImageFormat::Rgba16Float, "NoorRay DLSS-RR output"); !opened)
        return opened;
    creation.renderWidth = renderWidth;
    creation.renderHeight = renderHeight;
    creation.outputWidth = displayWidth;
    creation.outputHeight = displayHeight;
    return {};
}

std::expected<void, Core::Error> DlssRr::record(NoorRHI::Device& device, NoorRHI::CommandList& list, const DlssRrFrame& frame) {
    if (!output)
        return Core::fail(Core::ErrorCode::InvalidState, "DLSS-RR has no size");
    if (!backend) {
        library.clear();
        if (!isBuilt())
            return Core::fail(Core::ErrorCode::Unsupported, "this build has no DLSS-RR denoiser plugin");
        std::expected<std::unique_ptr<Backend>, Core::Error> opened = getDenoiserPlugins().front()->open(device);
        if (!opened)
            return std::unexpected(std::move(opened.error()));
        backend = std::move(*opened);
    }
    std::expected<bool, Core::Error> creates = backend->create(list, creation);
    if (!creates)
        return std::unexpected(std::move(creates.error()));
    if (*creates)
        library = backend->getLibrary();

    //! NGX takes the offset of the sample from the pixel centre with the opposite sign.
    evaluation.jitter = {0.5f - frame.jitter.x, 0.5f - frame.jitter.y};
    evaluation.renderSubrect = {creation.renderWidth, creation.renderHeight};
    evaluation.mvScale = {1.0f, 1.0f};
    evaluation.reset = frame.reset || *creates;
    evaluation.preExposure = 1.0f;
    evaluation.exposureScale = 1.0f;
    evaluation.frameTimeDeltaMs = frame.frameTime;
    evaluation.worldToView = frame.view.worldToView;
    evaluation.viewToClip = frame.view.viewToClip;
    return backend->evaluate(list, evaluation, *this);
}

NoorRHI::float2 DlssRr::getJitter(const std::uint32_t frameIndex) const {
    const float ratio = static_cast<float>(creation.outputWidth) / static_cast<float>(std::max(creation.renderWidth, 1u));
    const auto phases = std::max(static_cast<std::uint32_t>(std::ceil(8.0f * ratio * ratio)), 16u);
    const std::uint32_t phase = frameIndex % phases;
    return {halton(phase, 2), halton(phase, 3)};
}

std::array<DlssRrInput, 8> DlssRr::getInputs() const {
    return {{
        {"color", &color},
        {"diffuseAlbedo", &diffuseAlbedo},
        {"specularAlbedo", &specularAlbedo},
        {"normals", &normals},
        {"roughness", &roughness},
        {"depth", &depth},
        {"motionVectors", &motion},
        {"specularHitDistance", &specularHitDistance},
    }};
}

}
