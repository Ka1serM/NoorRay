#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include "Raytracing/RendererExtensions.h"
#include "Scene/Import/SceneImporter.h"
#include "Shared/Frame.h"
#include "Shared/Raytracing.h"
#include "gaussian/GaussianRenderables.h"

TEST_CASE("the Gaussian extensions are valid", "[extensions]")
{
    const RendererExtensions extensions = nr::gaussian::rendererExtensions();

    CHECK_NOTHROW(extensions.validate());
    for (const RenderableType* type : extensions.renderables) {
        CHECK_FALSE(type->closestHit.empty());
        CHECK_FALSE(type->anyHit.empty());
        for (const RenderSetting& setting : type->settings) {
            CHECK(setting.defaultValue >= setting.min);
            CHECK(setting.defaultValue <= setting.max);
        }
    }
}

TEST_CASE("extensions that claim the same slot or ray mask are rejected", "[extensions]")
{
    const AovType first{.name = "First", .slot = 1};
    const AovType second{.name = "Second", .slot = 1};
    CHECK_THROWS_AS((RendererExtensions{{}, {&first, &second}}.validate()), std::invalid_argument);

    const AovType beyond{.name = "Beyond", .slot = nr::graphics::ExtensionAovCount};
    CHECK_THROWS_AS((RendererExtensions{{}, {&beyond}}.validate()), std::invalid_argument);

    const RenderableType meshMask{.name = "Mesh mask", .rayMask = nr::graphics::RaytracingMaskCamera};
    CHECK_THROWS_AS((RendererExtensions{{&meshMask}, {}}.validate()), std::invalid_argument);

    const RenderableType twoBits{.name = "Two bits", .rayMask = 0x30};
    CHECK_THROWS_AS((RendererExtensions{{&twoBits}, {}}.validate()), std::invalid_argument);

    const RenderableType left{.name = "Left", .rayMask = 0x10, .settings = {{"a", 3}}};
    const RenderableType sameMask{.name = "Same mask", .rayMask = 0x10};
    CHECK_THROWS_AS((RendererExtensions{{&left, &sameMask}, {}}.validate()), std::invalid_argument);

    const RenderableType sameSlot{.name = "Same slot", .rayMask = 0x20, .settings = {{"b", 3}}};
    CHECK_THROWS_AS((RendererExtensions{{&left, &sameSlot}, {}}.validate()), std::invalid_argument);
}

TEST_CASE("a registered import format is found by file ending and source type", "[extensions]")
{
    SceneImporter::RegisterFormat({.sourceTypes = {"test-format"}, .extensions = {".testfmt"}});

    CHECK(SceneImporter::FindFormatByFile("Scene.TESTFMT") != nullptr);
    CHECK(SceneImporter::FindFormatBySourceType("test-format") != nullptr);
    CHECK(SceneImporter::FindFormatByFile("scene.unknown") == nullptr);
    CHECK_THROWS_AS(SceneImporter::RegisterFormat({.sourceTypes = {"other"}, .extensions = {".testfmt"}}),
        std::invalid_argument);
}

TEST_CASE("the Gaussian module imports splat files once registered", "[extensions]")
{
    nr::gaussian::registerImportFormat();

    CHECK(SceneImporter::FindFormatByFile("room.sog") != nullptr);
    CHECK(SceneImporter::FindFormatBySourceType("gaussian") != nullptr);
    CHECK_THROWS_AS(nr::gaussian::registerImportFormat(), std::invalid_argument);
}
