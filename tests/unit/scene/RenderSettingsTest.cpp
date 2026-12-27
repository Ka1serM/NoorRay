#include <catch2/catch_test_macros.hpp>
#include "Shared/RenderSettings.h"

TEST_CASE("indirect light clamp defaults to Blender's value", "[render-settings][clamp]")
{
    RenderSettings settings;

    CHECK(settings.indirectLightClamp == 10.0f);
}

TEST_CASE("custom settings take part in comparison", "[render-settings][custom]")
{
    RenderSettings left;
    RenderSettings right;
    CHECK(left == right);

    right.custom["gaussian.shDegree"] = 2.0f;
    CHECK_FALSE(left == right);
}
