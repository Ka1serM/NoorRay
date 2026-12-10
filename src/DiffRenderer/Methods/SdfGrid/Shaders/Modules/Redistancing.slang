#pragma once

#include "SurfaceGrid.slang"

//! The parallel fast sweeping of Detrixhe et al. 2013 as in rgl-epfl/fastsweep, which Wang et al. 2024 run after every step.
static const float unknownDistance = 1e15;

//! As scikit-fmm: a node with a sign change to a neighbour takes the distance of the linear zero crossings along the axes and stays fixed.
void initializeDistances(Arguments arguments, uint word) {
    const Grid grid = arguments.grid;
    uint bits = 0;
    for (uint bit = 0; bit < 32; ++bit) {
        const uint index = word * 32 + bit;
        if (index >= grid.size.w)
            break;
        const float value = arguments.sdf[index];
        const int3 node = getNodePosition(grid, index);
        float3 crossings = float3(unknownDistance);
        bool border = false;
        [ForceUnroll]
        for (uint neighbour = 0; neighbour < 6; ++neighbour) {
            const int3 other = node + getNeighbourOffset(neighbour);
            if (!isNode(grid, other))
                continue;
            const float otherValue = arguments.sdf[getNodeIndex(grid, other)];
            if (value * otherValue >= 0.0)
                continue;
            border = true;
            const uint axis = neighbour / 2;
            crossings[axis] = min(crossings[axis], grid.origin.w * value / (value - otherValue));
        }
        float inverseSum = 0.0;
        [ForceUnroll]
        for (uint axis = 0; axis < 3; ++axis)
            if (crossings[axis] < unknownDistance)
                inverseSum += 1.0 / (crossings[axis] * crossings[axis]);
        const bool zero = value == 0.0;
        arguments.distances[index] = zero ? 0.0 : (border ? sqrt(1.0 / inverseSum) : unknownDistance);
        if (zero || border)
            bits |= 1u << bit;
    }
    arguments.frozen[word] = bits;
}

bool isFrozen(Arguments arguments, uint index) {
    return ((arguments.frozen[index >> 5] >> (index & 31)) & 1) != 0;
}

float loadDistance(Arguments arguments, int3 node) {
    return isNode(arguments.grid, node) ? arguments.distances[getNodeIndex(arguments.grid, node)] : unknownDistance;
}

//! The Godunov upwind solution of |grad d| = 1 from the smallest neighbour on each axis, solve_eikonal of fastsweep with equal spacing.
float solveEikonal(float current, float3 neighbours, float spacing) {
    float3 sorted = neighbours;
    if (sorted.x > sorted.y)
        sorted.xy = sorted.yx;
    if (sorted.y > sorted.z)
        sorted.yz = sorted.zy;
    if (sorted.x > sorted.y)
        sorted.xy = sorted.yx;
    if (sorted.x >= unknownDistance)
        return current;
    float distance = sorted.x + spacing;
    if (distance > sorted.y) {
        const float difference = sorted.x - sorted.y;
        distance = 0.5 * (sorted.x + sorted.y + sqrt(2.0 * spacing * spacing - difference * difference));
        if (distance > sorted.z) {
            const float sum = sorted.x + sorted.y + sorted.z;
            const float squares = dot(sorted, sorted);
            distance = (sum + sqrt(sum * sum - 3.0 * (squares - spacing * spacing))) / 3.0;
        }
    }
    return min(current, distance);
}

//! One node of one diagonal x + y + z = level; the nodes of a diagonal only read the neighbouring diagonals, so they update in place in parallel.
void sweepNode(Arguments arguments, uint index) {
    const Grid grid = arguments.grid;
    const int x = int(arguments.sweepRange.x + index % arguments.sweepRange.z);
    const int y = int(arguments.sweepRange.y + index / arguments.sweepRange.z);
    const int z = int(arguments.sweepLevel) - x - y;
    if (z < 0 || z >= int(grid.size.z) || x >= int(grid.size.x) || y >= int(grid.size.y))
        return;
    const int3 swept = int3(x, y, z);
    const int3 node = select(arguments.sweepFlip.xyz != 0, int3(grid.size.xyz) - 1 - swept, swept);
    const uint nodeIndex = getNodeIndex(grid, node);
    if (isFrozen(arguments, nodeIndex))
        return;
    float3 neighbours;
    [ForceUnroll]
    for (uint axis = 0; axis < 3; ++axis)
        neighbours[axis] = min(loadDistance(arguments, node + getNeighbourOffset(axis * 2)), loadDistance(arguments, node + getNeighbourOffset(axis * 2 + 1)));
    arguments.distances[nodeIndex] = solveEikonal(arguments.distances[nodeIndex], neighbours, grid.origin.w);
}

void applyDistance(Arguments arguments, uint index) {
    arguments.sdf[index] = sign(arguments.sdf[index]) * arguments.distances[index];
}
