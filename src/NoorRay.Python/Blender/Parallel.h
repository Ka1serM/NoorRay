#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <utility>

namespace NoorRay::Python {

inline constexpr std::size_t minimumChunk = 1 << 16;
//! Read once, as glibc reads sysfs on each call of hardware_concurrency.
inline const std::size_t hardwareThreads = std::max(1u, std::thread::hardware_concurrency());

//! The number of chunks parallelFor splits count into: one per hardware thread, and none smaller than grain.
inline std::size_t chunkCount(const std::size_t count, const std::size_t grain = minimumChunk) {
    return std::clamp<std::size_t>(count / grain, 1, hardwareThreads);
}

//! Runs run(context, chunk) for each chunk on a pool of hardware threads that lives as long as the module; the caller takes chunks too and waits for all.
void runChunks(std::size_t chunks, void (*run)(void*, std::size_t), void* context);

//! Calls body(chunk, begin, end) for each chunk of [0, count), of at least grain items, and waits for all of them.
template <class Body>
void parallelFor(const std::size_t count, const std::size_t grain, Body&& body) {
    const std::size_t chunks = chunkCount(count, grain);
    if (chunks == 1) {
        body(std::size_t(0), std::size_t(0), count);
        return;
    }
    struct Context {
        Body& body;
        std::size_t count;
        std::size_t chunks;
    } context{body, count, chunks};
    const auto run = [](void* opaque, const std::size_t chunk) {
        Context& context = *static_cast<Context*>(opaque);
        context.body(chunk, context.count * chunk / context.chunks, context.count * (chunk + 1) / context.chunks);
    };
    runChunks(chunks, run, &context);
}

template <class Body>
void parallelFor(const std::size_t count, Body&& body) {
    parallelFor(count, minimumChunk, std::forward<Body>(body));
}

//! A 64-bit hash of bytes, so that a read notes the values of an array in place of a copy.
std::uint64_t hashBytes(std::span<const std::byte> bytes);

template <class T>
std::uint64_t hashValues(const std::span<const T> values) {
    return hashBytes(std::as_bytes(values));
}

}
