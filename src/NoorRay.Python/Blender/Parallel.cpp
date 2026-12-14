#include "NoorRay.Python/Blender/Parallel.h"

#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <vector>

namespace NoorRay::Python {

namespace {

class Pool {
public:
    Pool() {
        const std::size_t threads = hardwareThreads - 1;
        for (std::size_t index = 0; index < threads; ++index)
            workers.emplace_back([this](const std::stop_token stop) { work(stop); });
    }

    ~Pool() {
        for (std::jthread& worker : workers)
            worker.request_stop();
        wake.notify_all();
    }

    void run(const std::size_t chunks, void (*task)(void*, std::size_t), void* context) {
        //! One job at a time: a second caller waits for the first job to end.
        const std::scoped_lock job(jobMutex);
        {
            //! A worker that woke late for the last job may still be reading it.
            std::unique_lock lock(mutex);
            done.wait(lock, [&] { return active == 0; });
            this->task = task;
            this->context = context;
            this->chunks = chunks;
            next.store(0, std::memory_order_relaxed);
            remaining = chunks;
            ++epoch;
        }
        wake.notify_all();
        take();
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return remaining == 0 && active == 0; });
    }

private:
    void take() {
        std::size_t finished = 0;
        for (std::size_t chunk = next.fetch_add(1, std::memory_order_relaxed); chunk < chunks; chunk = next.fetch_add(1, std::memory_order_relaxed)) {
            task(context, chunk);
            ++finished;
        }
        const std::scoped_lock lock(mutex);
        remaining -= finished;
    }

    void work(const std::stop_token stop) {
        std::uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stop.stop_requested() || epoch != seen; });
                if (stop.stop_requested())
                    return;
                seen = epoch;
                ++active;
            }
            take();
            const std::scoped_lock lock(mutex);
            --active;
            done.notify_all();
        }
    }

    std::mutex jobMutex;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable done;
    void (*task)(void*, std::size_t) = nullptr;
    void* context = nullptr;
    std::size_t chunks = 0;
    std::atomic<std::size_t> next{0};
    std::size_t remaining = 0;
    std::size_t active = 0;
    std::uint64_t epoch = 0;
    std::vector<std::jthread> workers;
};

constexpr std::uint64_t hashSecrets[] = {0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull, 0x589965cc75374cc3ull,
                                         0x1d8e4e27c47d124full, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull};

std::uint64_t mix(const std::uint64_t a, const std::uint64_t b) {
    const unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
    return static_cast<std::uint64_t>(product) ^ static_cast<std::uint64_t>(product >> 64);
}

std::uint64_t word(const std::byte* const bytes) {
    std::uint64_t value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

}

std::uint64_t hashBytes(const std::span<const std::byte> bytes) {
    std::array<std::uint64_t, 4> lanes{hashSecrets[0], hashSecrets[1], hashSecrets[2], hashSecrets[3]};
    //! Four lanes of 16 bytes per step, each step depending on the lane before it, so the order of the bytes counts.
    const auto step = [&](const std::byte* const words) {
        for (std::size_t lane = 0; lane < lanes.size(); ++lane)
            lanes[lane] = mix(word(words + lane * 16) ^ lanes[lane], word(words + lane * 16 + 8) ^ hashSecrets[4 + lane] ^ std::rotl(lanes[lane], 29));
    };
    std::size_t offset = 0;
    for (; offset + 64 <= bytes.size(); offset += 64)
        step(bytes.data() + offset);
    std::byte tail[64] = {};
    std::memcpy(tail, bytes.data() + offset, bytes.size() - offset);
    step(tail);
    const std::uint64_t hash = mix(lanes[0] ^ hashSecrets[4], lanes[1] ^ hashSecrets[5]);
    return mix(hash ^ lanes[2], lanes[3] ^ hashSecrets[6] ^ bytes.size());
}

void runChunks(const std::size_t chunks, void (*const run)(void*, std::size_t), void* const context) {
    static Pool pool;
    pool.run(chunks, run, context);
}

}
