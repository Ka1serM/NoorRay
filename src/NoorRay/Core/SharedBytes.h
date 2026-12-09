#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace NoorRay::Core {

//! Copies share the bytes until one writes, as the texels of a large texture take gigabytes that a cache and its scenes would otherwise each hold.
class SharedBytes {
public:
    using value_type = std::byte;
    using size_type = std::size_t;
    using iterator = std::byte*;
    using const_iterator = const std::byte*;

    SharedBytes() = default;
    SharedBytes(std::vector<std::byte>&& bytes) : bytes(std::make_shared<std::vector<std::byte>>(std::move(bytes))) {}
    SharedBytes(const std::vector<std::byte>& bytes) : bytes(std::make_shared<std::vector<std::byte>>(bytes)) {}
    explicit SharedBytes(const size_type count, const std::byte value = {}) : bytes(std::make_shared<std::vector<std::byte>>(count, value)) {}
    SharedBytes(std::initializer_list<std::byte> values) : bytes(std::make_shared<std::vector<std::byte>>(values)) {}
    template <class Iterator>
    SharedBytes(Iterator first, Iterator last) : bytes(std::make_shared<std::vector<std::byte>>(first, last)) {}

    SharedBytes& operator=(std::vector<std::byte>&& other) {
        bytes = std::make_shared<std::vector<std::byte>>(std::move(other));
        return *this;
    }

    const std::byte* data() const { return bytes ? bytes->data() : nullptr; }
    std::byte* data() { return own().data(); }
    size_type size() const { return bytes ? bytes->size() : 0; }
    bool empty() const { return size() == 0; }
    const std::byte* begin() const { return data(); }
    const std::byte* end() const { return data() + size(); }
    std::byte* begin() { return data(); }
    std::byte* end() { return data() + size(); }
    const std::byte* cbegin() const { return begin(); }
    const std::byte* cend() const { return end(); }
    const std::byte& operator[](const size_type index) const { return (*bytes)[index]; }
    std::byte& operator[](const size_type index) { return own()[index]; }
    const std::byte& back() const { return bytes->back(); }

    //! Drops this reference; the bytes stay for the other copies.
    void clear() { bytes.reset(); }
    void shrink_to_fit() {
        if (bytes && bytes->empty())
            bytes.reset();
        else if (bytes && bytes.use_count() == 1)
            bytes->shrink_to_fit();
    }
    void resize(const size_type count, const std::byte value = {}) {
        if (count == size())
            return;
        if (bytes && bytes.use_count() > 1) {
            auto resized = std::make_shared<std::vector<std::byte>>(count, value);
            std::copy_n(bytes->begin(), std::min(count, bytes->size()), resized->begin());
            bytes = std::move(resized);
            return;
        }
        if (!bytes)
            bytes = std::make_shared<std::vector<std::byte>>();
        bytes->resize(count, value);
    }
    void reserve(const size_type count) { own().reserve(count); }
    void push_back(const std::byte value) { own().push_back(value); }
    template <class Iterator>
    void assign(Iterator first, Iterator last) {
        bytes = std::make_shared<std::vector<std::byte>>(first, last);
    }
    void assign(const size_type count, const std::byte value) { bytes = std::make_shared<std::vector<std::byte>>(count, value); }
    template <class Iterator>
    std::byte* insert(const std::byte* position, Iterator first, Iterator last) {
        const auto offset = position - data();
        std::vector<std::byte>& owned = own();
        return owned.data() + (owned.insert(owned.begin() + offset, first, last) - owned.begin());
    }
    void swap(SharedBytes& other) noexcept { bytes.swap(other.bytes); }

    operator std::span<const std::byte>() const { return {data(), size()}; }
    //! The bytes as a vector of their own, for an interface that takes one.
    std::vector<std::byte> toVector() const { return bytes ? *bytes : std::vector<std::byte>(); }

    bool operator==(const SharedBytes& other) const { return bytes == other.bytes || (size() == other.size() && std::equal(begin(), end(), other.begin())); }

private:
    std::vector<std::byte>& own() {
        if (!bytes)
            bytes = std::make_shared<std::vector<std::byte>>();
        else if (bytes.use_count() > 1)
            bytes = std::make_shared<std::vector<std::byte>>(*bytes);
        return *bytes;
    }

    std::shared_ptr<std::vector<std::byte>> bytes;
};

}
