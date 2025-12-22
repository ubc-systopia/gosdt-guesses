#ifndef BITMASK_H
#define BITMASK_H

#include <gmp.h>
#include <optional>
#include <tbb/scalable_allocator.h>

#include <chrono>
#include <iostream>
#include <map>
#include <ostream>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "utils/typedefs.h"

class Bitmask
{
    public:
        enum class InitialState
        {
                Zero,
                Fill,
                Uninit,
        };

        /// The number of bits in a single limb.
        static constexpr mp_limb_t BITS_PER_LIMB = 8 * sizeof(mp_limb_t);

        Bitmask();
        Bitmask(u16 size, InitialState state);
        Bitmask(u16 size, i8 depth, InitialState state);

        // Bitmask must satisfy the rule of 5:
        ~Bitmask();
        Bitmask(const Bitmask& other);
        Bitmask(Bitmask&& other) noexcept;
        Bitmask& operator=(const Bitmask& other);
        Bitmask& operator=(Bitmask&& other) noexcept;

        // static Bitmask create_empty(u16 size);
        // static Bitmask create_full(u16 size);

        void memzero();
        void memfill();
        bool get(u16 index) const;
        void set(u16 index, bool value);
        u16 count() const;
        i16 scan(u16 start, bool value) const;
        u64 hash() const;
        static bool equal(const Bitmask& lhs, const Bitmask& rhs);
        static void bit_and(const Bitmask& a, const Bitmask& b, Bitmask& out);
        static void bit_or(const Bitmask& a, const Bitmask& b, Bitmask& out);
        static void bit_xor(const Bitmask& a, const Bitmask& b, Bitmask& out);
        static void bit_xnor(const Bitmask& a, const Bitmask& b, Bitmask& out);
        static void bit_nior(const Bitmask& a, const Bitmask& b, Bitmask& out);
        static void bit_flip(const Bitmask& a, Bitmask& out);

        std::string to_string() const;

        void set_depth(i8 depth);
        std::optional<i8> get_depth() const;

        /// The number of elements in the set.
        u16 set_len;
        /// The limb length of the set.
        u16 limb_len;
        /// The number of bytes taken up by this set.
        u16 block_len;

    private:
        ///
        static tbb::scalable_allocator<mp_limb_t> allocator;

        /// TODO!
        std::optional<i8> depth_budget;
        /// Pointer to the bitmask data.
        mp_limb_t* data;
};

// std overrides for Bitmask:
namespace std {

///
template<>
struct hash<Bitmask>
{
        size_t operator()(const Bitmask& set) const { return set.hash(); }
};

///
template<>
struct equal_to<Bitmask>
{
        bool operator()(const Bitmask& lhs, const Bitmask& rhs) const { return Bitmask::equal(lhs, rhs); }
};

}

#endif
