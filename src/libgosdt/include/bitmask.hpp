#ifndef BITMASK_H
#define BITMASK_H

#include <gmp.h>
#include <optional>
#include <string>
#include <tbb/scalable_allocator.h>

#include "utils/typedefs.h"

class Bitmask
{
    public:

        /// The initial state of the Bitmask when it's allocated.
        enum class InitialState
        {
                /// All bits are initialized to zero.
                Zero,
                /// All bits are initialized to one.
                Fill,
                /// Bits are uninitialized, except for padding bits which are zeroed for consistency with count method.
                Uninit,
        };

        /// The number of bits in a single limb.
        static constexpr mp_limb_t BITS_PER_LIMB = 8 * sizeof(mp_limb_t);

        /// Constructs an empty Bitmask of length zero.
        Bitmask();
        /// Constructs a Bitmask of the given size and initial state.
        Bitmask(u16 size, InitialState state);
        /// Constructs a Bitmask of the given size, depth, and initial state.
        Bitmask(u16 size, i8 depth, InitialState state);
        /// Destroys the Bitmask, returning the allocated buffer to the Bitmask::allocator.
        ~Bitmask();
        /// Copy constructor
        Bitmask(const Bitmask& other);
        /// Move constructor
        Bitmask(Bitmask&& other) noexcept;
        /// Copy assignment
        Bitmask& operator=(const Bitmask& other);
        /// Move assignment
        Bitmask& operator=(Bitmask&& other) noexcept;
        /// Sets all bits to zero.
        void memzero();
        /// Sets all bits to one.
        void memfill();
        /// Gets the value of the bit at the given index, without bounds checking.
        bool unsafe_get(u16 index) const;
        /// Sets the value of the bit at the given index, without bounds checking.
        void unsafe_set(u16 index, bool value);
        /// Counts the number of bits set to one in the Bitmask.
        u16 count() const;
        /// Scans the Bitmask starting from the given index for the next bit with the given value, if no value is found returns set_len.
        i16 scan(u16 start, bool value) const;
        /// Computes a hash of the Bitmask.
        u64 hash() const;
        /// Compares two Bitmasks for equality. Assumes they are the same size.
        static bool equal(const Bitmask& lhs, const Bitmask& rhs);
        /// Performs a bitwise AND operation between two Bitmasks and stores the result in out. Assumes they are the same size.
        static void bit_and(const Bitmask& a, const Bitmask& b, Bitmask& out);
        /// Performs a bitwise OR operation between two Bitmasks and stores the result in out. Assumes they are the same size.
        static void bit_or(const Bitmask& a, const Bitmask& b, Bitmask& out);
        /// Performs a bitwise XOR operation between two Bitmasks and stores the result in out. Assumes they are the same size.
        static void bit_xor(const Bitmask& a, const Bitmask& b, Bitmask& out);
        /// Performs a bitwise XNOR operation between two Bitmasks and stores the result in out. Assumes they are the same size.
        static void bit_xnor(const Bitmask& a, const Bitmask& b, Bitmask& out);
        /// Performs a bitwise NIOR operation between two Bitmasks and stores the result in out. Assumes they are the same size.
        static void bit_nior(const Bitmask& a, const Bitmask& b, Bitmask& out);
        /// Performs a bitwise NOT operation on a Bitmask and stores the result in out. Assumes they are the same size.
        static void bit_flip(const Bitmask& a, Bitmask& out);
        /// Returns a string representation of the Bitmask.
        std::string to_string() const;
        /// Sets the depth budget for this Bitmask.
        void set_depth(i8 depth);
        /// Gets the depth budget for this Bitmask.
        std::optional<i8> get_depth() const;

        /// The number of elements in the set.
        u16 set_len;
        /// The limb length of the set.
        u16 limb_len;
        /// The number of bytes taken up by this set.
        u16 block_len;

    private:
        /// The allocator used for Bitmask data.
        static tbb::scalable_allocator<mp_limb_t> allocator;

        /// The optional depth budget for this Bitmask.
        std::optional<i8> depth_budget;
        /// Pointer to the bitmask data.
        mp_limb_t* data;
};

// std overrides for Bitmask:
namespace std {

/// Standard library functor specialization for hashing Bitmasks.
template<>
struct hash<Bitmask>
{
        size_t operator()(const Bitmask& set) const { return set.hash(); }
};

/// Standard library functor specialization for comparing Bitmasks for equality.
template<>
struct equal_to<Bitmask>
{
        bool operator()(const Bitmask& lhs, const Bitmask& rhs) const { return Bitmask::equal(lhs, rhs); }
};

}

#endif
