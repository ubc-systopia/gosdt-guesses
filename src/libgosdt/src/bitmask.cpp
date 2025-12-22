#include <bitmask.hpp>

#include "utils/logging.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <gmp.h>
#include <memory>
#include <oneapi/tbb/scalable_allocator.h>
#include <optional>

#define gosdt_log(X) (NULL);

static const mp_limb_t FULL_LIMB = ~mp_limb_t(0);
static const mp_limb_t EMPTY_LIMB = mp_limb_t(0);
#define LAST_LIMB_MASK(len) (FULL_LIMB >> (mp_bits_per_limb - ((len) % mp_bits_per_limb)))

tbb::scalable_allocator<mp_limb_t> Bitmask::allocator = tbb::scalable_allocator<mp_limb_t>();

Bitmask::Bitmask()
  : set_len(0)
  , limb_len(0)
  , block_len(0)
  , depth_budget(std::nullopt)
  , data(nullptr)
{
}

Bitmask::Bitmask(u16 size, Bitmask::InitialState state)
  : set_len(size)
  , limb_len(size / mp_bits_per_limb + (size % mp_bits_per_limb != 0))
  , block_len(limb_len * sizeof(mp_limb_t))
  , depth_budget(std::nullopt)
  , data(allocator.allocate(limb_len))
{
        switch (state) {
                case Bitmask::InitialState::Zero:
                        memzero();
                        break;
                case Bitmask::InitialState::Fill:
                        memfill();
                        break;
                case Bitmask::InitialState::Uninit:
                        // Even if we don't want to initialize the valid memory, we still need to zero out the excess
                        // bits in the last limb.
                        data[limb_len - 1] &= LAST_LIMB_MASK(set_len);
                        break;
        }
}

Bitmask::Bitmask(u16 size, i8 depth, InitialState state)
  : set_len(size)
  , limb_len(size / mp_bits_per_limb + (size % mp_bits_per_limb != 0))
  , block_len(limb_len * sizeof(mp_limb_t))
  , depth_budget(depth)
  , data(allocator.allocate(limb_len))
{
        switch (state) {
                case Bitmask::InitialState::Zero:
                        memzero();
                        break;
                case Bitmask::InitialState::Fill:
                        memfill();
                        break;
                case Bitmask::InitialState::Uninit:
                        // Even if we don't want to initialize the valid memory, we still need to zero out the excess
                        // bits in the last limb.
                        data[limb_len - 1] &= LAST_LIMB_MASK(set_len);
                        break;
        }
}

Bitmask::~Bitmask()
{
        gosdt_log("Bitmask::~Bitmask()");
        Bitmask::allocator.deallocate(data, limb_len);
        set_len = -1;
        limb_len = -1;
        block_len = -1;
        depth_budget = -1;
        data = nullptr;
}

Bitmask::Bitmask(const Bitmask& other)
{
        gosdt_log("Bitmask::copy_construct");
        set_len = other.set_len;
        limb_len = other.limb_len;
        block_len = other.block_len;
        depth_budget = other.depth_budget;
        data = Bitmask::allocator.allocate(limb_len);
        std::memcpy(data, other.data, block_len);
}

Bitmask::Bitmask(Bitmask&& other) noexcept
{
        gosdt_log("Bitmask::move_construct");
        set_len = other.set_len;
        limb_len = other.limb_len;
        block_len = other.block_len;
        depth_budget = other.depth_budget;
        data = other.data;

        other.set_len = -1;
        other.limb_len = -1;
        other.block_len = -1;
        other.depth_budget = -1;
        other.data = nullptr;
}

Bitmask&
Bitmask::operator=(const Bitmask& other)
{
        gosdt_log("Bitmask::copy_asign");
        if (set_len == other.set_len) {
                assert(limb_len == other.limb_len);
                assert(block_len == other.block_len);
                assert(data != nullptr);
                depth_budget = other.depth_budget;
                std::memcpy(data, other.data, block_len);
        } else if (data != nullptr) {
                allocator.deallocate(data, limb_len);
                set_len = other.set_len;
                limb_len = other.limb_len;
                block_len = other.block_len;
                depth_budget = other.depth_budget;
                data = allocator.allocate(limb_len);
                std::memcpy(data, other.data, block_len);
        } else {
                set_len = other.set_len;
                limb_len = other.limb_len;
                block_len = other.block_len;
                depth_budget = other.depth_budget;
                data = allocator.allocate(limb_len);
                std::memcpy(data, other.data, block_len);
        }
        return *this;
}

Bitmask&
Bitmask::operator=(Bitmask&& other) noexcept
{
        gosdt_log("Bitmask::move_asign");
        if (data != nullptr) {
                allocator.deallocate(data, limb_len);
        }
        set_len = other.set_len;
        limb_len = other.limb_len;
        block_len = other.limb_len;
        depth_budget = other.depth_budget;
        data = other.data;

        other.set_len = -1;
        other.limb_len = -1;
        other.block_len = -1;
        other.depth_budget = -1;
        other.data = nullptr;
        return *this;
}

void
Bitmask::memzero()
{
        mpn_zero(data, limb_len);
}

void
Bitmask::memfill()
{
        std::memset(data, UINT8_MAX, block_len);
        data[limb_len - 1] &= LAST_LIMB_MASK(set_len);
}

bool
Bitmask::get(u16 index) const
{
        u64 limb_index = index / mp_bits_per_limb;
        u64 bit_index = index % mp_bits_per_limb;
        mp_limb_t limb = data[limb_index];
        return (limb >> bit_index) & 0x01;
}

void
Bitmask::set(u16 index, bool value)
{
        size_t limb_index = index / mp_bits_per_limb;
        size_t bit_index = index % mp_bits_per_limb;
        mp_limb_t mask = mp_limb_t(1) << bit_index;
        if (value) {
                data[limb_index] |= mask;
        } else {
                data[limb_index] &= ~mask;
        }
}

u16
Bitmask::count() const
{
        return mpn_popcount(data, limb_len);
}

i16
Bitmask::scan(u16 start, bool value) const
{
        assert(start < set_len);
        size_t block_index = start / mp_bits_per_limb;
        mp_limb_t skip_block = FULL_LIMB;
        mp_limb_t mask_block = (mp_limb_t(1) << (start % mp_bits_per_limb)) - 1;
        if (value) {
                skip_block = ~skip_block;
                mask_block = (~mp_limb_t(0)) << (start % mp_bits_per_limb);
        }
        mp_limb_t block = data[block_index] & mask_block;
        while (block == skip_block) {
                block_index++;
                if (block_index >= limb_len) {
                        return set_len;
                }
                block = data[block_index];
        }
        size_t bit_index = (value) ? mpn_scan1(&block, 0) : mpn_scan0(&block, 0);
        return block_index * mp_bits_per_limb + bit_index;
}

u64
Bitmask::hash() const
{
        size_t seed = 0;
        for (size_t i = 0; i < limb_len; i++) {
                seed ^= data[i] + 0x9E3779B9 + (seed << 6) + (seed >> 2);
        }
        return seed;
}

bool
Bitmask::equal(const Bitmask& lhs, const Bitmask& rhs)
{
        return lhs.data == rhs.data || mpn_cmp(lhs.data, rhs.data, lhs.limb_len) == 0;
}

void
Bitmask::bit_and(const Bitmask& a, const Bitmask& b, Bitmask& out)
{
        mpn_and_n(out.data, a.data, b.data, a.limb_len);
}

void
Bitmask::bit_or(const Bitmask& a, const Bitmask& b, Bitmask& out)
{
        mpn_ior_n(out.data, a.data, b.data, a.limb_len);
}

void
Bitmask::bit_xor(const Bitmask& a, const Bitmask& b, Bitmask& out)
{
        mpn_xor_n(out.data, a.data, b.data, a.limb_len);
}

void
Bitmask::bit_xnor(const Bitmask& a, const Bitmask& b, Bitmask& out)
{
        mpn_xnor_n(out.data, a.data, b.data, a.limb_len);
        out.data[out.limb_len - 1] &= LAST_LIMB_MASK(out.set_len);
}

void
Bitmask::bit_nior(const Bitmask& a, const Bitmask& b, Bitmask& out)
{
        mpn_nior_n(out.data, a.data, b.data, a.limb_len);
        out.data[out.limb_len - 1] &= LAST_LIMB_MASK(out.set_len);
}

void
Bitmask::bit_flip(const Bitmask& a, Bitmask& out)
{
        mpn_nior_n(out.data, a.data, a.data, a.limb_len);
        out.data[out.limb_len - 1] &= LAST_LIMB_MASK(out.set_len);
}

std::string
Bitmask::to_string() const
{
        std::string str;
        str.resize(set_len);
        for (u16 i = 0; i < set_len; i++) {
                str[i] = get(i) ? '1' : '0';
        }
        return str;
}

void
Bitmask::set_depth(i8 depth)
{
        depth_budget = depth;
}

std::optional<i8>
Bitmask::get_depth() const
{
        return depth_budget;
}
