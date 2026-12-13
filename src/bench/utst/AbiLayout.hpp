#ifndef VERNIER_ABILAYOUT_HPP
#define VERNIER_ABILAYOUT_HPP
/**
 * @file AbiLayout.hpp
 * @brief Test helpers: describe a struct's or a class's layout member by
 * member, for the layout tests PerfAbi_uTest.cpp and, in the GPU build,
 * PerfGpuResultLayout_uTest.cpp.
 *
 * A description holds its type's member count, in a structured binding that
 * does not compile when a member is added or removed (VERNIER_MEMBER_COUNT),
 * and each member's type and place directly after the one before it (a table
 * of VERNIER_PINNED_MEMBER entries, checked by expectContiguousFrom()).
 * Together that fails for a member added anywhere, into padding where sizeof
 * cannot show it included, removed, reordered or retyped.
 */

#include <gtest/gtest.h>

#include <cstddef>

#include <type_traits>

// offsetof on a struct with std::string members is conditionally supported;
// every toolchain this project builds with supports it, and the alternative
// (member-pointer arithmetic on a live object) says the same thing less clearly.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

namespace vernier {
namespace bench {
namespace test {

/// One pinned member: its name, where it is, how big it is, how it aligns.
struct Member {
  const char* name;
  std::size_t offset;
  std::size_t size;
  std::size_t align;
};

/// Where the first member of a class with virtual functions starts, after
/// its pointer to the virtual table: a profiler class's or a plan's, whose
/// base classes have no members.
inline constexpr std::size_t AFTER_VPTR = sizeof(void*);

/// Where a member of alignment @p align starts when it directly follows a
/// member that ends at @p prevEnd.
constexpr std::size_t startAfter(std::size_t prevEnd, std::size_t align) {
  return (prevEnd + align - 1) / align * align;
}

/// Expects @p members to be packed back to back from offset @p first, in this
/// order.
template <std::size_t N> void expectContiguousFrom(std::size_t first, const Member (&members)[N]) {
  std::size_t prevEnd = first;
  const char* prevName = "(start of struct)";
  for (const Member& m : members) {
    EXPECT_EQ(m.offset, startAfter(prevEnd, m.align))
        << "'" << m.name << "' does not directly follow '" << prevName
        << "': a member was inserted, removed or reordered before it";
    prevEnd = m.offset + m.size;
    prevName = m.name;
  }
}

} // namespace test
} // namespace bench
} // namespace vernier

// Records a member and refuses to compile if its type changed.
#define VERNIER_PINNED_MEMBER(Struct, member, Type)                                                \
  (static_cast<void>(sizeof(char[std::is_same_v<decltype(Struct::member), Type> ? 1 : -1])),       \
   ::vernier::bench::test::Member{#member, offsetof(Struct, member), sizeof(Type), alignof(Type)})

// Does not compile unless Struct has exactly one member per name given: a
// structured binding of every member.
#define VERNIER_MEMBER_COUNT(Struct, ...)                                                          \
  [[maybe_unused]] const auto MEMBERS = [](Struct& o) { [[maybe_unused]] auto& [__VA_ARGS__] = o; }

// VERNIER_MEMBER_COUNT for a class whose members are private. Clang
// decomposes them in a structured binding when the source is compiled without
// access checking (-fno-access-control); GCC decomposes only accessible
// members whatever the flag, so a GCC build holds such a class by its member
// table and its size, and leaves its member count to the clang builds.
#if defined(__clang__)
#define VERNIER_PRIVATE_MEMBER_COUNT(Struct, ...) VERNIER_MEMBER_COUNT(Struct, __VA_ARGS__)
#else
#define VERNIER_PRIVATE_MEMBER_COUNT(Struct, ...) static_cast<void>(0)
#endif

#endif // VERNIER_ABILAYOUT_HPP
