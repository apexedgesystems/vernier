/**
 * @file FrameNames_uTest.cpp
 * @brief Unit tests for FrameNames.hpp: this process's frames named from the
 * objects it has loaded, and the off-CPU dump's stacks of addresses alone
 * given those names.
 *
 * Notes:
 *  - The frames named are this test program's own functions and the C
 *    library's pthread_mutex_lock; the program keeps its symbol table and
 *    carries a build id. The symbol tables, notes and dumps the other cases
 *    read are written for them, in the layouts the ELF format and bpftrace
 *    give.
 */

#include "src/bench/src/FrameNames.hpp"
#include "src/bench/utst/ReadinessFixtures.hpp"

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__

namespace fn = vernier::bench::frame_names;

namespace frame_names_test {

/** @brief Writes the address it returns to, a point inside its caller, to @p at. */
[[gnu::noinline]] void returnAddressInto(std::uintptr_t& at) {
  at = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  asm volatile("" ::: "memory");
}

/** @brief The function whose frame the cases name: @p at receives a point inside it. */
[[gnu::noinline]] void namedFrame(std::uintptr_t& at) {
  returnAddressInto(at);
  asm volatile("" ::: "memory");
}

} // namespace frame_names_test

namespace {

/** @brief A point inside frame_names_test::namedFrame(), and its offset from the start. */
struct PointInFrame {
  std::uintptr_t address = 0;
  std::uintptr_t offset = 0;
};

PointInFrame pointInNamedFrame() {
  PointInFrame point;
  frame_names_test::namedFrame(point.address);
  point.offset = point.address - reinterpret_cast<std::uintptr_t>(&frame_names_test::namedFrame);
  return point;
}

/** @brief True when @p name is frame_names_test::namedFrame()'s at @p offset. */
bool namesTheFrame(const std::string& name, std::uintptr_t offset) {
  return name.rfind("frame_names_test::namedFrame(", 0) == 0 &&
         name.ends_with(")+" + std::to_string(offset));
}

/** @brief This program as the dynamic linker lists it: the first object. */
fn::LoadedObject thisProgram() {
  const std::vector<fn::LoadedObject> OBJECTS = fn::loadedObjects();
  return OBJECTS.empty() ? fn::LoadedObject{} : OBJECTS.front();
}

/** @brief A note as an ELF file holds it: its header, its name and its descriptor, each padded. */
std::string note(std::uint32_t type, const std::string& name, const std::string& desc,
                 std::size_t descPadding = 4) {
  ElfW(Nhdr) header{};
  header.n_namesz = static_cast<std::uint32_t>(name.size());
  header.n_descsz = static_cast<std::uint32_t>(desc.size());
  header.n_type = type;
  std::string bytes(reinterpret_cast<const char*>(&header), sizeof(header));
  bytes += name + std::string((4 - name.size() % 4) % 4, '\0');
  bytes += desc + std::string((descPadding - desc.size() % descPadding) % descPadding, '\0');
  return bytes;
}

/**
 * @brief An ELF file of this process's class and byte order, built for the
 * cases: its header, a symbol table, the table's names and a note section,
 * then the section headers, at the end as a linker puts them.
 */
struct ElfImage {
  std::vector<ElfW(Sym)> symbols{ElfW(Sym){}}; ///< The table, its null symbol first.
  std::string names{std::string(1, '\0')};     ///< The table's names, the empty one first.
  std::string notes;                           ///< The note section's bytes.
  std::string laterNotes;                      ///< A second note section's, when not empty.

  /** @brief Adds a symbol named @p name; returns the image. */
  ElfImage& symbol(const std::string& name, std::uintptr_t value, std::uintptr_t size,
                   unsigned type, unsigned binding, unsigned section = 1) {
    ElfW(Sym) added{};
    added.st_name = static_cast<ElfW(Word)>(names.size());
    names += name + std::string(1, '\0');
    added.st_info = static_cast<unsigned char>((binding << 4U) | type);
    added.st_shndx = static_cast<ElfW(Section)>(section);
    added.st_value = value;
    added.st_size = size;
    symbols.push_back(added);
    return *this;
  }

  /** @brief The file's bytes, @p change applied to its headers first. */
  std::string
  bytes(const std::function<void(ElfW(Ehdr) &, std::vector<ElfW(Shdr)>&)>& change = {}) const {
    ElfW(Ehdr) header{};
    std::memcpy(header.e_ident, ELFMAG, SELFMAG);
    header.e_ident[EI_CLASS] = sizeof(void*) == 8 ? ELFCLASS64 : ELFCLASS32;
    header.e_ident[EI_DATA] = __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ ? ELFDATA2LSB : ELFDATA2MSB;
    header.e_ident[EI_VERSION] = EV_CURRENT;
    header.e_type = ET_DYN;
    header.e_ehsize = sizeof(header);
    header.e_shentsize = sizeof(ElfW(Shdr));
    std::string body(sizeof(header), '\0');
    const auto append = [&body](const void* data, std::size_t size) {
      const std::size_t AT = body.size();
      body.append(static_cast<const char*>(data), size);
      return AT;
    };
    std::vector<ElfW(Shdr)> sections(4);
    sections[1].sh_type = SHT_SYMTAB;
    sections[1].sh_size = symbols.size() * sizeof(ElfW(Sym));
    sections[1].sh_offset = append(symbols.data(), sections[1].sh_size);
    sections[1].sh_entsize = sizeof(ElfW(Sym));
    sections[1].sh_link = 2;
    sections[2].sh_type = SHT_STRTAB;
    sections[2].sh_size = names.size();
    sections[2].sh_offset = append(names.data(), names.size());
    sections[3].sh_type = SHT_NOTE;
    sections[3].sh_size = notes.size();
    sections[3].sh_offset = append(notes.data(), notes.size());
    sections[3].sh_addralign = 4;
    if (!laterNotes.empty()) {
      sections.emplace_back(sections[3]);
      sections[4].sh_size = laterNotes.size();
      sections[4].sh_offset = append(laterNotes.data(), laterNotes.size());
    }
    header.e_shoff = body.size();
    header.e_shnum = static_cast<ElfW(Half)>(sections.size());
    if (change) {
      change(header, sections);
    }
    std::memcpy(body.data(), &header, sizeof(header));
    for (const ElfW(Shdr) & SECTION : sections) {
      append(&SECTION, sizeof(SECTION));
    }
    return body;
  }
};

/** @brief The symbols' starts, sizes, ranks and names, one string each, for a comparison. */
std::vector<std::string> described(const std::vector<fn::Symbol>& symbols) {
  std::vector<std::string> out;
  for (const fn::Symbol& symbol : symbols) {
    std::ostringstream text;
    text << std::hex << symbol.start << " " << symbol.size << " " << symbol.rank << " "
         << symbol.name;
    out.push_back(text.str());
  }
  return out;
}

/** @brief A resolver that names the addresses @p names holds and no other, counting its calls. */
struct Resolver {
  std::map<std::uintptr_t, std::string> names;
  int calls = 0;

  std::function<std::string(std::uintptr_t)> fn() {
    return [this](std::uintptr_t address) {
      ++calls;
      const auto FOUND = names.find(address);
      return FOUND == names.end() ? std::string{} : FOUND->second;
    };
  }
};

} // namespace

/* ----------------------------- This process ----------------------------- */

/** @test A point inside a function of this program is that function's, at its offset */
TEST(FrameNamesTest, NamesAFunctionOfThisProgram) {
  const PointInFrame POINT = pointInNamedFrame();
  ASSERT_GT(POINT.offset, 0U);
  fn::ProcessFrames frames;
  const std::string NAME = frames.name(POINT.address);
  EXPECT_TRUE(namesTheFrame(NAME, POINT.offset)) << NAME << " for offset " << POINT.offset;
  EXPECT_EQ(frames.name(POINT.address), NAME) << "a second look gives the same name";
}

/**
 * @test A point inside a C library function is named from the library's
 * symbols. The function is the library's own definition, looked up through
 * its handle: a sanitizer runtime linked into this program defines the name
 * too, to intercept the call, and a lookup in the default scope finds that one.
 */
TEST(FrameNamesTest, NamesAFunctionOfALoadedLibrary) {
  void* const LIBC = ::dlopen("libc.so.6", RTLD_LAZY | RTLD_NOLOAD);
  ASSERT_NE(LIBC, nullptr) << ::dlerror();
  void* const LOCK = ::dlsym(LIBC, "pthread_mutex_lock");
  ::dlclose(LIBC);
  ASSERT_NE(LOCK, nullptr) << ::dlerror();
  fn::ProcessFrames frames;
  const std::string NAME = frames.name(reinterpret_cast<std::uintptr_t>(LOCK) + 8);
  EXPECT_NE(NAME.find("pthread_mutex_lock"), std::string::npos) << NAME;
  EXPECT_TRUE(NAME.ends_with("+8")) << NAME;
}

/** @test An address of the heap, of no page, or of this program's data has no name */
TEST(FrameNamesTest, AnAddressNoFunctionHoldsHasNoName) {
  static int data = 0;
  const auto HEAP = std::make_unique<char[]>(64);
  fn::ProcessFrames frames;
  EXPECT_EQ(frames.name(reinterpret_cast<std::uintptr_t>(HEAP.get())), "");
  EXPECT_EQ(frames.name(0), "");
  EXPECT_EQ(frames.name(reinterpret_cast<std::uintptr_t>(&data)), "")
      << "the program holds the address, and no function of it does";
}

/**
 * @test This program's own file names its frames only when it carries the
 * build id the program was loaded with: a file of another build is not read.
 */
TEST(FrameNamesTest, FileOfAnotherBuildIsNotRead) {
  const PointInFrame POINT = pointInNamedFrame();
  const fn::LoadedObject PROGRAM = thisProgram();
  ASSERT_EQ(PROGRAM.path, "/proc/self/exe");
  ASSERT_FALSE(PROGRAM.buildId.empty()) << "this program carries no build id";
  EXPECT_TRUE(namesTheFrame(fn::ProcessFrames({PROGRAM}).name(POINT.address), POINT.offset));
  fn::LoadedObject rebuilt = PROGRAM;
  rebuilt.buildId = std::string(PROGRAM.buildId.size(), 'f');
  EXPECT_EQ(fn::ProcessFrames({rebuilt}).name(POINT.address), "");
  fn::LoadedObject unidentified = PROGRAM;
  unidentified.buildId.clear();
  EXPECT_EQ(fn::ProcessFrames({unidentified}).name(POINT.address), "")
      << "a file with a build id is not one loaded without";
}

/**
 * @test With no file of its own, an object is named from the debug file its
 * build id names under the debug root, .build-id/<xx>/<rest>.debug; with no
 * such file, it is not.
 */
TEST(FrameNamesTest, DebugFileByBuildIdNamesAnObject) {
  const PointInFrame POINT = pointInNamedFrame();
  fn::LoadedObject program = thisProgram();
  ASSERT_GT(program.buildId.size(), 2U);
  program.path.clear();
  vernier::bench::test::FakeToolDir root;
  EXPECT_EQ(fn::ProcessFrames({program}, root.path()).name(POINT.address), "");
  const std::string ID = program.buildId;
  const std::filesystem::path DEBUG_FILE = std::filesystem::path(root.path()) / ".build-id" /
                                           ID.substr(0, 2) / (ID.substr(2) + ".debug");
  std::filesystem::create_directories(DEBUG_FILE.parent_path());
  std::filesystem::create_symlink(std::filesystem::read_symlink("/proc/self/exe"), DEBUG_FILE);
  EXPECT_TRUE(
      namesTheFrame(fn::ProcessFrames({program}, root.path()).name(POINT.address), POINT.offset));
}

/** @test An address in no segment of the objects given has no name, whatever their symbols */
TEST(FrameNamesTest, AddressOutsideEverySegmentHasNoName) {
  const PointInFrame POINT = pointInNamedFrame();
  fn::LoadedObject program = thisProgram();
  ASSERT_FALSE(program.segments.empty());
  fn::LoadedObject moved = program;
  for (auto& [start, end] : moved.segments) {
    start += 1U << 30U;
    end += 1U << 30U;
  }
  EXPECT_EQ(fn::ProcessFrames({moved}).name(POINT.address), "");
  EXPECT_TRUE(namesTheFrame(fn::ProcessFrames({program}).name(POINT.address), POINT.offset));
  fn::LoadedObject edge = program;
  edge.segments = {{POINT.address - 4, POINT.address}};
  EXPECT_EQ(fn::ProcessFrames({edge}).name(POINT.address), "") << "a segment ends before its end";
  edge.segments = {{POINT.address + 1, POINT.address + 4}};
  EXPECT_EQ(fn::ProcessFrames({edge}).name(POINT.address), "");
  edge.segments = {{POINT.address, POINT.address + 1}};
  EXPECT_TRUE(namesTheFrame(fn::ProcessFrames({edge}).name(POINT.address), POINT.offset))
      << "a segment holds its start";
}

/* ----------------------------- Symbols ----------------------------- */

/**
 * @test A symbol holds [start, start + size): its first byte at offset 0, its
 * last, and not the byte after it or before it; one of size 0 holds nothing.
 */
TEST(FrameNamesTest, SymbolHoldsItsStartToItsEnd) {
  const std::vector<fn::Symbol> SYMBOLS{{0x1000, 0x10, 0, "f"}, {0x2000, 0, 0, "label"}};
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x1000), "f+0");
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x100F), "f+15");
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x1010), "");
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x0FFF), "");
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x2000), "");
}

/**
 * @test Of the symbols that hold an address, the one that starts last names
 * it; at one start, a global binding before a weak one before a local one,
 * then the shorter name, then the first listed, in any order of the table.
 */
TEST(FrameNamesTest, HolderIsTheInnermostAndTheBestRanked) {
  const std::vector<fn::Symbol> NESTED{{0x2000, 0x100, 0, "outer"}, {0x2040, 0x10, 0, "inner"}};
  EXPECT_EQ(fn::nameIn(NESTED, 0x2044), "inner+4");
  EXPECT_EQ(fn::nameIn(NESTED, 0x2050), "outer+80");
  EXPECT_EQ(fn::nameIn({NESTED[1], NESTED[0]}, 0x2044), "inner+4");
  std::vector<fn::Symbol> aliases{{0x3000, 0x20, 2, "lock"},
                                  {0x3000, 0x20, 1, "weak_lock"},
                                  {0x3000, 0x20, 0, "__pthread_lock"},
                                  {0x3000, 0x20, 0, "the_lock"},
                                  {0x3000, 0x20, 0, "our_lock"}};
  EXPECT_EQ(fn::nameIn(aliases, 0x3004), "the_lock+4");
  std::reverse(aliases.begin(), aliases.end());
  EXPECT_EQ(fn::nameIn(aliases, 0x3004), "our_lock+4");
  const std::vector<fn::Symbol> WEAK_OR_LOCAL{{0x4000, 0x8, 2, "l"}, {0x4000, 0x8, 1, "weak"}};
  EXPECT_EQ(fn::nameIn(WEAK_OR_LOCAL, 0x4000), "weak+0");
}

/** @test A C++ name is shown demangled, as bpftrace shows it; another as its table spells it */
TEST(FrameNamesTest, NamesAreDemangled) {
  const std::vector<fn::Symbol> SYMBOLS{{0x5000, 0x10, 0, "_ZN3foo3barEv"},
                                        {0x6000, 0x10, 0, "pthread_mutex_lock@@GLIBC_2.2.5"}};
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x5001), "foo::bar()+1");
  EXPECT_EQ(fn::nameIn(SYMBOLS, 0x6002), "pthread_mutex_lock@@GLIBC_2.2.5+2");
  EXPECT_EQ(fn::demangled("_Z"), "_Z") << "a broken mangled name stays as it is";
  EXPECT_EQ(fn::demangled("f"), "f") << "a C name that is also a type's mangling is not demangled";
  EXPECT_EQ(fn::demangled("i"), "i");
}

/** @test An image that is not an ELF file of this process's kind, or is cut, names nothing */
TEST(FrameNamesTest, ImageThatIsNotAWholeElfFileHoldsNoSymbols) {
  EXPECT_TRUE(fn::imageSymbols("not an ELF file at all, but long enough to hold a header "
                               "of one and more")
                  .symbols.empty());
  EXPECT_TRUE(fn::imageSymbols("").symbols.empty());
  std::ifstream in("/proc/self/exe", std::ios::binary);
  std::string head(256, '\0');
  in.read(head.data(), static_cast<std::streamsize>(head.size()));
  EXPECT_TRUE(fn::imageSymbols(head).symbols.empty());
  const fn::ImageSymbols WHOLE = fn::fileSymbols("/proc/self/exe");
  EXPECT_FALSE(WHOLE.symbols.empty());
  EXPECT_EQ(WHOLE.buildId, thisProgram().buildId) << "the file's notes and the loaded segment's";
  EXPECT_TRUE(fn::fileSymbols("/nonexistent/program").symbols.empty());
}

/**
 * @test The build id is the GNU note of type 3, after other notes, an 8-aligned
 * property note among them; a note of that type under another name is not it,
 * and notes cut short hold none.
 */
TEST(FrameNamesTest, BuildIdIsTheGnuNote) {
  const std::string ID("\x01\x02\xA0\xFF\x10", 5);
  const std::string PROPERTY = note(5, std::string("GNU\0", 4), std::string(16, '\x07'), 8);
  const std::string TAG = note(1, std::string("GNU\0", 4), std::string(16, '\0'));
  const std::string BUILD = note(NT_GNU_BUILD_ID, std::string("GNU\0", 4), ID);
  EXPECT_EQ(fn::buildIdIn(PROPERTY + TAG + BUILD), "0102a0ff10");
  EXPECT_EQ(fn::buildIdIn(note(NT_GNU_BUILD_ID, std::string("XYZ\0", 4), ID) + TAG), "");
  EXPECT_EQ(fn::buildIdIn(note(4, std::string("GNU\0", 4), ID)), "");
  EXPECT_EQ(fn::buildIdIn(note(NT_GNU_BUILD_ID, "GNU", ID)), "")
      << "the name is GNU with its terminating zero";
  EXPECT_EQ(fn::buildIdIn((PROPERTY + BUILD).substr(0, PROPERTY.size() + BUILD.size() - 4)), "");
  EXPECT_EQ(fn::buildIdIn(""), "");
}

/**
 * @test An image's symbols are those of its symbol table that are functions
 * (STT_FUNC or STT_GNU_IFUNC), defined, sized and named, each ranked by its
 * binding; its build id is the one its note sections hold, which a note
 * section after it, holding none, leaves alone.
 */
TEST(FrameNamesTest, ImageSymbolsAreItsDefinedSizedNamedFunctions) {
  ElfImage image;
  image.symbol("global_function", 0x100, 0x10, STT_FUNC, STB_GLOBAL)
      .symbol("weak_function", 0x200, 0x20, STT_FUNC, STB_WEAK)
      .symbol("local_function", 0x300, 0x30, STT_FUNC, STB_LOCAL)
      .symbol("indirect_function", 0x400, 0x40, STT_GNU_IFUNC, STB_GLOBAL)
      .symbol("data", 0x500, 0x50, STT_OBJECT, STB_GLOBAL)
      .symbol("undefined_function", 0x600, 0x60, STT_FUNC, STB_GLOBAL, SHN_UNDEF)
      .symbol("label", 0x700, 0, STT_FUNC, STB_GLOBAL)
      .symbol("", 0x800, 0x80, STT_FUNC, STB_GLOBAL)
      .symbol("named_out_of_range", 0x900, 0x90, STT_FUNC, STB_GLOBAL);
  image.symbols.back().st_name = static_cast<ElfW(Word)>(image.names.size() + 100);
  image.notes = note(NT_GNU_BUILD_ID, std::string("GNU\0", 4), "\xab\xcd");
  image.laterNotes = note(1, std::string("GNU\0", 4), std::string(16, '\0'));
  const fn::ImageSymbols READ = fn::imageSymbols(image.bytes());
  EXPECT_EQ(READ.buildId, "abcd");
  EXPECT_EQ(described(READ.symbols),
            (std::vector<std::string>{"100 10 0 global_function", "200 20 1 weak_function",
                                      "300 30 2 local_function", "400 40 0 indirect_function"}));
  const auto DYNAMIC = [](ElfW(Ehdr) &, std::vector<ElfW(Shdr)>& sections) {
    sections[1].sh_type = SHT_DYNSYM;
  };
  EXPECT_EQ(fn::imageSymbols(image.bytes(DYNAMIC)).symbols.size(), 4U)
      << "a dynamic symbol table is read alike";
}

/**
 * @test An image of another kind, its magic, class, byte order or section
 * header size not this process's, holds nothing, nor does one whose section
 * headers end past it; a table whose bytes, names or link lie outside it,
 * or whose entries are not symbols, holds no symbol; a note section outside
 * it holds no build id. Headers that end exactly at its end are read.
 */
TEST(FrameNamesTest, ImageOfAnotherKindOrCutHoldsWhatLiesWithinIt) {
  ElfImage image;
  image.symbol("function", 0x100, 0x10, STT_FUNC, STB_GLOBAL);
  image.notes = note(NT_GNU_BUILD_ID, std::string("GNU\0", 4), "\x01");
  using Change = std::function<void(ElfW(Ehdr) &, std::vector<ElfW(Shdr)>&)>;
  const auto read = [&image](const Change& change) {
    return fn::imageSymbols(image.bytes(change));
  };
  const fn::ImageSymbols WHOLE = read({});
  EXPECT_EQ(WHOLE.symbols.size(), 1U) << "the section headers end at the image's end";
  EXPECT_EQ(WHOLE.buildId, "01");
  for (const auto& [WHAT, CHANGE] : std::vector<std::pair<std::string, Change>>{
           {"magic", [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)>&) { h.e_ident[EI_MAG1] = 'X'; }},
           {"class",
            [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)>&) {
              h.e_ident[EI_CLASS] = sizeof(void*) == 8 ? ELFCLASS32 : ELFCLASS64;
            }},
           {"byte order",
            [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)>&) {
              h.e_ident[EI_DATA] = h.e_ident[EI_DATA] == ELFDATA2LSB ? ELFDATA2MSB : ELFDATA2LSB;
            }},
           {"section header size",
            [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)>&) { h.e_shentsize += 8; }}}) {
    const fn::ImageSymbols OTHER = read(CHANGE);
    EXPECT_TRUE(OTHER.symbols.empty() && OTHER.buildId.empty()) << WHAT;
  }
  const fn::ImageSymbols PAST = read([](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)>&) { ++h.e_shoff; });
  EXPECT_TRUE(PAST.symbols.empty());
  EXPECT_EQ(PAST.buildId, "");
  for (const auto& [WHAT, CHANGE] : std::vector<std::pair<std::string, Change>>{
           {"table outside",
            [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)> & s) { s[1].sh_offset = h.e_shoff + 1; }},
           {"names outside",
            [](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)> & s) { s[2].sh_offset = h.e_shoff + 1; }},
           {"link outside", [](ElfW(Ehdr) &, std::vector<ElfW(Shdr)>& s) { s[1].sh_link = 4; }},
           {"entries not symbols",
            [](ElfW(Ehdr) &, std::vector<ElfW(Shdr)>& s) { s[1].sh_entsize += 8; }},
           {"not a symbol table",
            [](ElfW(Ehdr) &, std::vector<ElfW(Shdr)>& s) { s[1].sh_type = SHT_PROGBITS; }}}) {
    const fn::ImageSymbols CUT = read(CHANGE);
    EXPECT_TRUE(CUT.symbols.empty()) << WHAT;
    EXPECT_EQ(CUT.buildId, "01") << WHAT;
  }
  EXPECT_EQ(read([](ElfW(Ehdr) & h, std::vector<ElfW(Shdr)> & s) {
              s[3].sh_offset = h.e_shoff + 1;
            }).buildId,
            "");
}

/**
 * @test Units say whether .dwo files hold their debug info: a DWARF 5 one by
 * its type, wherever it stands; older ones by the image's .debug_addr, unless
 * a DWARF 5 unit may be the one that uses it. One unit cut short, without the
 * whole header of its kind, or of a kind not known, leaves it open, a whole
 * skeleton unit before or after it too.
 */
TEST(FrameNamesTest, UnitsSayWhetherTheirDebugInfoIsSplit) {
  const auto unit = [](std::uint16_t version, char type, std::uint32_t length) {
    std::string bytes(sizeof(length) + length, type);
    std::memcpy(bytes.data(), &length, sizeof(length));
    std::memcpy(bytes.data() + sizeof(length), &version, sizeof(version));
    return bytes;
  };
  // Each as long as its header: DWARF 5 compile and skeleton units, and a DWARF 4 one.
  const std::string WHOLE = unit(5, 1, 8);
  const std::string SKELETON = unit(5, 4, 16);
  const std::string OLDER = unit(4, 4, 7); // no type there: the byte is another field's
  EXPECT_EQ(fn::splitUnits(WHOLE + WHOLE, true), false);
  EXPECT_EQ(fn::splitUnits(WHOLE + SKELETON, true), true);
  EXPECT_EQ(fn::splitUnits(OLDER + WHOLE, false), false);
  EXPECT_EQ(fn::splitUnits(OLDER + OLDER, true), true);
  EXPECT_EQ(fn::splitUnits(OLDER + WHOLE, true), std::nullopt);
  EXPECT_EQ(fn::splitUnits(unit(5, 2, 20) + unit(5, 3, 8), true), false);
  EXPECT_EQ(fn::splitUnits(WHOLE + WHOLE.substr(0, 11), true), std::nullopt);
  for (const std::string& SHORT : {unit(5, 4, 3), unit(5, 4, 8), unit(5, 4, 15), unit(5, 1, 7),
                                   unit(5, 2, 19), unit(5, 3, 7), unit(4, 4, 6)}) {
    for (const std::string& UNITS : {SHORT + WHOLE, SHORT + SKELETON, SKELETON + SHORT}) {
      EXPECT_EQ(fn::splitUnits(UNITS, false), std::nullopt) << testing::PrintToString(UNITS);
    }
  }
  for (const std::string& OTHER :
       {unit(1, 1, 20), unit(6, 1, 20), unit(5, 0, 20), unit(5, 5, 20)}) {
    EXPECT_EQ(fn::splitUnits(OTHER, false), std::nullopt) << testing::PrintToString(OTHER);
    EXPECT_EQ(fn::splitUnits(SKELETON + OTHER, false), std::nullopt)
        << testing::PrintToString(OTHER);
  }
}

/* ----------------------------- The off-CPU dump ----------------------------- */

/** @test An address is "0x" and one to sixteen lower-case hex digits, as bpftrace prints one */
TEST(FrameNamesTest, AddressIsAsBpftracePrintsOne) {
  EXPECT_TRUE(fn::isAddress("0x7f9138b4e0"));
  EXPECT_TRUE(fn::isAddress("0xffffffffffffffff"));
  EXPECT_TRUE(fn::isAddress("0x0"));
  EXPECT_FALSE(fn::isAddress("0x"));
  EXPECT_FALSE(fn::isAddress("0x1ffffffffffffffff"));
  EXPECT_FALSE(fn::isAddress("0x7F91"));
  EXPECT_FALSE(fn::isAddress("0x12g4"));
  EXPECT_FALSE(fn::isAddress("start_thread+920"));
  EXPECT_FALSE(fn::isAddress(" 0x10"));
}

/**
 * @test An entry whose frames are all addresses is named where the resolver
 * names a frame; an address it gives no name stays, every frame keeps its
 * indentation, and the lines around the entry are as they were.
 */
TEST(FrameNamesTest, StackOfAddressesAloneIsNamed) {
  Resolver resolver;
  resolver.names = {{0x10, "lock+8"}, {0x20, "work(int)+4"}};
  const std::string DUMP = "offcpu armed 1 2\n\n@armed: 2\n@offcpu_blocks[\n    0x10\n"
                           "        0x20\n    0x30\n, worker]: 3\n@offcpu_ns[7]: 9\n";
  EXPECT_EQ(fn::namedAddressOnlyStacks(DUMP, resolver.fn()),
            "offcpu armed 1 2\n\n@armed: 2\n@offcpu_blocks[\n    lock+8\n        work(int)+4\n"
            "    0x30\n, worker]: 3\n@offcpu_ns[7]: 9\n");
  EXPECT_EQ(resolver.calls, 3);
}

/**
 * @test An entry in which bpftrace named a frame stays as printed, its
 * addresses with it, and the resolver is not asked; so does an entry of no
 * frame, and an address outside an entry.
 */
TEST(FrameNamesTest, StackWithANamedFrameStaysAsPrinted) {
  Resolver resolver;
  resolver.names = {{0x10, "lock+8"}, {0x20, "work(int)+4"}};
  const std::string DUMP = "0x10\n@offcpu_blocks[\n        0x10\n        start_thread+920\n"
                           "        0x20\n, worker]: 3\n@offcpu_blocks[\n, empty]: 1\n"
                           "@offcpu_blocks[\n        0x20\n        0x12g\n, other]: 2\n";
  EXPECT_EQ(fn::namedAddressOnlyStacks(DUMP, resolver.fn()), DUMP);
  EXPECT_EQ(resolver.calls, 0);
}

/**
 * @test Each entry is judged alone: of two, the one of addresses is named
 * and the other stays. A dump that ends without a line end, or inside an
 * entry, is named as far as it goes, its last line still without an end.
 */
TEST(FrameNamesTest, EachEntryIsJudgedAlone) {
  Resolver resolver;
  resolver.names = {{0x10, "lock+8"}};
  EXPECT_EQ(
      fn::namedAddressOnlyStacks("@offcpu_blocks[\n    0x10\n    main+4\n, a]: 1\n"
                                 "@offcpu_blocks[\n    0x10\n, b]: 2\n",
                                 resolver.fn()),
      "@offcpu_blocks[\n    0x10\n    main+4\n, a]: 1\n@offcpu_blocks[\n    lock+8\n, b]: 2\n");
  EXPECT_EQ(fn::namedAddressOnlyStacks("@offcpu_blocks[\n    0x10\n, b]: 2", resolver.fn()),
            "@offcpu_blocks[\n    lock+8\n, b]: 2");
  EXPECT_EQ(fn::namedAddressOnlyStacks("@offcpu_blocks[\n    0x10", resolver.fn()),
            "@offcpu_blocks[\n    lock+8");
  EXPECT_EQ(fn::namedAddressOnlyStacks("", resolver.fn()), "");
}

#endif // __linux__
