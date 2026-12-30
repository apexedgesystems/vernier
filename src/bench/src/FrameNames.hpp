#ifndef VERNIER_FRAMENAMES_HPP
#define VERNIER_FRAMENAMES_HPP
/**
 * @file FrameNames.hpp
 * @brief Names for this process's user stack frames, "<symbol>+<offset>" as
 *        bpftrace names one, read from the objects the process has loaded:
 *        the off-CPU backend names with them the stacks its tracer printed
 *        as addresses alone.
 *
 * bpftrace 0.20 names a user stack only while the thread that recorded it
 * exists, so a thread that has exited by the time it prints its maps gets
 * every frame printed as an address; the process those threads belonged to
 * is alive at the stop, and its objects hold the code they ran. An object's symbols are
 * read from its file, when that file carries the object's build id (or
 * neither has one), and from its debug file under
 * <debug root>/.build-id/<xx>/<rest>.debug; a symbol names the addresses
 * [start, start + size) of a function. An address no loaded object holds,
 * or none of its symbols does, has no name.
 *
 * The doctor's rows on the program file (ProfileCheck.cpp) read its sections
 * here too.
 *
 * Internal to libbench; not installed.
 */

#ifdef __linux__

#include <cxxabi.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vernier {
namespace bench {
namespace frame_names {

/** @brief A function symbol of one object, in the object's own addresses. */
struct Symbol {
  std::uintptr_t start = 0; ///< Its value.
  std::uintptr_t size = 0;  ///< It holds [start, start + size); a size of 0 holds nothing.
  int rank = 0;             ///< 0 for a global binding, 1 for a weak one, 2 for any other.
  std::string name;         ///< As its symbol table spells it.
};

/** @brief True when @p symbol holds @p address. */
inline bool holds(const Symbol& symbol, std::uintptr_t address) {
  return address >= symbol.start && address - symbol.start < symbol.size;
}

/**
 * @brief The symbol of @p symbols that holds @p address: of those that do,
 * the one that starts last, since a function nested in another names its own
 * addresses; of several at that start, the lowest rank, then the shortest
 * name, then the first. nullptr when none holds it.
 */
inline const Symbol* holderOf(const std::vector<Symbol>& symbols, std::uintptr_t address) {
  const Symbol* holder = nullptr;
  for (const Symbol& symbol : symbols) {
    if (!holds(symbol, address)) {
      continue;
    }
    if (holder == nullptr || symbol.start > holder->start ||
        (symbol.start == holder->start &&
         (symbol.rank < holder->rank ||
          (symbol.rank == holder->rank && symbol.name.size() < holder->name.size())))) {
      holder = &symbol;
    }
  }
  return holder;
}

/**
 * @brief @p name demangled, as bpftrace shows a C++ symbol: only a name that
 * starts with "_Z" is one (a C function named "f" is not the type float); any
 * other, or one that does not demangle, as it is.
 */
inline std::string demangled(const std::string& name) {
  if (name.rfind("_Z", 0) != 0) {
    return name;
  }
  int status = 0;
  char* text = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
  std::string shown = (status == 0 && text != nullptr) ? std::string{text} : name;
  std::free(text);
  return shown;
}

/**
 * @brief "<symbol>+<offset>" for @p address, the offset in decimal; empty
 * when no symbol holds it.
 */
inline std::string nameIn(const std::vector<Symbol>& symbols, std::uintptr_t address) {
  const Symbol* holder = holderOf(symbols, address);
  if (holder == nullptr) {
    return {};
  }
  return demangled(holder->name) + "+" + std::to_string(address - holder->start);
}

/* ----------------------------- ELF images ----------------------------- */

/** @brief Bytes [offset, offset + size) of @p bytes; empty when they do not all lie within them. */
inline std::string_view within(std::string_view bytes, std::uint64_t offset, std::uint64_t size) {
  if (offset > bytes.size() || size > bytes.size() - offset) {
    return {};
  }
  return bytes.substr(offset, size);
}

/** @brief Copies a @p T out of @p bytes at @p offset; false when it does not lie within them. */
template <typename T> bool readAt(std::string_view bytes, std::uint64_t offset, T& out) {
  const std::string_view FIELD = within(bytes, offset, sizeof(T));
  if (FIELD.size() != sizeof(T)) {
    return false;
  }
  std::memcpy(&out, FIELD.data(), sizeof(T));
  return true;
}

/**
 * @brief The GNU build id among the ELF notes in @p notes, as lower-case hex;
 * empty when they hold none or are cut. Each note's name and descriptor are
 * padded to 4 bytes. A note segment aligned to 8 can hold the 8-aligned GNU
 * property note before the build id: its descriptor's size is a multiple of
 * 8, so it reads the same.
 */
inline std::string buildIdIn(std::string_view notes) {
  const auto padded = [](std::size_t size) { return (size + 3) / 4 * 4; };
  std::size_t at = 0;
  ElfW(Nhdr) note{};
  while (readAt(notes, at, note)) {
    at += sizeof(note);
    const std::size_t NAME = padded(note.n_namesz);
    const std::size_t DESC = padded(note.n_descsz);
    if (NAME > notes.size() - at || DESC > notes.size() - at - NAME) {
      return {};
    }
    if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
        notes.substr(at, 4) == std::string_view("GNU\0", 4)) {
      static const char* const DIGITS = "0123456789abcdef";
      std::string id;
      for (const char BYTE : notes.substr(at + NAME, note.n_descsz)) {
        id += DIGITS[(static_cast<unsigned char>(BYTE) >> 4U) & 0xFU];
        id += DIGITS[static_cast<unsigned char>(BYTE) & 0xFU];
      }
      return id;
    }
    at += NAME + DESC;
  }
  return {};
}

/** @brief One section of an ELF image; its name and bytes are views into the image. */
struct Section {
  ElfW(Shdr) header;
  std::string_view name;  ///< Empty when the image's section names do not hold it.
  std::string_view bytes; ///< Empty when they do not all lie within the image.
};

/**
 * @brief The sections of @p image, an ELF file's bytes. An image that is not an
 * ELF file of this process's class and byte order, or whose headers do not
 * lie within it, has none.
 */
inline std::vector<Section> sectionsOf(std::string_view image) {
  ElfW(Ehdr) header{};
  if (!readAt(image, 0, header) || std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
      header.e_ident[EI_CLASS] != (sizeof(void*) == 8 ? ELFCLASS64 : ELFCLASS32) ||
      header.e_ident[EI_DATA] !=
          (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ ? ELFDATA2LSB : ELFDATA2MSB) ||
      header.e_shentsize != sizeof(ElfW(Shdr))) {
    return {};
  }
  std::vector<Section> sections(header.e_shnum);
  for (std::size_t i = 0; i < sections.size(); ++i) {
    ElfW(Shdr) & read = sections[i].header;
    if (!readAt(image, header.e_shoff + i * sizeof(ElfW(Shdr)), read)) {
      return {};
    }
    sections[i].bytes = within(image, read.sh_offset, read.sh_size);
  }
  if (header.e_shstrndx < sections.size()) {
    const std::string_view NAMES = sections[header.e_shstrndx].bytes;
    for (Section& section : sections) {
      const std::size_t START = std::min<std::size_t>(section.header.sh_name, NAMES.size());
      section.name = NAMES.substr(START, NAMES.find('\0', START) - START);
    }
  }
  return sections;
}

/**
 * @brief Whether the units of @p info, a .debug_info section's bytes, leave
 * their debug info in .dwo files; nothing when one does not hold the header of
 * its kind or its kind is not known, whatever the others say, or when they do
 * not say. A DWARF 5 unit's type says it. An older unit has no type, but only
 * a split one uses .debug_addr: @p debugAddr, that the image holds one, says
 * it, unless a DWARF 5 unit, split or not, may be the one that uses it.
 */
inline std::optional<bool> splitUnits(std::string_view info, bool debugAddr) {
  constexpr std::uint8_t SKELETON = 4; // DW_UT_skeleton
  // The bytes a header takes after its unit's length: of a DWARF 5 unit of type 1 (compile),
  // 2 (type), 3 (partial) and 4 (skeleton), and of a DWARF 2 to 4 unit.
  constexpr std::array<std::size_t, SKELETON> HEADERS{8, 20, 8, 16};
  constexpr std::size_t OLDER_HEADER = 7;
  bool skeleton = false;
  bool older = false;
  bool newer = false;
  for (std::uint64_t at = 0; at < info.size();) {
    std::uint32_t length = 0;
    std::uint16_t version = 0;
    std::uint8_t type = 0;
    const std::string_view UNIT =
        readAt(info, at, length) ? within(info, at + 4, length) : std::string_view{};
    if (!readAt(UNIT, 0, version) || !readAt(UNIT, 2, type) || version < 2 || version > 5 ||
        (version == 5 && (type < 1 || type > SKELETON)) ||
        UNIT.size() < (version == 5 ? HEADERS[type - 1] : OLDER_HEADER)) {
      return std::nullopt;
    }
    skeleton = skeleton || (version == 5 && type == SKELETON);
    (version == 5 ? newer : older) = true;
    at += 4 + std::uint64_t{length};
  }
  if (skeleton || !older || !debugAddr) {
    return skeleton;
  }
  return newer ? std::nullopt : std::optional<bool>{true};
}

/** @brief What an ELF image holds that names its functions. */
struct ImageSymbols {
  std::string buildId;         ///< Its GNU build id, from its note sections; empty without one.
  std::vector<Symbol> symbols; ///< Its function symbols, from .symtab and .dynsym.
};

/**
 * @brief The function symbols of @p image, an ELF file's bytes, and its build
 * id: every STT_FUNC or STT_GNU_IFUNC symbol of its symbol tables that is
 * defined, sized and named. An image that is not an ELF file of this
 * process's class and byte order, or whose headers do not lie within it,
 * holds none.
 */
inline ImageSymbols imageSymbols(std::string_view image) {
  ImageSymbols read;
  const std::vector<Section> SECTIONS = sectionsOf(image);
  for (const auto& [section, name, bytes] : SECTIONS) {
    if (section.sh_type == SHT_NOTE) {
      const std::string ID = buildIdIn(bytes);
      if (!ID.empty()) {
        read.buildId = ID;
      }
    }
    if ((section.sh_type != SHT_SYMTAB && section.sh_type != SHT_DYNSYM) ||
        section.sh_entsize != sizeof(ElfW(Sym)) || section.sh_link >= SECTIONS.size()) {
      continue;
    }
    const std::string_view NAMES = SECTIONS[section.sh_link].bytes;
    ElfW(Sym) symbol{};
    for (std::uint64_t at = 0; readAt(bytes, at, symbol); at += sizeof(ElfW(Sym))) {
      const unsigned TYPE = symbol.st_info & 0xFU;
      const unsigned BINDING = symbol.st_info >> 4U;
      if ((TYPE != STT_FUNC && TYPE != STT_GNU_IFUNC) || symbol.st_shndx == SHN_UNDEF ||
          symbol.st_size == 0) {
        continue;
      }
      const std::size_t END = NAMES.find('\0', symbol.st_name);
      if (END == std::string_view::npos || END == symbol.st_name) {
        continue;
      }
      read.symbols.push_back({static_cast<std::uintptr_t>(symbol.st_value),
                              static_cast<std::uintptr_t>(symbol.st_size),
                              BINDING == STB_GLOBAL ? 0 : (BINDING == STB_WEAK ? 1 : 2),
                              std::string{NAMES.substr(symbol.st_name, END - symbol.st_name)}});
    }
  }
  return read;
}

/** @brief What @p read makes of the bytes of the file at @p path, mapped for the reading; of no
 * bytes when it cannot be read. */
template <typename Read> auto fromFile(const std::string& path, const Read& read) {
  const int FD = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (FD < 0) {
    return read(std::string_view{});
  }
  struct stat info{};
  std::string_view bytes;
  if (::fstat(FD, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0) {
    const auto SIZE = static_cast<std::size_t>(info.st_size);
    void* const MAPPED = ::mmap(nullptr, SIZE, PROT_READ, MAP_PRIVATE, FD, 0);
    if (MAPPED != MAP_FAILED) {
      bytes = std::string_view(static_cast<const char*>(MAPPED), SIZE);
    }
  }
  ::close(FD);
  auto made = read(bytes);
  if (!bytes.empty()) {
    ::munmap(const_cast<char*>(bytes.data()), bytes.size());
  }
  return made;
}

/** @brief imageSymbols() of the file at @p path; none when it cannot be read. */
inline ImageSymbols fileSymbols(const std::string& path) { return fromFile(path, imageSymbols); }

/* ----------------------------- This process ----------------------------- */

/** @brief One object this process has loaded. */
struct LoadedObject {
  std::string path;      ///< The file it came from; empty when none is known (the vDSO).
  std::uintptr_t bias{}; ///< An address of this process minus it is one of the object's own.
  /// [start, end) of each of its PT_LOAD segments, in this process's addresses.
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> segments;
  /// Its GNU build id as loaded, from its PT_NOTE segments; empty without one.
  std::string buildId;
};

/**
 * @brief The objects this process has loaded now, as the dynamic linker lists
 * them: the program first, from /proc/self/exe, then each shared object from
 * the absolute path it was loaded by.
 */
inline std::vector<LoadedObject> loadedObjects() {
  std::vector<LoadedObject> objects;
  ::dl_iterate_phdr(
      [](dl_phdr_info* info, std::size_t /*size*/, void* data) -> int {
        auto& listed = *static_cast<std::vector<LoadedObject>*>(data);
        LoadedObject object;
        object.bias = static_cast<std::uintptr_t>(info->dlpi_addr);
        const char* const NAME = info->dlpi_name;
        if (listed.empty() && (NAME == nullptr || NAME[0] == '\0')) {
          object.path = "/proc/self/exe";
        } else if (NAME != nullptr && NAME[0] == '/') {
          object.path = NAME;
        }
        for (int i = 0; i < info->dlpi_phnum; ++i) {
          const ElfW(Phdr) & SEGMENT = info->dlpi_phdr[i];
          const std::uintptr_t START = object.bias + static_cast<std::uintptr_t>(SEGMENT.p_vaddr);
          if (SEGMENT.p_type == PT_LOAD) {
            object.segments.emplace_back(START, START + SEGMENT.p_memsz);
          } else if (SEGMENT.p_type == PT_NOTE) {
            const std::string ID =
                buildIdIn(std::string_view(reinterpret_cast<const char*>(START), SEGMENT.p_memsz));
            if (!ID.empty()) {
              object.buildId = ID;
            }
          }
        }
        listed.push_back(std::move(object));
        return 0;
      },
      &objects);
  return objects;
}

/**
 * @brief Names frames of this process from the objects it had loaded when it
 * was made, each object's symbols read the first time a frame lies in it.
 */
class ProcessFrames {
public:
  /**
   * @brief Over @p objects, their debug files under @p debugRoot (a test
   * substitutes both).
   */
  explicit ProcessFrames(std::vector<LoadedObject> objects = loadedObjects(),
                         std::string debugRoot = "/usr/lib/debug")
      : objects_(std::move(objects)), debugRoot_(std::move(debugRoot)) {}

  /**
   * @brief "<symbol>+<offset>" for @p address; empty when no object, or no
   * symbol of it, holds it.
   */
  std::string name(std::uintptr_t address) {
    const auto KNOWN = names_.find(address);
    if (KNOWN != names_.end()) {
      return KNOWN->second;
    }
    std::string found;
    for (std::size_t i = 0; i < objects_.size() && found.empty(); ++i) {
      for (const auto& [START, END] : objects_[i].segments) {
        if (address >= START && address < END) {
          found = nameIn(symbolsOf(i), address - objects_[i].bias);
          break;
        }
      }
    }
    return names_.emplace(address, std::move(found)).first->second;
  }

private:
  /**
   * @brief Object @p i's symbols: its file's, when the file carries the
   * build id the object was loaded with, or neither has one, and its debug
   * file's, when it has a build id and that file carries the same.
   */
  const std::vector<Symbol>& symbolsOf(std::size_t i) {
    const auto KNOWN = symbols_.find(i);
    if (KNOWN != symbols_.end()) {
      return KNOWN->second;
    }
    const LoadedObject& OBJECT = objects_[i];
    std::vector<Symbol> symbols;
    const auto take = [&symbols, &OBJECT](ImageSymbols read) {
      if (read.buildId == OBJECT.buildId) {
        symbols.insert(symbols.end(), std::make_move_iterator(read.symbols.begin()),
                       std::make_move_iterator(read.symbols.end()));
      }
    };
    if (!OBJECT.path.empty()) {
      take(fileSymbols(OBJECT.path));
    }
    if (OBJECT.buildId.size() > 2) {
      take(fileSymbols(debugRoot_ + "/.build-id/" + OBJECT.buildId.substr(0, 2) + "/" +
                       OBJECT.buildId.substr(2) + ".debug"));
    }
    return symbols_.emplace(i, std::move(symbols)).first->second;
  }

  std::vector<LoadedObject> objects_;
  std::string debugRoot_;
  std::map<std::size_t, std::vector<Symbol>> symbols_;
  std::map<std::uintptr_t, std::string> names_; ///< Each address's name, once looked up.
};

/* ----------------------------- The off-CPU dump ----------------------------- */

/** @brief True when @p text is an address as bpftrace prints a frame it found no name for. */
inline bool isAddress(std::string_view text) {
  return text.size() > 2 && text.size() <= 18 && text.substr(0, 2) == "0x" &&
         text.find_first_not_of("0123456789abcdef", 2) == std::string_view::npos;
}

/**
 * @brief @p dump, the off-CPU script's output, with every @offcpu_blocks entry
 * whose frames bpftrace all printed as addresses (the stack of a thread it
 * could no longer look up) given @p name's name for each of them, where it
 * gives one. An entry in which bpftrace named a frame, an address @p name
 * gives no name, and every other line stay as printed, with their
 * indentation and line ends.
 */
inline std::string namedAddressOnlyStacks(const std::string& dump,
                                          const std::function<std::string(std::uintptr_t)>& name) {
  std::vector<std::string_view> lines;
  for (std::size_t at = 0; at < dump.size();) {
    const std::size_t END = dump.find('\n', at);
    const std::size_t NEXT = END == std::string::npos ? dump.size() : END + 1;
    lines.emplace_back(dump.data() + at, NEXT - at);
    at = NEXT;
  }
  const auto content = [](std::string_view line) {
    if (!line.empty() && line.back() == '\n') {
      line.remove_suffix(1);
    }
    return line;
  };
  const auto indent = [&content](std::string_view line) {
    return std::min(content(line).find_first_not_of(' '), content(line).size());
  };
  std::string named;
  named.reserve(dump.size());
  for (std::size_t i = 0; i < lines.size(); ++i) {
    named.append(lines[i]);
    if (content(lines[i]) != "@offcpu_blocks[") {
      continue;
    }
    std::size_t end = i + 1;
    bool addressesOnly = true;
    while (end < lines.size() && content(lines[end]).rfind(", ", 0) != 0) {
      addressesOnly = addressesOnly && isAddress(content(lines[end]).substr(indent(lines[end])));
      ++end;
    }
    for (std::size_t frame = i + 1; frame < end; ++frame) {
      const std::string_view LINE = lines[frame];
      const std::string_view TEXT = content(LINE).substr(indent(LINE));
      const std::string NAME = addressesOnly ? name(static_cast<std::uintptr_t>(std::stoull(
                                                   std::string{TEXT.substr(2)}, nullptr, 16)))
                                             : std::string{};
      if (NAME.empty()) {
        named.append(LINE);
      } else {
        named.append(LINE.substr(0, indent(LINE)));
        named.append(NAME);
        named.append(LINE.substr(content(LINE).size()));
      }
    }
    i = end - 1;
  }
  return named;
}

} // namespace frame_names
} // namespace bench
} // namespace vernier

#endif // __linux__

#endif // VERNIER_FRAMENAMES_HPP
