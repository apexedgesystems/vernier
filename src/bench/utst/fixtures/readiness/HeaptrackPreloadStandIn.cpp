/**
 * @file HeaptrackPreloadStandIn.cpp
 * @brief A stand-in for heaptrack's preload library, for the fixture runs of
 * heaptrack's collection path.
 *
 * Built for the tests only, never installed. The heaptrack backend learns that
 * heaptrack runs the process from the process's memory map, where heaptrack's
 * preload library is mapped by its file name, libheaptrack_preload.so. The
 * build gives this library that name; preloaded into a fixture, it is that
 * evidence and nothing else: it interposes nothing and records nothing.
 */

/// The library's one symbol, so the object is not empty.
extern "C" int vernierHeaptrackPreloadStandIn() { return 0; }
