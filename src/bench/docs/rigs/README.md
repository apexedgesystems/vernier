# Reference Rigs

**Location:** `src/bench/docs/rigs/`
**Platform:** Linux (aarch64 boards)

A reference rig is a named machine, set up a stated way, on which a demo
walkthrough's commands were run and its output captured. Every walkthrough
names its rig and links here instead of repeating the setup.

---

## Table of Contents

1. [Why Rigs](#1-why-rigs)
2. [The Rigs](#2-the-rigs)
3. [What Reproduces and What Does Not](#3-what-reproduces-and-what-does-not)
4. [Verify Your Rig](#4-verify-your-rig)
5. [Using Another Machine](#5-using-another-machine)

---

## 1. Why Rigs

A benchmark number means nothing without the machine, the build type and
the conditions it came from. "About 5x faster" cannot be checked. "4.0x on
a Raspberry Pi 4, Release build, governor pinned, one pinned core, over ten
runs" can.

Each rig document states the hardware, the operating system and tool
versions, the one-time setup, the build command, and the conditions a
measurement runs under. If you own the same board and follow the rig
document, the walkthrough's commands should give you the same findings, with
measured values that move from run to run as
[section 3](#3-what-reproduces-and-what-does-not) describes.

## 2. The Rigs

| Rig                                  | Document                           | Used by          |
| ------------------------------------ | ---------------------------------- | ---------------- |
| Raspberry Pi 4 Model B               | [RIG_PI4.md](RIG_PI4.md)           | CPU walkthroughs |
| NVIDIA Jetson AGX Thor Developer Kit | [RIG_THOR_AGX.md](RIG_THOR_AGX.md) | GPU walkthroughs |

Two walkthroughs fall outside the two rigs, and each says so at its top:
RAPL needs an Intel CPU, and rocprof an AMD GPU. The jemalloc walkthrough
runs on the Raspberry Pi 4 with a jemalloc built with profiling, which
neither rig's distribution provides: the rig document's one-time setup
builds one.

## 3. What Reproduces and What Does Not

On the same rig, under the settings the walkthrough states, expect:

- **Ratios** between the slow and fast variants to land near the
  walkthrough's.
- **The profiler's finding** to match: the same hot function, the same
  allocation count, the same kernel launch shape.
- **Absolute times** to move between runs by more than either run's CV shows:
  a CV is the spread of one run's repeats, not of runs. In
  [walkthrough 01](../../demo/docs/01_BASIC_WORKFLOW.md#what-should-reproduce)
  `JoinV1` read 18.7 to 20.7 us over thirteen runs of unchanged code, each
  with a CV of 2.6% or less, and some tests move between bands: in
  [walkthrough 13](../../demo/docs/13_NVTX_ANNOTATION.md#what-should-reproduce)
  `G1`'s four slow-band captures under `nsys` read 36% to 44% more than its
  fast-band one.

Each walkthrough states its settings in its steps; its What Should Reproduce
section gives what its runs read, with the range over several runs and the
bands where it has them, and its If It Does Not Match section what moves a
reading. Compare a run with those, under the same settings, not with one
captured number: a time close to the page's does not on its own show that a
result is right.

On a different machine, expect the ratios and the findings to hold in
direction and rough size, and the absolute times to differ. Each
walkthrough states which of its numbers depend on the rig, for example
host-to-device transfer times on a board where the CPU and GPU share
memory.

## 4. Verify Your Rig

Each rig document ends with a `bench doctor` command and its expected
output. The doctor probes every profiler backend on the machine in front
of you and prints what is missing and the command that fixes it.

Treat a matching doctor output as a prerequisite, not a guarantee. The
doctor checks backend-specific prerequisites, such as tool availability
and permissions, and starts most of the tools once to see that they run;
it does not check that the tool can see what a walkthrough needs it to
see. Where it cannot tell, the
row says so: the GPU tools' rows are `[WARN]` and `unverified`, because
whether nsys, ncu or compute-sanitizer captures a benchmark's GPU work is
not something the doctor can check before the run. Each rig document lists
such limits under its rig-specific behavior.

## 5. Using Another Machine

Nothing in Vernier requires a rig. To run a walkthrough elsewhere:

1. Build Release (the walkthroughs assume it; optimization-dependent
   effects do not appear in a Debug build).
2. Run `bench doctor <test-binary>` and fix what the walkthrough's
   profiler needs.
3. Hold the machine still: pin the test to one core with `taskset`, fix
   the CPU frequency if the platform lets you, and keep other work off the
   machine.
4. Read the result's CV before its median; it is the spread of that run's
   repeats. A comparison only means something when the difference is far
   larger than the spread between runs of the same code, which one run's CV
   does not show.
