#!/bin/sh
# Fake gperftools analyzer (installed as google-pprof or pprof) for the
# readiness tests. Records the path it was run as and its arguments in
# FAKE_LOG, then acts on FAKE_PPROF_MODE:
#   ok               prints 30 numbered report lines on stdout and a note on stderr
#   empty            prints only the note, as google-pprof does for a profile
#                    without samples
#   fail             every invocation, --help included, prints an error and exits 1
#   fail-on-profile  --help works; reading a profile fails as in mode fail
#   every-sample     prints google-pprof 2.0's report of demo 03's JoinV0 case
#                    (the checkout's path as /work/vernier): with --cum, the 21
#                    rows at the profile's total of 108 samples, the frames every
#                    sample holds, then 16 rows below it, joinV0's first;
#                    without, its first 12 rows by self time
#   measured-12-of-12  a report of 12 samples, all in measuredWork, called
#                    through main and harness, which hold no samples of
#                    their own
#   measured-11-of-12  the same with 11 samples in measuredWork and one in
#                    another, its sibling

PATH=/usr/bin:/bin
export PATH
if [ -n "${FAKE_LOG:-}" ]; then
  printf 'pprof %s %s\n' "$0" "$*" >>"$FAKE_LOG"
fi
mode=${FAKE_PPROF_MODE:-ok}
if [ "$mode" = "fail-on-profile" ]; then
  if [ "${1:-}" = "--help" ]; then
    echo "usage: pprof [options] <program> <profile>"
    exit 0
  fi
  mode=fail
fi
if [ "$mode" = "fail" ]; then
  echo "fake pprof: cannot read profile" >&2
  exit 1
fi
echo "fake pprof: using local file" >&2
if [ "$mode" = "empty" ]; then
  exit 0
fi
if [ "$mode" = "every-sample" ]; then
  case " $* " in
  *" --cum "*)
    cat <<'EOF'
Total: 108 samples
       0   0.0%   0.0%      108 100.0% GperfProfiler_JoinV0_Test::TestBody /work/vernier/src/bench/demo/cpu/03_GperfProfiler_Demo.cpp:56
       0   0.0%   0.0%      108 100.0% GperfProfiler_JoinV0_Test::TestBody::$_1::operator /work/vernier/src/bench/demo/cpu/03_GperfProfiler_Demo.cpp:56
       0   0.0%   0.0%      108 100.0% RUN_ALL_TESTS /opt/vernier-deps/googletest/googletest/include/gtest/gtest.h:2334
       0   0.0%   0.0%      108 100.0% __libc_start_call_main ./csu/../sysdeps/x86/libc-start.c:58
       0   0.0%   0.0%      108 100.0% __libc_start_main_impl ./csu/../csu/libc-start.c:360
       0   0.0%   0.0%      108 100.0% _start ??:0
       0   0.0%   0.0%      108 100.0% main /work/vernier/src/bench/demo/cpu/03_GperfProfiler_Demo.cpp:71
       0   0.0%   0.0%      108 100.0% std::_Function_handler::_M_invoke /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/std_function.h:290
       0   0.0%   0.0%      108 100.0% std::__invoke_impl /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/invoke.h:61
       0   0.0%   0.0%      108 100.0% std::__invoke_r /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/invoke.h:111
       0   0.0%   0.0%      108 100.0% std::function::operator /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/std_function.h:591
       0   0.0%   0.0%      108 100.0% testing::Test::Run /opt/vernier-deps/googletest/googletest/src/gtest.cc:2728
       0   0.0%   0.0%      108 100.0% testing::TestInfo::Run /opt/vernier-deps/googletest/googletest/src/gtest.cc:2874
       0   0.0%   0.0%      108 100.0% testing::TestSuite::Run /opt/vernier-deps/googletest/googletest/src/gtest.cc:3052
       0   0.0%   0.0%      108 100.0% testing::UnitTest::Run /opt/vernier-deps/googletest/googletest/src/gtest.cc:5583
       0   0.0%   0.0%      108 100.0% testing::internal::HandleExceptionsInMethodIfSupported /opt/vernier-deps/googletest/googletest/src/gtest.cc:2689
       0   0.0%   0.0%      108 100.0% testing::internal::HandleSehExceptionsInMethodIfSupported /opt/vernier-deps/googletest/googletest/src/gtest.cc:2653
       0   0.0%   0.0%      108 100.0% testing::internal::UnitTestImpl::RunAllTests /opt/vernier-deps/googletest/googletest/src/gtest.cc:6004
       0   0.0%   0.0%      108 100.0% vernier::bench::PerfCase::measured /work/vernier/src/bench/inc/PerfHarness.hpp:947
       0   0.0%   0.0%      108 100.0% vernier::bench::PerfCase::throughputLoop /work/vernier/src/bench/inc/PerfHarness.hpp:1036
       0   0.0%   0.0%      108 100.0% vernier::bench::PerfCase::throughputLoop::{lambda#1}::operator /work/vernier/src/bench/inc/PerfHarness.hpp:1032
       0   0.0%   0.0%      106  98.1% vernier::bench::demo::joinV0 /work/vernier/src/bench/demo/examples/join/src/Join.cpp:25
       0   0.0%   0.0%       50  46.3% std::operator+ /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:3697
       3   2.8%   2.8%       42  38.9% std::__cxx11::basic_string::append /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:1488
       0   0.0%   2.8%       34  31.5% std::operator+ /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:3557
       0   0.0%   2.8%       32  29.6% std::__cxx11::basic_string::_M_replace_aux /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.tcc:468
       1   0.9%   3.7%       19  17.6% std::__cxx11::basic_string::_M_create /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.tcc:159
       0   0.0%   3.7%       19  17.6% std::__cxx11::basic_string::_S_copy /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:430
       0   0.0%   3.7%       19  17.6% std::char_traits::copy /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/char_traits.h:435
      17  15.7%  19.4%       17  15.7% __memcpy_avx_unaligned_erms ./string/../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:660
       2   1.9%  21.3%       15  13.9% operator new@@GLIBCXX_3.4 ??:0
       0   0.0%  21.3%       15  13.9% std::__cxx11::basic_string::_S_allocate /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/allocator.h:198
       0   0.0%  21.3%       15  13.9% std::__new_allocator::allocate /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/new_allocator.h:151
       0   0.0%  21.3%       14  13.0% std::__cxx11::basic_string::_M_mutate /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.tcc:332
       1   0.9%  22.2%       13  12.0% std::__cxx11::basic_string::_M_mutate /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.tcc:335
       0   0.0%  22.2%       13  12.0% std::__cxx11::basic_string::append /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:1459
       0   0.0%  22.2%       13  12.0% std::__str_concat /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:3537
EOF
    ;;
  *)
    cat <<'EOF'
Total: 108 samples
      17  15.7%  15.7%       17  15.7% __memcpy_avx_unaligned_erms ./string/../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:660
       7   6.5%  22.2%        7   6.5% std::__cxx11::basic_string::_M_data /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:223
       4   3.7%  25.9%        4   3.7% std::__cxx11::basic_string::_M_data /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:213
       3   2.8%  28.7%        4   3.7% std::__cxx11::basic_string::_M_check_length /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:399
       3   2.8%  31.5%        3   2.8% std::__cxx11::basic_string::_M_get_allocator /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:337
       3   2.8%  34.3%       42  38.9% std::__cxx11::basic_string::append /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:1488
       2   1.9%  36.1%        2   1.9% __gnu_cxx::__normal_iterator::base /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/stl_iterator.h:1163
       2   1.9%  38.0%        2   1.9% _int_free_maybe_consolidate ./malloc/./malloc/malloc.c:4798
       2   1.9%  39.8%        2   1.9% _int_malloc ./malloc/./malloc/malloc.c:4073
       2   1.9%  41.7%        2   1.9% _int_malloc ./malloc/./malloc/malloc.c:4263
       2   1.9%  43.5%       15  13.9% operator new@@GLIBCXX_3.4 ??:0
       2   1.9%  45.4%        2   1.9% std::__cxx11::basic_string::_M_capacity /usr/lib/gcc/x86_64-linux-gnu/13/../../../../include/c++/13/bits/basic_string.h:250
EOF
    ;;
  esac
  exit 0
fi
if [ "$mode" = "measured-12-of-12" ]; then
  cat <<'EOF'
Total: 12 samples
      12 100.0% 100.0%       12 100.0% measuredWork /work/app.cpp:42
       0   0.0% 100.0%       12 100.0% harness /work/app.cpp:60
       0   0.0% 100.0%       12 100.0% main /work/app.cpp:70
EOF
  exit 0
fi
if [ "$mode" = "measured-11-of-12" ]; then
  case " $* " in
  *" --cum "*)
    cat <<'EOF'
Total: 12 samples
       0   0.0%   0.0%       12 100.0% harness /work/app.cpp:60
       0   0.0%   0.0%       12 100.0% main /work/app.cpp:70
      11  91.7%  91.7%       11  91.7% measuredWork /work/app.cpp:42
       1   8.3% 100.0%        1   8.3% another /work/app.cpp:50
EOF
    ;;
  *)
    cat <<'EOF'
Total: 12 samples
      11  91.7%  91.7%       11  91.7% measuredWork /work/app.cpp:42
       1   8.3% 100.0%        1   8.3% another /work/app.cpp:50
       0   0.0% 100.0%       12 100.0% harness /work/app.cpp:60
       0   0.0% 100.0%       12 100.0% main /work/app.cpp:70
EOF
    ;;
  esac
  exit 0
fi
i=1
while [ "$i" -le 30 ]; do
  echo "fake pprof line $i"
  i=$((i + 1))
done
