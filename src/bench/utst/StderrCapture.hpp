#ifndef VERNIER_STDERRCAPTURE_HPP
#define VERNIER_STDERRCAPTURE_HPP
/**
 * @file StderrCapture.hpp
 * @brief Test helper: capture what the code under test writes to stderr.
 *
 * Works at the file-descriptor level, so it sees std::fprintf(stderr, ...)
 * from any translation unit, including the shared library under test.
 */

#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

#include <string>

namespace vernier {
namespace bench {
namespace test {

/* ----------------------------- StderrCapture ----------------------------- */

/**
 * @brief Redirects the process's stderr to a temp file until text() is read.
 *
 * The file and the copy of the real stderr it restores close on exec: a
 * program the code under test starts writes its stderr into the capture, and
 * holds neither. A capture that cannot be set up fails the test, so that
 * "nothing was printed" cannot pass on a capture that saw nothing.
 */
class StderrCapture {
public:
  StderrCapture() : file_(std::tmpfile()) {
    if (file_ == nullptr) {
      ADD_FAILURE() << "StderrCapture: no file to capture stderr in: " << std::strerror(errno);
      return;
    }
    const int CAPTURE = ::fileno(file_);
    const int FLAGS = ::fcntl(CAPTURE, F_GETFD);
    if (FLAGS == -1 || ::fcntl(CAPTURE, F_SETFD, FLAGS | FD_CLOEXEC) == -1) {
      ADD_FAILURE() << "StderrCapture: its file stays open across exec: " << std::strerror(errno);
      return;
    }
    std::fflush(stderr);
    saved_ = ::fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 0);
    if (saved_ < 0) {
      ADD_FAILURE() << "StderrCapture: stderr could not be kept: " << std::strerror(errno);
      return;
    }
    if (::dup2(CAPTURE, STDERR_FILENO) < 0) {
      ADD_FAILURE() << "StderrCapture: stderr could not be redirected: " << std::strerror(errno);
      ::close(saved_);
      saved_ = -1;
    }
  }

  ~StderrCapture() {
    restore();
    if (file_ != nullptr) {
      std::fclose(file_);
    }
  }

  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;

  /** @brief Stop capturing and return everything written so far. */
  std::string text() {
    restore();
    std::string out;
    if (file_ == nullptr) {
      return out;
    }
    std::rewind(file_);
    char buf[256];
    std::size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), file_)) > 0) {
      out.append(buf, got);
    }
    return out;
  }

private:
  void restore() {
    if (saved_ >= 0) {
      std::fflush(stderr);
      ::dup2(saved_, STDERR_FILENO);
      ::close(saved_);
      saved_ = -1;
    }
  }

  std::FILE* file_;
  int saved_ = -1;
};

} // namespace test
} // namespace bench
} // namespace vernier

#endif // VERNIER_STDERRCAPTURE_HPP
