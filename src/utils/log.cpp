#include "utils/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace sim::utils {
namespace {

std::atomic<log_level> g_min_level{log_level::warning};
std::mutex g_log_mutex;

bool stderr_supports_color() noexcept {
  static const bool enabled = []() noexcept {
    if (std::getenv("NO_COLOR") != nullptr) {
      return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    return ::isatty(::fileno(stderr)) != 0;
#else
    return false;
#endif
  }();
  return enabled;
}

const char *level_to_string(log_level level) noexcept {
  switch (level) {
  case log_level::debug:
    return "DEBUG";
  case log_level::info:
    return "INFO ";
  case log_level::warning:
    return "WARN ";
  case log_level::error:
    return "ERROR";
  case log_level::fatal:
    return "FATAL";
  case log_level::silent:
    return "SILNT";
  }
  return "UNKWN";
}

const char *level_to_color(log_level level) noexcept {
  if (!stderr_supports_color()) {
    return "";
  }
  switch (level) {
  case log_level::debug:
    return "\033[36m";
  case log_level::info:
    return "\033[32m";
  case log_level::warning:
    return "\033[33m";
  case log_level::error:
    return "\033[31m";
  case log_level::fatal:
    return "\033[1;31m";
  case log_level::silent:
    return "";
  }
  return "";
}

const char *extract_filename(const char *path) noexcept {
  if (path == nullptr) {
    return "";
  }
  const char *slash = std::strrchr(path, '/');
  if (slash != nullptr) {
    return slash + 1;
  }
  const char *backslash = std::strrchr(path, '\\');
  return (backslash != nullptr) ? (backslash + 1) : path;
}

} // namespace

void set_log_level(log_level level) noexcept {
  g_min_level.store(level, std::memory_order_relaxed);
}

log_level get_log_level() noexcept {
  return g_min_level.load(std::memory_order_relaxed);
}

log_message::log_message(log_level level, const char *file, int line)
    : level_(level) {
  const auto now      = std::chrono::system_clock::now();
  const auto now_time = std::chrono::system_clock::to_time_t(now);
  const auto now_ms   = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now.time_since_epoch()) %
                      1000;

  std::tm local_tm{};
#if defined(_WIN32)
  localtime_s(&local_tm, &now_time);
#else
  localtime_r(&now_time, &local_tm);
#endif

  const char *reset = stderr_supports_color() ? "\033[0m" : "";
  stream_ << level_to_color(level) << "["
          << std::put_time(&local_tm, "%H:%M:%S") << "." << std::setfill('0')
          << std::setw(3) << now_ms.count() << "]"
          << "[" << level_to_string(level) << "]"
          << "[T" << std::this_thread::get_id() << "]"
          << "[" << extract_filename(file) << ":" << line << "] " << reset;
}

log_message::~log_message() noexcept {
  try {
    stream_ << '\n';
    const std::string output = stream_.str();
    {
      const std::scoped_lock lock(g_log_mutex);
      std::cerr << output << std::flush;
    }
  } catch (...) { // NOLINT(bugprone-empty-catch)
    // Never propagate exceptions out of a destructor.
  }
  if (level_ == log_level::fatal) {
    std::abort();
  }
}

} // namespace sim::utils
