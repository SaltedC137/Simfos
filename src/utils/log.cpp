/**
 * @file log.cpp
 * @author Aska Lyn
 * @brief Thread-safe colored logger implementation (namespace sim::utils)
 */
#include "utils/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <mutex>

namespace sim::utils {
namespace {

constexpr const char *color_reset   = "\033[0m";
constexpr const char *color_debug   = "\033[36m";
constexpr const char *color_info    = "\033[32m";
constexpr const char *color_warning = "\033[33m";
constexpr const char *color_error   = "\033[31m";
constexpr const char *color_fatal   = "\033[1;31m";

std::atomic<std::uint8_t> g_system_log_level{
    static_cast<std::uint8_t>(log_level::warning)};

std::tm safe_localtime(std::time_t t) noexcept {
  std::tm result{};
#if defined(_WIN32)
  localtime_s(&result, &t);
#else
  localtime_r(&t, &result);
#endif
  return result;
}

} // namespace

void set_log_level(log_level level) noexcept {
  g_system_log_level.store(static_cast<std::uint8_t>(level),
                           std::memory_order_relaxed);
}

log_level get_log_level() noexcept {
  return static_cast<log_level>(
      g_system_log_level.load(std::memory_order_relaxed));
}

log_message::log_message(log_level level, const char *file, int line)
    : level_(level) {
  const auto now        = std::chrono::system_clock::now();
  const auto time_t_now = std::chrono::system_clock::to_time_t(now);
  const std::tm tm_now  = safe_localtime(time_t_now);

  const char *level_str = "UNKNOWN";
  const char *color_str = color_reset;

  switch (level) {
  case log_level::debug:
    level_str = "DEBUG";
    color_str = color_debug;
    break;
  case log_level::info:
    level_str = "INFO";
    color_str = color_info;
    break;
  case log_level::warning:
    level_str = "WARN";
    color_str = color_warning;
    break;
  case log_level::error:
    level_str = "ERROR";
    color_str = color_error;
    break;
  case log_level::fatal:
    level_str = "FATAL";
    color_str = color_fatal;
    break;
  case log_level::silent:
    break;
  }

  stream_ << color_str << "[" << level_str << "] "
          << std::put_time(&tm_now, "%Y-%m-%d %H:%M:%S") << " [" << file << ":"
          << line << "] ";
}

log_message::~log_message() {
  static std::mutex log_mutex;
  {
    std::lock_guard<std::mutex> lock(log_mutex);
    if (level_ == log_level::fatal || level_ == log_level::error ||
        level_ == log_level::warning) {
      std::cerr << stream_.str() << color_reset << '\n';
    } else {
      std::cout << stream_.str() << color_reset << '\n';
    }
  }

  if (level_ == log_level::fatal) {
    std::abort();
  }
}

} // namespace sim::utils
