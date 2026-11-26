/**
 * @file log.hpp
 * @author Aska Lyn
 * @brief Thread-safe stderr logging utilities for OLED Simulator (sim::utils)
 */
#pragma once

#include <cstdint>
#include <iostream>
#include <sstream>

namespace sim::utils {

enum class log_level : std::uint8_t {
  debug   = 0,
  info    = 1,
  warning = 2,
  error   = 3,
  fatal   = 4,
  silent  = 5
};

void set_log_level(log_level level) noexcept;
log_level get_log_level() noexcept;

class log_message {
public:
  log_message(log_level level, const char *file, int line);
  ~log_message() noexcept;

  log_message(const log_message &)            = delete;
  log_message &operator=(const log_message &) = delete;

  std::ostream &stream() noexcept { return stream_; }

private:
  log_level level_;
  std::ostringstream stream_;
};

class message_voidify {
public:
  message_voidify() = default;
  void operator&(std::ostream & /*unused*/) const noexcept {}
};

inline constexpr log_level log_debug   = log_level::debug;
inline constexpr log_level log_info    = log_level::info;
inline constexpr log_level log_warning = log_level::warning;
inline constexpr log_level log_error   = log_level::error;
inline constexpr log_level log_fatal   = log_level::fatal;

} // namespace sim::utils

#define SIM_LOG_LEVEL_DEBUG ::sim::utils::log_level::debug
#define SIM_LOG_LEVEL_INFO ::sim::utils::log_level::info
#define SIM_LOG_LEVEL_WARNING ::sim::utils::log_level::warning
#define SIM_LOG_LEVEL_ERROR ::sim::utils::log_level::error
#define SIM_LOG_LEVEL_FATAL ::sim::utils::log_level::fatal

// NOLINTBEGIN(bugprone-macro-parentheses)
// FATAL logs are never suppressed even when log_level::silent is active.
#define LOG(level)                                                             \
  ((SIM_LOG_LEVEL_##level != ::sim::utils::log_level::fatal) &&                \
   (SIM_LOG_LEVEL_##level < ::sim::utils::get_log_level()))                    \
      ? static_cast<void>(0)                                                   \
      : ::sim::utils::message_voidify() &                                      \
            ::sim::utils::log_message(SIM_LOG_LEVEL_##level, __FILE__,         \
                                      __LINE__)                                \
                .stream()

#define LOG_IF(level, condition)                                               \
  (!(condition)) ? static_cast<void>(0)                                        \
  : ((SIM_LOG_LEVEL_##level != ::sim::utils::log_level::fatal) &&              \
     (SIM_LOG_LEVEL_##level < ::sim::utils::get_log_level()))                  \
      ? static_cast<void>(0)                                                   \
      : ::sim::utils::message_voidify() &                                      \
            ::sim::utils::log_message(SIM_LOG_LEVEL_##level, __FILE__,         \
                                      __LINE__)                                \
                .stream()
// NOLINTEND(bugprone-macro-parentheses)
