/**
 * @file check.hpp
 * @author Aska Lyn
 * @brief Runtime invariant assertion utilities built on utils/log.hpp
 */
#pragma once

#include <cmath>

#include "utils/log.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define SIM_LIKELY(x) __builtin_expect(!!(x), 1)
#define SIM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define SIM_LIKELY(x) (x)
#define SIM_UNLIKELY(x) (x)
#endif

#define CHECK(condition)                                                       \
  SIM_LIKELY(condition)                                                        \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #condition " "

#define CHECK_EQ(val1, val2)                                                   \
  SIM_LIKELY((val1) == (val2))                                                 \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " == " #val2 " (" << (val1) << " vs "  \
              << (val2) << ") "

#define CHECK_NE(val1, val2)                                                   \
  SIM_LIKELY((val1) != (val2))                                                 \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " != " #val2 " (" << (val1) << " vs "  \
              << (val2) << ") "

#define CHECK_LT(val1, val2)                                                   \
  SIM_LIKELY((val1) < (val2))                                                  \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " < " #val2 " (" << (val1) << " vs "   \
              << (val2) << ") "

#define CHECK_LE(val1, val2)                                                   \
  SIM_LIKELY((val1) <= (val2))                                                 \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " <= " #val2 " (" << (val1) << " vs "  \
              << (val2) << ") "

#define CHECK_GE(val1, val2)                                                   \
  SIM_LIKELY((val1) >= (val2))                                                 \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " >= " #val2 " (" << (val1) << " vs "  \
              << (val2) << ") "

#define CHECK_GT(val1, val2)                                                   \
  SIM_LIKELY((val1) > (val2))                                                  \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: " #val1 " > " #val2 " (" << (val1) << " vs "   \
              << (val2) << ") "

#define CHECK_FINITE(val)                                                      \
  SIM_LIKELY(std::isfinite(val))                                               \
  ? static_cast<void>(0)                                                       \
  : ::sim::utils::message_voidify() &                                          \
          ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,  \
                                    __LINE__)                                  \
                  .stream()                                                    \
              << "Check failed: isfinite(" #val ") (value=" << (val) << ") "
