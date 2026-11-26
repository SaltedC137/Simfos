/**
 * @file check.hpp
 * @author Aska Lyn
 * @brief Single-evaluation runtime invariant assertion utilities
 */
#pragma once

#include <cmath>
#include <sstream>
#include <string>

#include "utils/log.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define SIM_LIKELY(x) __builtin_expect(!!(x), 1)
#define SIM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define SIM_LIKELY(x) (x)
#define SIM_UNLIKELY(x) (x)
#endif

namespace sim::utils::detail {

struct check_result {
  bool ok = true;
  std::string msg;
};

template <typename t1, typename t2, typename pred_t>
inline check_result eval_binary_check(const t1 &v1, const t2 &v2,
                                      const char *expr1, const char *op,
                                      const char *expr2, pred_t pred) {
  if (SIM_LIKELY(pred(v1, v2))) {
    return {true, {}};
  }
  std::ostringstream oss;
  oss << "Check failed: " << expr1 << " " << op << " " << expr2 << " (" << v1
      << " vs " << v2 << ") ";
  return {false, oss.str()};
}

template <typename t>
inline check_result eval_finite_check(const t &v, const char *expr) {
  if (SIM_LIKELY(std::isfinite(v))) {
    return {true, {}};
  }
  std::ostringstream oss;
  oss << "Check failed: std::isfinite(" << expr << ") (got " << v << ") ";
  return {false, oss.str()};
}

} // namespace sim::utils::detail

// NOLINTBEGIN(bugprone-macro-parentheses)
#define SIM_CHECK(condition)                                                   \
  SIM_LIKELY(static_cast<bool>(condition))                                     \
      ? static_cast<void>(0)                                                   \
      : ::sim::utils::message_voidify() &                                      \
            ::sim::utils::log_message(::sim::utils::log_level::fatal,          \
                                      __FILE__, __LINE__)                      \
                    .stream()                                                  \
                << "Check failed: " #condition " "

#ifndef CHECK
#define CHECK(condition) SIM_CHECK(condition)
#endif

#define SIM_CHECK_BINARY_IMPL(val1, val2, op_str, pred)                        \
  for (auto sim_chk_res_ = ::sim::utils::detail::eval_binary_check(            \
           (val1), (val2), #val1, op_str, #val2, pred);                        \
       SIM_UNLIKELY(!sim_chk_res_.ok); sim_chk_res_.ok = true)                 \
  ::sim::utils::message_voidify() &                                            \
      ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,      \
                                __LINE__)                                      \
              .stream()                                                        \
          << sim_chk_res_.msg

#define CHECK_EQ(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(                                                       \
      val1, val2, "==", [](const auto &a, const auto &b) { return a == b; })
#define CHECK_NE(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(                                                       \
      val1, val2, "!=", [](const auto &a, const auto &b) { return a != b; })
#define CHECK_LT(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(val1, val2, "<",                                       \
                        [](const auto &a, const auto &b) { return a < b; })
#define CHECK_LE(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(                                                       \
      val1, val2, "<=", [](const auto &a, const auto &b) { return a <= b; })
#define CHECK_GT(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(val1, val2, ">",                                       \
                        [](const auto &a, const auto &b) { return a > b; })
#define CHECK_GE(val1, val2)                                                   \
  SIM_CHECK_BINARY_IMPL(                                                       \
      val1, val2, ">=", [](const auto &a, const auto &b) { return a >= b; })

#define CHECK_FINITE(val)                                                      \
  for (auto sim_chk_res_ =                                                     \
           ::sim::utils::detail::eval_finite_check((val), #val);               \
       SIM_UNLIKELY(!sim_chk_res_.ok); sim_chk_res_.ok = true)                 \
  ::sim::utils::message_voidify() &                                            \
      ::sim::utils::log_message(::sim::utils::log_level::fatal, __FILE__,      \
                                __LINE__)                                      \
              .stream()                                                        \
          << sim_chk_res_.msg

#ifdef NDEBUG
#define DCHECK(condition)                                                      \
  while (false)                                                                \
  ::sim::utils::message_voidify() &                                            \
      ::sim::utils::log_message(::sim::utils::log_level::debug, __FILE__,      \
                                __LINE__)                                      \
          .stream()
#define DCHECK_EQ(a, b) DCHECK((a) == (b))
#define DCHECK_GT(a, b) DCHECK((a) > (b))
#define DCHECK_FINITE(v) DCHECK(std::isfinite(v))
#else
#define DCHECK(condition) CHECK(condition)
#define DCHECK_EQ(a, b) CHECK_EQ(a, b)
#define DCHECK_GT(a, b) CHECK_GT(a, b)
#define DCHECK_FINITE(v) CHECK_FINITE(v)
#endif
// NOLINTEND(bugprone-macro-parentheses)
