/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/kernel/dtype_group.h>
#include <executorch/runtime/kernel/kernel_includes.h>

#include <cstddef>
#include <utility>

namespace executorch {
namespace runtime {

namespace internal {

inline void fail_dtype(
    ::executorch::aten::ScalarType t,
    KernelRuntimeContext& ctx,
    const char* name,
    Error error) {
  ctx.fail(error);
  if (error == Error::NotSupported) {
    ET_LOG(Error, "dtype %s not selected for operator %s", toString(t), name);
  } else {
    ET_LOG(Error, "Unhandled dtype %s for %s", toString(t), name);
  }
}

template <
    ::executorch::aten::ScalarType S,
    DtypeMask Kept,
    typename Source,
    typename Fn>
ET_INLINE bool dispatch_if_kept(
    ::executorch::aten::ScalarType t,
    const Fn& fn) {
  if constexpr ((Kept & dtype_bit(S)) != 0) {
    if (t == S) {
      ET_INLINE_CALL fn(DtypeTag<S, Source>{});
      return true;
    }
  }
  return false;
}

template <DtypeMask Kept, typename Source, typename Fn, size_t... I>
ET_INLINE bool dispatch_kept(
    ::executorch::aten::ScalarType t,
    const Fn& fn,
    std::index_sequence<I...>) {
  return (
      dispatch_if_kept<
          static_cast<::executorch::aten::ScalarType>(I),
          Kept,
          Source>(t, fn) ||
      ...);
}

} // namespace internal

/// The dtypes dispatch_dtype has a case for.
constexpr DtypeMask kDispatchableDtypes =
    kRealHBBF16DtypeGroup.kMask | kComplexHDtypeGroup.kMask;

/**
 * Calls fn(DtypeTag<t, Source>{}), instantiating fn only for the dtypes in
 * Group & Selected. Always inlined: with nothing pruned it is a switch over
 * Group, and otherwise a compare chain over the kept dtypes. A dtype in Group
 * that dtype selective build pruned fails ctx with NotSupported; a dtype
 * outside Group fails ctx with InvalidArgument. fn is a generic lambda, so
 * types derived from the tag are dependent and may need typename or template.
 */
template <
    DtypeMask Group,
    DtypeMask Selected,
    typename Source = void,
    typename Fn>
ET_INLINE void dispatch_dtype(
    ::executorch::aten::ScalarType t,
    KernelRuntimeContext& ctx,
    const char* name,
    const Fn& fn) {
  using ::executorch::aten::ScalarType;
  static_assert(
      (Group & ~kDispatchableDtypes) == 0,
      "dispatch_dtype has no case for a dtype in Group");
  constexpr DtypeMask kKept = Group & Selected;
  if constexpr (kKept == Group) {
    switch (t) {
      case ScalarType::Byte:
        if (internal::dispatch_if_kept<ScalarType::Byte, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Char:
        if (internal::dispatch_if_kept<ScalarType::Char, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Short:
        if (internal::dispatch_if_kept<ScalarType::Short, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Int:
        if (internal::dispatch_if_kept<ScalarType::Int, Group, Source>(t, fn)) {
          return;
        }
        break;
      case ScalarType::Long:
        if (internal::dispatch_if_kept<ScalarType::Long, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Half:
        if (internal::dispatch_if_kept<ScalarType::Half, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Float:
        if (internal::dispatch_if_kept<ScalarType::Float, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::Double:
        if (internal::dispatch_if_kept<ScalarType::Double, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::ComplexHalf:
        if (internal::dispatch_if_kept<ScalarType::ComplexHalf, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::ComplexFloat:
        if (internal::dispatch_if_kept<ScalarType::ComplexFloat, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::ComplexDouble:
        if (internal::
                dispatch_if_kept<ScalarType::ComplexDouble, Group, Source>(
                    t, fn)) {
          return;
        }
        break;
      case ScalarType::Bool:
        if (internal::dispatch_if_kept<ScalarType::Bool, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      case ScalarType::BFloat16:
        if (internal::dispatch_if_kept<ScalarType::BFloat16, Group, Source>(
                t, fn)) {
          return;
        }
        break;
      default:
        break;
    }
  } else {
    if (internal::dispatch_kept<kKept, Source>(
            t,
            fn,
            std::make_index_sequence<static_cast<size_t>(
                ScalarType::NumOptions)>{})) {
      return;
    }
    if ((dtype_bit(t) & Group) != 0) {
      internal::fail_dtype(t, ctx, name, Error::NotSupported);
      return;
    }
  }
  internal::fail_dtype(t, ctx, name, Error::InvalidArgument);
}

} // namespace runtime
} // namespace executorch
