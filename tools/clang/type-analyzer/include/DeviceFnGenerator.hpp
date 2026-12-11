#pragma once
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "util.hpp"

/// Re-emits a walker's get_weight() as free functions that take the walker
/// explicitly, so the same text compiles for the GPU and for the CPU:
///
///   weight_of(walker, task, i)        -- get_weight verbatim
///   lazy_accept(walker, task, i, y)   -- the rejection test "y <= weight",
///       decided from bounds on the reachable return values before any
///       branch whose condition needs a graph lookup (e.g. check_connect).
///   lazy_decide(walker, task, i, y)   -- same test, but returns -1 instead of
///       doing that lookup (1 = accept, 0 = reject), so the caller can
///       prefetch for it and switch to another walker meanwhile.
///
/// Fills ClassAnalysisResult::deviceFns. On any construct it cannot rewrite
/// safely it leaves `ok` false with a reason; the runtime then falls back to
/// calling get_weight().
void generateDeviceFns(const clang::CXXMethodDecl *Method,
                       clang::ASTContext &Ctx,
                       type_analysis::ClassAnalysisResult &Out);
