#include "DeviceFnGenerator.hpp"

#include "clang/AST/ParentMap.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Lexer.h"
#include "clang/Rewrite/Core/Rewriter.h"

#include <algorithm>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace clang;

namespace {

/// Collects everything the rewrite needs in one walk over get_weight().
struct BodyScan : RecursiveASTVisitor<BodyScan> {
  std::vector<const MemberExpr *> implicitThisMembers;
  std::vector<const MemberExpr *> allMembers;
  std::vector<const CXXMemberCallExpr *> connectCalls;
  std::vector<const CXXThisExpr *> explicitThis;
  std::vector<const ReturnStmt *> returns;
  std::vector<const IfStmt *> ifs;
  std::vector<const Stmt *> writes;  // assignments / ++ / --
  bool usesCheckConnect = false;
  bool unsupported = false;
  std::string why;

  bool VisitMemberExpr(MemberExpr *ME) {
    allMembers.push_back(ME);
    if (auto *T = dyn_cast<CXXThisExpr>(ME->getBase()->IgnoreImpCasts()))
      if (T->isImplicit()) implicitThisMembers.push_back(ME);
    return true;
  }
  bool VisitCXXThisExpr(CXXThisExpr *T) {
    if (!T->isImplicit()) explicitThis.push_back(T);
    return true;
  }
  bool VisitReturnStmt(ReturnStmt *R) { returns.push_back(R); return true; }
  bool VisitIfStmt(IfStmt *I) { ifs.push_back(I); return true; }
  bool VisitBinaryOperator(BinaryOperator *B) {
    if (B->isAssignmentOp()) writes.push_back(B);
    return true;
  }
  bool VisitUnaryOperator(UnaryOperator *U) {
    if (U->isIncrementDecrementOp()) writes.push_back(U);
    return true;
  }
  bool VisitCXXMemberCallExpr(CXXMemberCallExpr *C) {
    if (const auto *MD = C->getMethodDecl())
      if (MD->getNameAsString() == "check_connect") {
        usesCheckConnect = true;
        connectCalls.push_back(C);
      }
    return true;
  }
  bool VisitGotoStmt(GotoStmt *) { return fail("goto"); }
  bool VisitLambdaExpr(LambdaExpr *) { return fail("lambda"); }
  bool fail(const char *w) { unsupported = true; why = w; return true; }
};

/// True if the expression calls a method of the graph object, i.e. it needs
/// memory lookups beyond the candidate edge itself.
struct GraphCallFinder : RecursiveASTVisitor<GraphCallFinder> {
  bool found = false;
  bool VisitCXXMemberCallExpr(CXXMemberCallExpr *C) {
    if (const auto *RD = C->getRecordDecl())
      if (RD->getNameAsString().rfind("gpu_graph", 0) == 0) found = true;
    return true;
  }
};
bool callsGraph(const Stmt *S) {
  GraphCallFinder F;
  F.TraverseStmt(const_cast<Stmt *>(S));
  return F.found;
}

/// Finds the largest subexpressions that depend only on the walker's own
/// arithmetic parameters and literals (e.g. `1.0 / q`): they have one value
/// for the whole run, so they can be computed once instead of per trial.
struct InvariantFinder : RecursiveASTVisitor<InvariantFinder> {
  std::vector<const Expr *> found;

  static bool walkerParam(const Expr *E) {
    const auto *ME = dyn_cast<MemberExpr>(E);
    if (!ME) return false;
    const auto *T = dyn_cast<CXXThisExpr>(ME->getBase()->IgnoreImpCasts());
    return T && T->isImplicit() && isa<FieldDecl>(ME->getMemberDecl()) &&
           ME->getType()->isArithmeticType();
  }
  /// Sets hasParam / hasOp while checking that every leaf is a literal or a
  /// walker parameter and every inner node is side-effect-free arithmetic.
  static bool invariant(const Expr *E, bool &hasParam, bool &hasOp) {
    if (isa<IntegerLiteral>(E) || isa<FloatingLiteral>(E)) return true;
    if (walkerParam(E)) { hasParam = true; return true; }
    if (const auto *P = dyn_cast<ParenExpr>(E))
      return invariant(P->getSubExpr(), hasParam, hasOp);
    if (const auto *C = dyn_cast<CastExpr>(E))
      return C->getType()->isArithmeticType() &&
             invariant(C->getSubExpr(), hasParam, hasOp);
    if (const auto *B = dyn_cast<BinaryOperator>(E)) {
      if (B->isAssignmentOp() || B->getOpcode() == BO_Comma) return false;
      hasOp = true;
      return invariant(B->getLHS(), hasParam, hasOp) &&
             invariant(B->getRHS(), hasParam, hasOp);
    }
    if (const auto *U = dyn_cast<UnaryOperator>(E)) {
      if (U->getOpcode() != UO_Minus && U->getOpcode() != UO_Plus) return false;
      return invariant(U->getSubExpr(), hasParam, hasOp);
    }
    return false;
  }
  bool TraverseStmt(Stmt *S) {
    if (const auto *E = dyn_cast_or_null<Expr>(S)) {
      bool hasParam = false, hasOp = false;
      if (E->getType()->isArithmeticType() && invariant(E, hasParam, hasOp) &&
          hasParam && hasOp && !E->getBeginLoc().isMacroID() &&
          !E->getEndLoc().isMacroID()) {
        found.push_back(E);
        return true;  // maximal: do not look inside
      }
    }
    return RecursiveASTVisitor::TraverseStmt(S);
  }
};

struct ReturnCollector : RecursiveASTVisitor<ReturnCollector> {
  std::vector<const ReturnStmt *> out;
  bool VisitReturnStmt(ReturnStmt *R) { out.push_back(R); return true; }
};

struct LocalRefCollector : RecursiveASTVisitor<LocalRefCollector> {
  std::set<const VarDecl *> locals;
  bool impure = false;
  bool VisitDeclRefExpr(DeclRefExpr *D) {
    if (const auto *V = dyn_cast<VarDecl>(D->getDecl()))
      if (V->isLocalVarDecl()) locals.insert(V);
    return true;
  }
  bool VisitCXXMemberCallExpr(CXXMemberCallExpr *) { impure = true; return true; }
  bool VisitBinaryOperator(BinaryOperator *B) {
    if (B->isAssignmentOp()) impure = true;
    return true;
  }
  bool VisitUnaryOperator(UnaryOperator *U) {
    if (U->isIncrementDecrementOp()) impure = true;
    return true;
  }
};

/// Every return that can still execute once control reaches `S`: the returns
/// inside S plus those in the statements that follow it in each enclosing
/// block. Returns false on control flow this simple model does not cover.
bool reachableReturns(const Stmt *S, const Stmt *Body, ParentMap &PM,
                      std::vector<const ReturnStmt *> &Out) {
  ReturnCollector In;
  In.TraverseStmt(const_cast<Stmt *>(S));
  Out = In.out;
  const Stmt *Cur = S;
  while (Cur != Body) {
    const Stmt *P = PM.getParent(Cur);
    if (!P) return false;
    if (const auto *CS = dyn_cast<CompoundStmt>(P)) {
      bool after = false;
      for (const Stmt *Child : CS->body()) {
        if (after) {
          ReturnCollector RC;
          RC.TraverseStmt(const_cast<Stmt *>(Child));
          Out.insert(Out.end(), RC.out.begin(), RC.out.end());
        }
        if (Child == Cur) after = true;
      }
    } else if (!isa<IfStmt>(P)) {
      return false;  // loops, switch, ...: not modelled
    }
    Cur = P;
  }
  return true;
}


// ---------------------------------------------------------------------------
// Label index detection
// ---------------------------------------------------------------------------

/// `graph-><name>` reached through the walker's own `graph` member.
const MemberExpr *graphField(const Expr *E) {
  const auto *ME = dyn_cast<MemberExpr>(E->IgnoreParenImpCasts());
  if (!ME || !isa<FieldDecl>(ME->getMemberDecl())) return nullptr;
  const auto *Base = dyn_cast<MemberExpr>(ME->getBase()->IgnoreParenImpCasts());
  if (!Base || Base->getMemberDecl()->getNameAsString() != "graph") return nullptr;
  return ME;
}

struct LabelCtx {
  const ParmVarDecl *index;                 // get_weight's neighbor index
  const std::vector<const Stmt *> *writes;  // every assignment / ++ / --

  bool written(const VarDecl *V) const {
    for (const Stmt *W : *writes) {
      LocalRefCollector C;
      C.TraverseStmt(const_cast<Stmt *>(W));
      if (C.locals.count(V)) return true;
    }
    return false;
  }
  /// True unless E provably has one value for all neighbors of a step.
  bool dependsOnIndex(const Expr *E) const {
    struct V : RecursiveASTVisitor<V> {
      const LabelCtx &C;
      bool dep = false;
      explicit V(const LabelCtx &C) : C(C) {}
      bool VisitCallExpr(CallExpr *) { dep = true; return true; }
      bool VisitDeclRefExpr(DeclRefExpr *D) {
        if (D->getDecl() == C.index) dep = true;
        if (const auto *L = dyn_cast<VarDecl>(D->getDecl()))
          if (L->isLocalVarDecl())
            if (!L->hasInit() || C.written(L) || C.dependsOnIndex(L->getInit()))
              dep = true;
        return true;
      }
    } v(*this);
    v.TraverseStmt(const_cast<Expr *>(E));
    return v.dep;
  }
  /// `graph->field[edge]` with an integer element, directly or through a
  /// local that is initialised with it and never written again.
  const MemberExpr *labelLoad(const Expr *E) const {
    E = E->IgnoreParenImpCasts();
    if (const auto *D = dyn_cast<DeclRefExpr>(E)) {
      const auto *L = dyn_cast<VarDecl>(D->getDecl());
      if (!L || !L->isLocalVarDecl() || !L->hasInit() || written(L)) return nullptr;
      return labelLoad(L->getInit());
    }
    const auto *AS = dyn_cast<ArraySubscriptExpr>(E);
    if (!AS || !AS->getType()->isIntegerType()) return nullptr;
    const MemberExpr *F = graphField(AS->getBase());
    if (!F || F->getMemberDecl()->getNameAsString() == "adjncy") return nullptr;
    return dependsOnIndex(AS->getIdx()) ? F : nullptr;
  }
};

bool isZeroLiteral(const Expr *E) {
  E = E->IgnoreParenCasts();
  if (const auto *I = dyn_cast<IntegerLiteral>(E)) return I->getValue() == 0;
  if (const auto *F = dyn_cast<FloatingLiteral>(E)) return F->getValue().isZero();
  return false;
}

/// A matching edge's weight is "never zero" if it is neither a literal zero
/// nor chosen by a conditional (the same view the pipeline takes elsewhere).
bool neverLiteralZero(const Expr *E) {
  struct V : RecursiveASTVisitor<V> {
    bool cond = false;
    bool VisitAbstractConditionalOperator(AbstractConditionalOperator *) {
      cond = true;
      return true;
    }
  } v;
  v.TraverseStmt(const_cast<Expr *>(E));
  return !v.cond && !isZeroLiteral(E);
}

struct LabelMatch {
  const BinaryOperator *cmp = nullptr;  // label == key or label != key
  const Expr *key = nullptr;
  const MemberExpr *field = nullptr;
  const Stmt *replace = nullptr;        // statement that becomes `return key`
  bool innerNonzero = false;
};

/// Splits `label OP key` (either order); OP is == or !=.
bool splitCompare(const Expr *Cond, const LabelCtx &C, LabelMatch &M) {
  const auto *B = dyn_cast<BinaryOperator>(Cond->IgnoreParenImpCasts());
  if (!B || (B->getOpcode() != BO_EQ && B->getOpcode() != BO_NE)) return false;
  for (int side = 0; side < 2; side++) {
    const Expr *L = side ? B->getRHS() : B->getLHS();
    const Expr *K = side ? B->getLHS() : B->getRHS();
    const MemberExpr *F = C.labelLoad(L);
    if (F && !C.dependsOnIndex(K)) {
      M.cmp = B; M.key = K; M.field = F;
      return true;
    }
  }
  return false;
}

/// Recognises the two shapes
///   return label == key ? W : 0;          (or != with the arms swapped)
///   if (label != key) return 0;  ...      (first statement that can return)
/// Returns an empty string on success, else the reason.
std::string findLabelMatch(const Stmt *Body, const BodyScan &Scan,
                           const LabelCtx &C, SourceManager &SM, LabelMatch &M) {
  if (Scan.returns.size() == 1) {
    const Expr *V = Scan.returns[0]->getRetValue();
    const auto *CO = V ? dyn_cast<ConditionalOperator>(V->IgnoreParenCasts()) : nullptr;
    if (CO && splitCompare(CO->getCond(), C, M)) {
      bool eq = M.cmp->getOpcode() == BO_EQ;
      const Expr *Zero = eq ? CO->getFalseExpr() : CO->getTrueExpr();
      const Expr *W = eq ? CO->getTrueExpr() : CO->getFalseExpr();
      if (!isZeroLiteral(Zero)) return "a non-matching label does not give weight 0";
      M.replace = Scan.returns[0];
      M.innerNonzero = neverLiteralZero(W);
      return "";
    }
  }
  if (const auto *CS = dyn_cast<CompoundStmt>(Body)) {
    for (const Stmt *Child : CS->body()) {
      const auto *If = dyn_cast<IfStmt>(Child);
      if (!If || If->getElse() || If->getInit() || If->getConditionVariable() ||
          !splitCompare(If->getCond(), C, M) || M.cmp->getOpcode() != BO_NE)
        continue;
      const Stmt *Then = If->getThen();
      if (const auto *TC = dyn_cast<CompoundStmt>(Then))
        Then = TC->size() == 1 ? TC->body_front() : nullptr;
      const auto *R = dyn_cast_or_null<ReturnStmt>(Then);
      if (!R || !R->getRetValue() || !isZeroLiteral(R->getRetValue())) continue;
      M.innerNonzero = true;
      for (const ReturnStmt *O : Scan.returns) {
        if (O == R) continue;
        if (SM.isBeforeInTranslationUnit(O->getBeginLoc(), If->getBeginLoc()))
          return "a return precedes the label test";
        if (!O->getRetValue() || !neverLiteralZero(O->getRetValue()))
          M.innerNonzero = false;
      }
      M.replace = If;
      return "";
    }
  }
  return "weight is not gated by a per-step edge label";
}


// ---------------------------------------------------------------------------
// Static scale factor detection (alias proposal)
// ---------------------------------------------------------------------------

struct ScaleCtx {
  const ParmVarDecl *task, *index;
  const std::vector<const Stmt *> *writes;
  const ArraySubscriptExpr *load = nullptr;  // graph->field[task->neighbor_offset + i]
  const VarDecl *local = nullptr;            // local initialised with the load, if any

  /// task->neighbor_offset + i, directly or through an unwritten local.
  bool canonicalIndex(const Expr *E, const LabelCtx &LC) const {
    E = E->IgnoreParenImpCasts();
    if (const auto *D = dyn_cast<DeclRefExpr>(E)) {
      const auto *L = dyn_cast<VarDecl>(D->getDecl());
      return L && L->isLocalVarDecl() && L->hasInit() && !LC.written(L) &&
             canonicalIndex(L->getInit(), LC);
    }
    const auto *B = dyn_cast<BinaryOperator>(E);
    if (!B || B->getOpcode() != BO_Add) return false;
    for (int side = 0; side < 2; side++) {
      const Expr *O = (side ? B->getRHS() : B->getLHS())->IgnoreParenImpCasts();
      const Expr *I = (side ? B->getLHS() : B->getRHS())->IgnoreParenImpCasts();
      const auto *ME = dyn_cast<MemberExpr>(O);
      const auto *ID = dyn_cast<DeclRefExpr>(I);
      if (!ME || !ID || ID->getDecl() != index ||
          ME->getMemberDecl()->getNameAsString() != "neighbor_offset")
        continue;
      const auto *TD = dyn_cast<DeclRefExpr>(ME->getBase()->IgnoreParenImpCasts());
      if (TD && TD->getDecl() == task) return true;
    }
    return false;
  }
  bool isRef(const Expr *E) const {
    E = E->IgnoreParenImpCasts();
    if (E == load) return true;
    const auto *D = dyn_cast<DeclRefExpr>(E);
    return D && local && D->getDecl() == local;
  }
  int countRefs(const Stmt *S) const {
    struct V : RecursiveASTVisitor<V> {
      const ScaleCtx &C;
      int n = 0;
      explicit V(const ScaleCtx &C) : C(C) {}
      bool VisitArraySubscriptExpr(ArraySubscriptExpr *A) { if (A == C.load) n++; return true; }
      bool VisitDeclRefExpr(DeclRefExpr *D) { if (C.local && D->getDecl() == C.local) n++; return true; }
    } v(*this);
    v.TraverseStmt(const_cast<Stmt *>(S));
    return v.n;
  }
  /// E is the scale times something that does not involve it.
  bool linear(const Expr *E) const {
    E = E->IgnoreParenImpCasts();
    if (isRef(E)) return true;
    if (const auto *C = dyn_cast<CastExpr>(E))
      return C->getType()->isArithmeticType() && linear(C->getSubExpr());
    if (const auto *B = dyn_cast<BinaryOperator>(E)) {
      if (B->getOpcode() == BO_Mul)
        return (linear(B->getLHS()) && !countRefs(B->getRHS())) ||
               (linear(B->getRHS()) && !countRefs(B->getLHS()));
      if (B->getOpcode() == BO_Div)
        return linear(B->getLHS()) && !countRefs(B->getRHS());
      return false;
    }
    if (const auto *CO = dyn_cast<ConditionalOperator>(E))
      return !countRefs(CO->getCond()) &&
             (linear(CO->getTrueExpr()) || isZeroLiteral(CO->getTrueExpr())) &&
             (linear(CO->getFalseExpr()) || isZeroLiteral(CO->getFalseExpr()));
    return false;
  }
};

/// Finds the single floating-point per-edge load that scales every non-zero
/// return value. Returns an empty string on success, else the reason.
std::string findScale(const Stmt *Body, const BodyScan &Scan, const LabelCtx &LC,
                      ScaleCtx &C, std::string &Field) {
  struct Loads : RecursiveASTVisitor<Loads> {
    std::vector<const ArraySubscriptExpr *> out;
    std::vector<const VarDecl *> locals;
    bool VisitArraySubscriptExpr(ArraySubscriptExpr *A) {
      if (A->getType()->isRealFloatingType() && graphField(A->getBase())) out.push_back(A);
      return true;
    }
    bool VisitVarDecl(VarDecl *V) { if (V->isLocalVarDecl()) locals.push_back(V); return true; }
  } L;
  L.TraverseStmt(const_cast<Stmt *>(Body));
  if (L.out.empty()) return "no per-edge floating-point factor";
  if (L.out.size() > 1) return "more than one per-edge floating-point load";
  C.load = L.out[0];
  if (!C.canonicalIndex(C.load->getIdx(), LC))
    return "the factor is not indexed by task->neighbor_offset + i";
  for (const VarDecl *V : L.locals)
    if (V->hasInit() && V->getInit()->IgnoreParenImpCasts() == C.load) {
      if (LC.written(V)) return "the local holding the factor is modified";
      C.local = V;
    }
  int inReturns = 0;
  for (const ReturnStmt *R : Scan.returns) {
    const Expr *V = R->getRetValue();
    if (!V) return "return without a value";
    if (isZeroLiteral(V)) continue;
    if (!C.linear(V)) return "a return value is not the factor times something";
    inReturns += C.countRefs(V);
  }
  // Every use must be one of those multiplications (the load itself counts
  // once when it sits in a local's initialiser).
  if (C.countRefs(Body) != inReturns + (C.local ? 1 : 0))
    return "the factor is also used outside the returned products";
  Field = graphField(C.load->getBase())->getMemberDecl()->getNameAsString();
  return "";
}


// ---------------------------------------------------------------------------
// Per-step constants
// ---------------------------------------------------------------------------

/// Finds the largest floating-point subexpressions that have one value for all
/// neighbors of a step: built from literals, walker parameters, task members
/// and unwritten locals of the same kind, with + - * / and min/max. Only those
/// that contain a division and depend on the task are worth a slot (pure
/// walker-parameter terms are run-constants already). They are evaluated once
/// per step by step_consts() instead of once per trial.
struct StepFinder : RecursiveASTVisitor<StepFinder> {
  const ParmVarDecl *task;
  const LabelCtx *LC;
  std::vector<const Expr *> found;

  bool inv(const Expr *E, bool &hasTask, bool &hasDiv) const {
    if (E->getBeginLoc().isMacroID() || E->getEndLoc().isMacroID()) return false;
    if (isa<IntegerLiteral>(E) || isa<FloatingLiteral>(E)) return true;
    if (InvariantFinder::walkerParam(E)) return true;
    if (const auto *ME = dyn_cast<MemberExpr>(E)) {
      const auto *TD = dyn_cast<DeclRefExpr>(ME->getBase()->IgnoreParenImpCasts());
      if (TD && TD->getDecl() == task && ME->getType()->isArithmeticType()) {
        hasTask = true;
        return true;
      }
      return false;
    }
    if (const auto *D = dyn_cast<DeclRefExpr>(E)) {
      const auto *L = dyn_cast<VarDecl>(D->getDecl());
      return L && L->isLocalVarDecl() && L->hasInit() && !LC->written(L) &&
             L->getType()->isArithmeticType() && inv(L->getInit(), hasTask, hasDiv);
    }
    if (const auto *P = dyn_cast<ParenExpr>(E)) return inv(P->getSubExpr(), hasTask, hasDiv);
    if (const auto *C = dyn_cast<CastExpr>(E))
      return C->getType()->isArithmeticType() && inv(C->getSubExpr(), hasTask, hasDiv);
    if (const auto *B = dyn_cast<BinaryOperator>(E)) {
      switch (B->getOpcode()) {
        case BO_Add: case BO_Sub: case BO_Mul: break;
        case BO_Div:
          // Integer division is left where it is (it may trap on zero).
          if (!B->getType()->isRealFloatingType()) return false;
          hasDiv = true;
          break;
        default: return false;
      }
      return inv(B->getLHS(), hasTask, hasDiv) && inv(B->getRHS(), hasTask, hasDiv);
    }
    if (const auto *U = dyn_cast<UnaryOperator>(E))
      return (U->getOpcode() == UO_Minus || U->getOpcode() == UO_Plus) &&
             inv(U->getSubExpr(), hasTask, hasDiv);
    if (const auto *C = dyn_cast<CallExpr>(E)) {
      const FunctionDecl *F = C->getDirectCallee();
      if (!F || isa<CXXMethodDecl>(F)) return false;
      const std::string n = F->getNameAsString();
      if (n != "max" && n != "min" && n != "fmax" && n != "fmin") return false;
      for (const Expr *A : C->arguments())
        if (!inv(A, hasTask, hasDiv)) return false;
      return true;
    }
    return false;
  }
  bool TraverseStmt(Stmt *S) {
    if (const auto *E = dyn_cast_or_null<Expr>(S)) {
      bool hasTask = false, hasDiv = false;
      if (E->getType()->isRealFloatingType() && inv(E, hasTask, hasDiv) && hasTask && hasDiv) {
        found.push_back(E);
        return true;  // maximal: do not look inside
      }
    }
    return RecursiveASTVisitor::TraverseStmt(S);
  }
};

/// Prints a step-invariant expression as free-standing text: locals are
/// replaced by their initialisers, walker members get `walker->`, and
/// run-constants already hoisted print as their __k.cN slot.
struct StepPrinter {
  SourceManager &SM;
  const LangOptions &LO;
  const PrintingPolicy &PP;
  const std::vector<std::pair<const Expr *, std::string>> &runConsts;

  std::string src(const Expr *E) const {
    return Lexer::getSourceText(CharSourceRange::getTokenRange(E->getSourceRange()), SM, LO).str();
  }
  std::string print(const Expr *E) const {
    for (const auto &RC : runConsts)
      if (RC.first == E) return RC.second;
    if (isa<IntegerLiteral>(E) || isa<FloatingLiteral>(E)) return src(E);
    if (const auto *ME = dyn_cast<MemberExpr>(E)) {
      if (InvariantFinder::walkerParam(E))
        return "walker->" + ME->getMemberDecl()->getNameAsString();
      return src(E);  // task->member
    }
    if (const auto *D = dyn_cast<DeclRefExpr>(E)) {
      const auto *L = cast<VarDecl>(D->getDecl());
      return "((" + L->getType().getCanonicalType().getAsString(PP) + ")(" +
             print(L->getInit()) + "))";
    }
    if (const auto *P = dyn_cast<ParenExpr>(E)) return "(" + print(P->getSubExpr()) + ")";
    if (const auto *C = dyn_cast<ImplicitCastExpr>(E)) return print(C->getSubExpr());
    if (const auto *C = dyn_cast<ExplicitCastExpr>(E))
      return "((" + C->getType().getCanonicalType().getAsString(PP) + ")(" +
             print(C->getSubExpr()) + "))";
    if (const auto *B = dyn_cast<BinaryOperator>(E))
      return "(" + print(B->getLHS()) + " " + B->getOpcodeStr().str() + " " +
             print(B->getRHS()) + ")";
    if (const auto *U = dyn_cast<UnaryOperator>(E))
      return std::string("(") + (U->getOpcode() == UO_Minus ? "-" : "+") +
             print(U->getSubExpr()) + ")";
    if (const auto *C = dyn_cast<CallExpr>(E)) {
      std::string s = C->getDirectCallee()->getNameAsString() + "(";
      for (unsigned k = 0; k < C->getNumArgs(); k++)
        s += (k ? ", " : "") + print(C->getArg(k));
      return s + ")";
    }
    return src(E);
  }
};

}  // namespace

void generateDeviceFns(const CXXMethodDecl *Method, ASTContext &Ctx,
                       type_analysis::ClassAnalysisResult &Out) {
  auto &D = Out.deviceFns;
  SourceManager &SM = Ctx.getSourceManager();
  const LangOptions &LO = Ctx.getLangOpts();
  const Stmt *Body = Method->getBody();
  auto bail = [&](const std::string &r) { D.ok = false; D.reason = r; };

  // Data members (own and inherited), for the code generator.
  std::vector<const CXXRecordDecl *> work{Method->getParent()};
  while (!work.empty()) {
    const CXXRecordDecl *RD = work.back();
    work.pop_back();
    for (const auto *F : RD->fields()) D.members.push_back(F->getNameAsString());
    for (const auto &B : RD->bases())
      if (const auto *BD = B.getType()->getAsCXXRecordDecl()) work.push_back(BD);
  }

  if (Method->getNumParams() != 2) return bail("get_weight must take (task, i)");
  PrintingPolicy PP(LO);
  for (const ParmVarDecl *P : Method->parameters()) {
    if (!D.params.empty()) D.params += ", ";
    D.params += P->getType().getCanonicalType().getAsString(PP) + " " +
                P->getNameAsString();
  }
  D.returnType = Method->getReturnType().getAsString(PP);

  BodyScan Scan;
  Scan.TraverseStmt(const_cast<Stmt *>(Body));
  D.usesCheckConnect = Scan.usesCheckConnect;
  if (Scan.unsupported) return bail("unsupported construct: " + Scan.why);
  if (Body->getBeginLoc().isMacroID() || Body->getEndLoc().isMacroID())
    return bail("body comes from a macro");

  Rewriter RW(SM, LO);  // weight_of: members made explicit, nothing else
  Rewriter RH(SM, LO);  // + run-constant subexpressions hoisted (text source)
  Rewriter RA(SM, LO);  // lazy_accept: hoisted + rewritten returns + guards
  Rewriter RC(SM, LO);  // lazy_resolve: lazy_accept with the lookup's result passed in

  // lazy_resolve: for a caller that has already searched the previous
  // vertex's neighbor list for the candidate (a host kernel does, one cache
  // line per turn), the single check_connect(task->prev_vertex, <candidate>)
  // becomes the parameter __cc, so the search is not repeated.
  const CXXMemberCallExpr *Connect = nullptr;
  if (Scan.connectCalls.size() == 1 && Scan.explicitThis.empty()) {
    const CXXMemberCallExpr *C = Scan.connectCalls[0];
    LabelCtx LC{Method->getParamDecl(1), &Scan.writes};
    ScaleCtx SC{Method->getParamDecl(0), Method->getParamDecl(1), &Scan.writes};
    auto prevVertex = [&](const Expr *E) {
      const auto *ME = dyn_cast<MemberExpr>(E->IgnoreParenImpCasts());
      if (!ME || ME->getMemberDecl()->getNameAsString() != "prev_vertex") return false;
      const auto *TD = dyn_cast<DeclRefExpr>(ME->getBase()->IgnoreParenImpCasts());
      return TD && TD->getDecl() == Method->getParamDecl(0);
    };
    // graph->adjncy[task->neighbor_offset + i], directly or via an unwritten local.
    std::function<bool(const Expr *)> candidate = [&](const Expr *E) -> bool {
      E = E->IgnoreParenImpCasts();
      if (const auto *DR = dyn_cast<DeclRefExpr>(E)) {
        const auto *L = dyn_cast<VarDecl>(DR->getDecl());
        return L && L->isLocalVarDecl() && L->hasInit() && !LC.written(L) &&
               candidate(L->getInit());
      }
      const auto *AS = dyn_cast<ArraySubscriptExpr>(E);
      const MemberExpr *F = AS ? graphField(AS->getBase()) : nullptr;
      return F && F->getMemberDecl()->getNameAsString() == "adjncy" &&
             SC.canonicalIndex(AS->getIdx(), LC);
    };
    if (C->getNumArgs() == 2 && prevVertex(C->getArg(0)) && candidate(C->getArg(1)) &&
        !C->getBeginLoc().isMacroID() && !C->getEndLoc().isMacroID())
      Connect = C;
  }
  // lazy_decide / lazy_resolve are for host kernels, which have the candidate's
  // id at hand before they call: the single canonical load
  // graph->adjncy[task->neighbor_offset + i] becomes the parameter __nb, so
  // the test itself reads no adjacency memory (the caller may then keep ids in
  // a layout of its own).
  const ArraySubscriptExpr *NbLoad = nullptr;
  {
    struct Loads : RecursiveASTVisitor<Loads> {
      std::vector<const ArraySubscriptExpr *> out;
      bool VisitArraySubscriptExpr(ArraySubscriptExpr *A) {
        const MemberExpr *F = graphField(A->getBase());
        if (F && F->getMemberDecl()->getNameAsString() == "adjncy") out.push_back(A);
        return true;
      }
    } L;
    L.TraverseStmt(const_cast<Stmt *>(Body));
    LabelCtx LC{Method->getParamDecl(1), &Scan.writes};
    ScaleCtx SC{Method->getParamDecl(0), Method->getParamDecl(1), &Scan.writes};
    if (L.out.size() == 1 && Scan.explicitThis.empty() &&
        SC.canonicalIndex(L.out[0]->getIdx(), LC) &&
        !L.out[0]->getBeginLoc().isMacroID() && !L.out[0]->getEndLoc().isMacroID())
      NbLoad = L.out[0];
    D.adjncyLoads = (int)L.out.size();
    D.nbParam = NbLoad != nullptr;
  }
  auto inNbLoad = [&](SourceLocation L) {
    return NbLoad && !SM.isBeforeInTranslationUnit(L, NbLoad->getBeginLoc()) &&
           !SM.isBeforeInTranslationUnit(NbLoad->getEndLoc(), L);
  };
  auto inConnect = [&](SourceLocation L) {
    return Connect && !SM.isBeforeInTranslationUnit(L, Connect->getBeginLoc()) &&
           !SM.isBeforeInTranslationUnit(Connect->getEndLoc(), L);
  };
  Rewriter RD(SM, LO);  // lazy_decide: as lazy_accept, but stops at a guard

  InvariantFinder Inv;
  if (Scan.explicitThis.empty()) Inv.TraverseStmt(const_cast<Stmt *>(Body));
  auto within = [&](SourceLocation L, const std::vector<const Expr *> &Es) {
    for (const Expr *E : Es)
      if (!SM.isBeforeInTranslationUnit(L, E->getBeginLoc()) &&
          !SM.isBeforeInTranslationUnit(E->getEndLoc(), L))
        return true;
    return false;
  };
  auto hoisted = [&](SourceLocation L) { return within(L, Inv.found); };
  // Per-step constants: their source ranges are replaced as a whole in every
  // rewriter but weight_of's, so nothing else is edited inside them there.
  LabelCtx StepLC{Method->getParamDecl(1), &Scan.writes};
  StepFinder Step;
  Step.task = Method->getParamDecl(0);
  Step.LC = &StepLC;
  if (Scan.explicitThis.empty()) Step.TraverseStmt(const_cast<Stmt *>(Body));
  auto stepped = [&](SourceLocation L) { return within(L, Step.found); };
  for (const MemberExpr *ME : Scan.implicitThisMembers) {
    SourceLocation L = ME->getMemberLoc();
    if (L.isMacroID()) return bail("member access inside a macro");
    RW.InsertTextAfter(L, "walker->");
    if (hoisted(L) || stepped(L)) continue;
    RH.InsertTextAfter(L, "walker->");
    RA.InsertTextAfter(L, "walker->");
    if (!inConnect(L) && !inNbLoad(L)) RC.InsertTextAfter(L, "walker->");
    if (!inNbLoad(L)) RD.InsertTextAfter(L, "walker->");
  }
  for (const CXXThisExpr *T : Scan.explicitThis) {
    if (T->getBeginLoc().isMacroID()) return bail("'this' inside a macro");
    for (Rewriter *R : {&RW, &RH, &RA, &RD, &RC}) R->ReplaceText(T->getBeginLoc(), 4, "walker");
  }
  std::vector<std::pair<const Expr *, std::string>> runConstRefs;
  for (const Expr *E : Inv.found) {
    std::string type = E->getType().getCanonicalType().getAsString(PP);
    std::string init = RW.getRewrittenText(E->getSourceRange());
    size_t k = 0;
    for (; k < D.consts.size(); k++)
      if (D.consts[k].first == type && D.consts[k].second == init) break;
    if (k == D.consts.size()) D.consts.emplace_back(type, init);
    std::string ref = "__k.c" + std::to_string(k);
    runConstRefs.emplace_back(E, ref);
    if (stepped(E->getBeginLoc())) continue;
    for (Rewriter *R : {&RH, &RA, &RD, &RC}) R->ReplaceText(E->getSourceRange(), ref);
  }
  {
    StepPrinter Printer{SM, LO, PP, runConstRefs};
    for (const Expr *E : Step.found) {
      std::string type = E->getType().getCanonicalType().getAsString(PP);
      std::string init = Printer.print(E);
      size_t k = 0;
      for (; k < D.stepConsts.size(); k++)
        if (D.stepConsts[k].first == type && D.stepConsts[k].second == init) break;
      if (k == D.stepConsts.size()) D.stepConsts.emplace_back(type, init);
      std::string ref = "__s.s" + std::to_string(k);
      for (Rewriter *R : {&RH, &RA, &RD, &RC}) R->ReplaceText(E->getSourceRange(), ref);
    }
  }

  // Label index: `label == key` becomes `(__grp || label == key)`, so that on
  // a graph whose neighbor lists are grouped by label (graph->label_off set,
  // the task narrowed to the key's group) the label is never read.
  {
    LabelCtx LC{Method->getParamDecl(1), &Scan.writes};
    LabelMatch M;
    std::string why = Scan.usesCheckConnect || callsGraph(Body)
                          ? "calls a graph method (needs the id-sorted layout)"
                          : findLabelMatch(Body, Scan, LC, SM, M);
    if (why.empty()) {
      int uses = 0;
      const std::string name = M.field->getMemberDecl()->getNameAsString();
      for (const MemberExpr *ME : Scan.allMembers)
        if (ME->getMemberDecl()->getNameAsString() == name && graphField(ME)) uses++;
      SourceRange CR = M.cmp->getSourceRange(), SR = M.replace->getSourceRange();
      if (uses != 1) why = "the label field is read more than once";
      else if (CR.getBegin().isMacroID() || CR.getEnd().isMacroID() ||
               SR.getBegin().isMacroID() || SR.getEnd().isMacroID())
        why = "label test inside a macro";
      else if (!Scan.explicitThis.empty()) why = "explicit 'this'";
      if (why.empty()) {
        auto inside = [&](SourceLocation L) {
          return !SM.isBeforeInTranslationUnit(L, SR.getBegin()) &&
                 !SM.isBeforeInTranslationUnit(SR.getEnd(), L);
        };
        std::string key = RW.getRewrittenText(M.key->getSourceRange());
        Rewriter RK(SM, LO);
        for (const MemberExpr *ME : Scan.implicitThisMembers)
          if (!inside(ME->getMemberLoc())) RK.InsertTextAfter(ME->getMemberLoc(), "walker->");
        bool block = isa<IfStmt>(M.replace) &&
                     isa<CompoundStmt>(cast<IfStmt>(M.replace)->getThen());
        RK.ReplaceText(SR, "return (" + key + ")" + (block ? ";" : ""));
        D.labelKeyBody = RK.getRewrittenText(Body->getSourceRange());
        D.labelField = name;
        D.labelInnerNonzero = M.innerNonzero;
        D.labelOk = true;

        bool eq = M.cmp->getOpcode() == BO_EQ;
        for (Rewriter *R : {&RW, &RH, &RA, &RD, &RC}) {
          // The accept/decide functions get the flag through the run-constants
          // (read once per kernel); weight_of has none and reads the graph.
          R->InsertTextAfterToken(Body->getBeginLoc(), (R == &RA || R == &RD || R == &RC)
              ? " const bool __grp = __k.grp;"
              : " const bool __grp = walker->graph->label_off != nullptr;");
          R->InsertTextAfterToken(CR.getEnd(), "))");
          R->InsertTextBefore(CR.getBegin(), eq ? "(__grp || (" : "(!__grp && (");
        }
      }
    }
    D.labelReason = why;
  }

  // Alias proposal: the static factor reads as 1 on a graph that carries alias
  // tables (graph->alias_tab), where neighbors are proposed in proportion to
  // it; the functions then return only the remaining, state-dependent factor.
  {
    LabelCtx LC{Method->getParamDecl(1), &Scan.writes};
    ScaleCtx SC{Method->getParamDecl(0), Method->getParamDecl(1), &Scan.writes};
    std::string field;
    std::string why = !Scan.explicitThis.empty() ? "explicit 'this'"
                                                  : findScale(Body, Scan, LC, SC, field);
    if (why.empty()) {
      SourceRange LR = SC.load->getSourceRange();
      if (LR.getBegin().isMacroID() || LR.getEnd().isMacroID()) {
        why = "the factor is read inside a macro";
      } else {
        for (Rewriter *R : {&RW, &RH, &RA, &RD, &RC}) {
          R->InsertTextAfterToken(Body->getBeginLoc(), (R == &RA || R == &RD || R == &RC)
              ? " const bool __als = __k.als;"
              : " const bool __als = walker->graph->alias_tab != nullptr;");
          R->InsertTextAfterToken(LR.getEnd(), ")");
          R->InsertTextBefore(LR.getBegin(), "(__als ? (" + D.returnType + ")1 : ");
        }
        D.scaleField = field;
        D.scaleOk = true;
      }
    }
    D.scaleReason = why;
  }

  // Guards, decided before the return rewrite so that bound expressions are
  // taken from the plain weight text.
  ParentMap PM(const_cast<Stmt *>(Body));
  for (const IfStmt *If : Scan.ifs) {
    if (!callsGraph(If->getCond())) continue;
    if (If->getIfLoc().isMacroID() || If->getEndLoc().isMacroID()) continue;
    std::vector<const ReturnStmt *> Reach;
    if (!reachableReturns(If, Body, PM, Reach) || Reach.empty()) continue;

    bool usable = true;
    std::vector<std::string> exprs;
    for (const ReturnStmt *R : Reach) {
      const Expr *V = R->getRetValue();
      if (!V || V->getBeginLoc().isMacroID() || V->getEndLoc().isMacroID()) {
        usable = false;
        break;
      }
      LocalRefCollector LC;
      LC.TraverseStmt(const_cast<Expr *>(V));
      if (LC.impure) { usable = false; break; }
      for (const VarDecl *L : LC.locals) {
        // The local must already hold its final value where the guard sits.
        if (!SM.isBeforeInTranslationUnit(L->getEndLoc(), If->getBeginLoc()))
          usable = false;
        for (const Stmt *W : Scan.writes) {
          LocalRefCollector WC;
          WC.TraverseStmt(const_cast<Stmt *>(W));
          if (WC.locals.count(L) &&
              !SM.isBeforeInTranslationUnit(W->getEndLoc(), If->getBeginLoc()))
            usable = false;
        }
      }
      if (!usable) break;
      std::string t = RH.getRewrittenText(V->getSourceRange());
      if (std::find(exprs.begin(), exprs.end(), t) == exprs.end())
        exprs.push_back(t);
    }
    if (!usable) continue;

    std::string g = "{ " + D.returnType + " __lo = (" + exprs[0] + "), __hi = __lo; ";
    for (size_t k = 1; k < exprs.size(); k++)
      g += "{ " + D.returnType + " __w = (" + exprs[k] +
           "); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } ";
    // lazy_decide answers 1/0 when the bounds settle the test and -1 when the
    // graph lookup is unavoidable, so a caller can prefetch before paying it.
    std::string gd = g + "if (__y <= __lo) return 1; if (__y > __hi) return 0; return -1; ";
    g += "if (__y <= __lo) return true; if (__y > __hi) return false; ";

    // Close the wrapper after the statement's trailing ';' if it has one.
    SourceLocation End = If->getEndLoc();
    if (auto Next = Lexer::findNextToken(End, SM, LO))
      if (Next->is(tok::semi)) End = Next->getLocation();
    for (Rewriter *R : {&RA, &RC}) {
      R->InsertTextAfterToken(End, " }");
      R->InsertTextBefore(If->getIfLoc(), g);
    }
    RD.InsertTextAfterToken(End, " }");
    RD.InsertTextBefore(If->getIfLoc(), gd);
    D.guards++;
  }

  for (const ReturnStmt *R : Scan.returns) {
    const Expr *V = R->getRetValue();
    if (!V) return bail("return without a value");
    if (V->getBeginLoc().isMacroID() || V->getEndLoc().isMacroID())
      return bail("return value inside a macro");
    for (Rewriter *R : {&RA, &RC}) {
      R->InsertTextAfterToken(V->getEndLoc(), ")))");
      R->InsertTextBefore(V->getBeginLoc(), "(__y <= (" + D.returnType + ")((");
    }
    RD.InsertTextAfterToken(V->getEndLoc(), "))) ? 1 : 0)");
    RD.InsertTextBefore(V->getBeginLoc(), "((__y <= (" + D.returnType + ")((");
  }

  D.weightBody = RW.getRewrittenText(Body->getSourceRange());
  if (NbLoad) {
    RD.ReplaceText(NbLoad->getSourceRange(), "__nb");
    RC.ReplaceText(NbLoad->getSourceRange(), "__nb");
  }
  D.acceptBody = RA.getRewrittenText(Body->getSourceRange());
  if (Connect) {
    RC.ReplaceText(Connect->getSourceRange(), "__cc");
    D.resolveBody = RC.getRewrittenText(Body->getSourceRange());
  }
  D.decideBody = RD.getRewrittenText(Body->getSourceRange());
  // weight_given: the plain weight for a caller that already holds the
  // neighbor id and the lookup's result (a full pass over a sorted list finds
  // both by merging it with the previous vertex's list).
  if (NbLoad && Connect) {
    // Done on the text: RW already carries insertions inside these ranges.
    auto swap = [](std::string &t, const std::string &from, const std::string &to) {
      size_t at = t.find(from);
      if (from.empty() || at == std::string::npos) return false;
      t.replace(at, from.size(), to);
      return true;
    };
    std::string g = D.weightBody;
    // The lookup first: its text contains nothing of the load's once the
    // neighbor id sits in a local, and all of it otherwise.
    if (swap(g, RW.getRewrittenText(Connect->getSourceRange()), "__cc")) {
      swap(g, RW.getRewrittenText(NbLoad->getSourceRange()), "__nb");
      D.givenBody = g;
    }
  }
  D.ok = true;
}
