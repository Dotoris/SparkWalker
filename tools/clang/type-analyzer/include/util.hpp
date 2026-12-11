#pragma once
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>
#include <set>
#include <map>

namespace type_analysis {

/// Configuration constants for the type analyzer
class AnalyzerConfig {
public:
    static constexpr bool DEBUG_ENABLED = true;
    static constexpr int JSON_INDENT = 2;
    
    // Default filenames
    static constexpr const char* DEFAULT_CONFIG_FILE = "walker_analysis.json";
    static constexpr const char* DEFAULT_OUTPUT_FILE = "walker_return.json";
};

/// (field_name, role) pair annotating a return branch's dependencies.
/// role ∈ {"MAX", "MIN"} per the monotonicity analysis (spec §5.2.1.2).
struct FieldRole {
    std::string field;
    std::string role;
};

/// Structure representing a return branch in walker analysis
struct ReturnBranch {
    std::vector<std::string> body;        ///< Code body of the branch
    std::string return_expr;              ///< Return expression
    std::vector<FieldRole> fieldRoles;    ///< Per-field role annotations (Phase 2)
    bool forceERVSOnly = false;           ///< Rewriter hit a non-analyzable pattern
    std::string fallbackReason;           ///< Diagnostic for forceERVSOnly
};

/// get_weight() re-emitted as free functions (see DeviceFnGenerator.hpp).
struct DeviceFns {
    bool ok = false;                 ///< false: rewrite not possible, see reason
    std::string reason;
    std::string params;              ///< "Task * task, int i" (canonical types)
    std::string weightBody;          ///< "{ ... }" body of weight_of
    std::string acceptBody;          ///< "{ ... }" body of lazy_accept
    std::string decideBody;          ///< "{ ... }" body of lazy_decide (1/0/-1)
    /// lazy_accept with check_connect(task->prev_vertex, candidate) replaced
    /// by the parameter __cc; empty if there is no single such call.
    std::string resolveBody;
    std::string givenBody;           ///< weight_of with the neighbor id and lookup result passed in
    int adjncyLoads = 0;             ///< reads of graph->adjncy[...] in get_weight
    /// lazy_decide / lazy_resolve take the neighbor id as __nb instead of
    /// loading it (true iff there is exactly one, canonically indexed, load).
    bool nbParam = false;
    std::string returnType;          ///< weight type as written
    /// (type, initializer) of each hoisted run-constant; referenced as __k.cN
    std::vector<std::pair<std::string, std::string>> consts;
    /// (type, initializer) of each per-step constant; referenced as __s.sN
    std::vector<std::pair<std::string, std::string>> stepConsts;
    int guards = 0;                  ///< number of bound checks inserted
    bool usesCheckConnect = false;   ///< get_weight calls graph->check_connect
    std::vector<std::string> members;  ///< data members of the walker class

    /// Label index: the weight is zero unless graph-><labelField>[edge] equals
    /// a value that is the same for every neighbor of the current step.
    bool labelOk = false;
    std::string labelReason;         ///< why no index (empty when labelOk)
    std::string labelField;          ///< per-edge graph array holding the label
    std::string labelKeyBody;        ///< "{ ... }" body returning the wanted label
    bool labelInnerNonzero = false;  ///< weight of a matching edge is never a literal 0

    /// Alias proposal: every non-zero return is graph-><scaleField>[edge]
    /// times something, so neighbors can be proposed by that static factor
    /// (alias table) and only the remaining factor needs a rejection test.
    bool scaleOk = false;
    std::string scaleReason;         ///< why not (empty when scaleOk)
    std::string scaleField;          ///< per-edge floating-point graph array
};

/// Analysis result for a single walker class
struct ClassAnalysisResult {
    std::vector<ReturnBranch> branches;   ///< All return branches found
    std::set<std::string> taskFields;     ///< Task fields accessed
    DeviceFns deviceFns;                  ///< Free-function re-emission
};

/// Complete analysis result for all walker classes
struct FullAnalysisResult {
    std::map<std::string, ClassAnalysisResult> classes;  ///< Per-class results
    std::vector<std::string> globalHeaders;              ///< Global header includes
};

/**
 * @brief Prints field mapping information for debugging
 * 
 * @param fieldMap Map of class -> struct -> fields for debugging output
 */
inline void printFieldMap(const std::map<std::string, std::map<std::string, std::vector<std::string>>> &fieldMap) {
    llvm::errs() << "=== Field Map Contents ===\n";
    for (const auto &[outerKey, innerMap] : fieldMap) {
        llvm::errs() << "Class: " << outerKey << "\n";
        for (const auto &[structName, fields] : innerMap) {
            llvm::errs() << "  Struct: " << structName << "\n";
            for (const auto &field : fields) {
                llvm::errs() << "    - " << field << "\n";
            }
        }
    }
    llvm::errs() << "==========================\n";
}

} // namespace type_analysis

// Backward compatibility macros
extern bool DEBUG;