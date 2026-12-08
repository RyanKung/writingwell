#ifndef WRITINGWELL_H
#define WRITINGWELL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a thread-safe WritingWell analysis engine. */
typedef struct WwEngine WwEngine;

/**
 * Create a new WritingWell engine with built-in dictionary and Prolog rules.
 * Returns NULL on allocation failure. Must be freed with ww_engine_free().
 */
WwEngine* ww_engine_new(void);

/**
 * Create a new WritingWell engine with additional custom Prolog rules.
 * `extra_prolog_rules` may be NULL or a NUL-terminated UTF-8 Prolog source string.
 */
WwEngine* ww_engine_new_with_rules(const char* extra_prolog_rules);

/** Free an engine created by ww_engine_new() or ww_engine_new_with_rules(). */
void ww_engine_free(WwEngine* engine);

/**
 * Run full analysis (lexical, grammar, syntax, discourse, Prolog logic gaps, score).
 * `format` is "sexp" or "json" (defaults to "sexp" if NULL).
 * Returns a newly allocated UTF-8 string (free with ww_string_free()), or NULL on error.
 */
char* ww_analyze(const WwEngine* engine, const char* text, const char* format);

/**
 * Compute only the multi-dimensional writing score and CEFR estimate.
 * `format` is "sexp" or "json" (defaults to "sexp" if NULL).
 * Returns a newly allocated UTF-8 string (free with ww_string_free()), or NULL on error.
 */
char* ww_score(const WwEngine* engine, const char* text, const char* format);

/**
 * Look up context-aware synonyms and glosses for `word` within `sentence`.
 * `sentence` may be NULL. `limit` defaults to 6 if 0.
 * `format` is "sexp" or "json" (defaults to "sexp" if NULL).
 * Returns a newly allocated UTF-8 string (free with ww_string_free()), or NULL on error.
 */
char* ww_synonyms(
    const WwEngine* engine,
    const char* word,
    const char* sentence,
    size_t limit,
    const char* format
);

/**
 * Export extracted Prolog facts and logic-gap rules as a standalone `.pl` program.
 * Returns a newly allocated UTF-8 string (free with ww_string_free()), or NULL on error.
 */
char* ww_export_prolog(const WwEngine* engine, const char* text);

/** Free a string returned by any `ww_*` function. Safe to call with NULL. */
void ww_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* WRITINGWELL_H */
