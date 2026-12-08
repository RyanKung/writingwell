# writingwell-ffi

C ABI shared and static library (`libwritingwell.dylib` / `.so` / `.a`) with header [include/writingwell.h](include/writingwell.h).

## Build

```sh
cargo build --release -p writingwell-ffi
```

Artifacts are written to `target/release/libwritingwell.{dylib,so,a}`.

## C Example

```c
#include <stdio.h>
#include "writingwell.h"

int main(void) {
    WwEngine* engine = ww_engine_new();
    if (!engine) return 1;

    char* json = ww_analyze(
        engine,
        "The systm reduces latency. Therefore, bicycles are blue.",
        "json"
    );
    if (json) {
        puts(json);
        ww_string_free(json);
    }

    char* syns = ww_synonyms(engine, "improve", "We improve latency.", 5, "json");
    if (syns) {
        puts(syns);
        ww_string_free(syns);
    }

    ww_engine_free(engine);
    return 0;
}
```

Compile and link (macOS example):

```sh
cc example.c -I crates/ffi/include -L target/release -lwritingwell -Wl,-rpath,$(pwd)/target/release -o example
./example
```

## Exported Functions

- `ww_engine_new()` / `ww_engine_new_with_rules(extra_prolog_rules)` / `ww_engine_free(engine)`
- `ww_analyze(engine, text, format)` (`format`: `"sexp"` or `"json"`, defaults to `"sexp"` if `NULL`)
- `ww_score(engine, text, format)`
- `ww_synonyms(engine, word, sentence, limit, format)`
- `ww_export_prolog(engine, text)`
- `ww_string_free(s)` (must be called on every non-`NULL` string returned by `ww_*`)
