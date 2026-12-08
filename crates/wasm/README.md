# writingwell-wasm

WebAssembly (`wasm-bindgen`) bindings for `writingwell-core`, targeting browsers, Cloudflare Workers, and Node.js.

## Build

Requires `wasm-pack` and the `wasm32-unknown-unknown` Rust target:

```sh
rustup target add wasm32-unknown-unknown
wasm-pack build crates/wasm --release --target web --out-dir pkg-web
wasm-pack build crates/wasm --release --target nodejs --out-dir pkg-node
```

## Node.js Usage

```js
const ww = require("./crates/wasm/pkg-node");

const report = JSON.parse(
  ww.analyze("The systm reduces latency. Therefore, bicycles are blue.", "json")
);
console.log(report.score, report.logic_gaps);

const score = JSON.parse(ww.score("Caching reduces latency.", "json"));
const syns = JSON.parse(ww.synonyms("improve", "We improve latency.", 5, "json"));
const prolog = ww.exportProlog("Caching reduces latency.");
```

## Browser / ESM Usage

```js
import init, { WritingWellEngine, analyze } from "./crates/wasm/pkg-web/writingwell_wasm.js";

await init();

// Stateless helper (uses shared default engine)
const result = JSON.parse(analyze("Caching reduces latency.", "json"));

// Stateful engine with custom ISO Prolog rules
const engine = WritingWellEngine.withExtraPrologRules(`
logic_gap(S, custom_rule, "Custom diagnostic message") :-
    connector(S, effect, _).
`);
console.log(JSON.parse(engine.analyze("Therefore, latency drops.", "json")));
```

## Exported API

- Top-level functions: `analyze(text, format?)`, `score(text, format?)`, `synonyms(word, sentence?, limit?, format?)`, `exportProlog(text)`
- Class `WritingWellEngine`: `new WritingWellEngine()`, `WritingWellEngine.withExtraPrologRules(rules)`, `.analyze(...)`, `.score(...)`, `.synonyms(...)`, `.exportProlog(...)`
