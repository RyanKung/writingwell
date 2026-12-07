EMACS ?= emacs
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  DYNEXT := dylib
else
  DYNEXT := so
endif

.PHONY: test clippy fmt build build-wasm test-emacs test-wasm eval

eval:
	cargo run --release -p writingwell-core --example eval_accuracy

test:
	cargo test --workspace

clippy:
	cargo clippy --all-targets --all-features -- \
	  -D warnings \
	  -D clippy::unwrap_used \
	  -D clippy::expect_used \
	  -D clippy::panic \
	  -D clippy::todo \
	  -D clippy::unimplemented \
	  -D clippy::indexing_slicing

fmt:
	cargo fmt --check

build:
	cargo build --release --workspace

build-wasm:
	wasm-pack build crates/writingwell-wasm --target web --out-dir pkg-web
	wasm-pack build crates/writingwell-wasm --target nodejs --out-dir pkg-node

test-emacs:
	cargo build --workspace
	$(EMACS) -Q --batch \
	  --eval '(module-load "$(CURDIR)/target/debug/libwritingwell_native.$(DYNEXT)")' \
	  --eval '(princ (writingwell-native-analyze "The systm reduces latency. Therefore, bicycles are blue."))' \
	  --eval '(terpri)' \
	  --eval '(princ (writingwell-native-synonyms "improve" "We can improve latency."))' \
	  --eval '(terpri)'

test-wasm:
	wasm-pack build crates/writingwell-wasm --target nodejs --dev --out-dir pkg-node
	node -e 'const ww = require("./crates/writingwell-wasm/pkg-node"); console.log(ww.analyze("The systm reduces latency. Therefore, bicycles are blue.", "sexp")); console.log(ww.score("Caching reduces latency significantly.", "json"));'
