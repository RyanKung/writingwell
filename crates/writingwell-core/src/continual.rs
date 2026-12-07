//! Bounded Continual Learning integration powered by [`bclr`].
//!
//! Bridges `writingwell-core`'s multi-task [`WritingWellMT`] model to `bclr`'s
//! poison-resistant join-semilattice quarantine ledger, fast episodic override
//! store, frozen held-out leakage guard, and online circuit-breaker rollback.

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroUsize};

use bclr::{
    BclrError, BclrRuntime, CircuitBreakerConfig, Effect, EpisodicStore, Event, GateVerdict,
    HeldOutBoundary, Observation, OracleSource, RunId, RuntimeConfig, Sanitizer,
};

use crate::error::WritingWellError;
use crate::ml::{ConfusablePrediction, NliLabel, NliPrediction, WritingWellMT};

/// Canonical key identifying a single writing-analysis supervision target.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WritingWellKey {
    /// GEC edit or false-positive suppression for `(context, token)`.
    GecSpan {
        /// Normalized sentence context.
        context: String,
        /// Target token text.
        token: String,
    },
    /// Confusable word disambiguation at `(context, word_idx)`.
    Confusable {
        /// Normalized sentence context.
        context: String,
        /// Zero-based word index in `context`.
        word_idx: usize,
    },
    /// Contextual synonym preference for `(context, word)`.
    SynonymPreference {
        /// Normalized sentence context.
        context: String,
        /// Target word being replaced.
        word: String,
    },
    /// Sentence-pair NLI / coherence relation for `(premise, hypothesis)`.
    NliPair {
        /// Premise sentence.
        premise: String,
        /// Hypothesis sentence.
        hypothesis: String,
    },
}

/// Verified external-oracle target label corresponding to [`WritingWellKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WritingWellLabel {
    /// GEC edit tag (e.g. `"FIX_3SG_VERB"` or `"KEEP"`).
    GecTag(String),
    /// Disambiguated confusable surface word (e.g. `"effect"`).
    ConfusableWord(String),
    /// Preferred contextual synonym word.
    PreferredSynonym(String),
    /// Ground-truth NLI relation for Prolog `entails/3` or `contradicts/3`.
    NliRelation(NliLabel),
    /// Suppress a false-positive diagnostic on this span.
    IgnoreFalsePositive,
}

/// Stateless sanitizer enforcing non-empty text and key-label task alignment.
#[derive(Debug, Default, Clone, Copy)]
pub struct WritingWellSanitizer;

impl Sanitizer<WritingWellKey, WritingWellLabel> for WritingWellSanitizer {
    fn sanitize(
        &self,
        obs: Observation<WritingWellKey, WritingWellLabel>,
    ) -> Result<Observation<WritingWellKey, WritingWellLabel>, BclrError> {
        let valid_pair = matches!(
            (&obs.key, &obs.label),
            (
                WritingWellKey::GecSpan { .. },
                WritingWellLabel::GecTag(_) | WritingWellLabel::IgnoreFalsePositive
            ) | (
                WritingWellKey::Confusable { .. },
                WritingWellLabel::ConfusableWord(_)
            ) | (
                WritingWellKey::SynonymPreference { .. },
                WritingWellLabel::PreferredSynonym(_)
            ) | (
                WritingWellKey::NliPair { .. },
                WritingWellLabel::NliRelation(_)
            )
        );
        if !valid_pair {
            return Err(BclrError::SanitizationRejected(
                "label variant does not match key task",
            ));
        }
        let non_empty = match &obs.key {
            WritingWellKey::GecSpan { context, token } => {
                !context.trim().is_empty() && !token.trim().is_empty()
            }
            WritingWellKey::Confusable { context, .. } => !context.trim().is_empty(),
            WritingWellKey::SynonymPreference { context, word } => {
                !context.trim().is_empty() && !word.trim().is_empty()
            }
            WritingWellKey::NliPair {
                premise,
                hypothesis,
            } => !premise.trim().is_empty() && !hypothesis.trim().is_empty(),
        };
        if !non_empty {
            return Err(BclrError::SanitizationRejected(
                "observation key fields must be non-empty",
            ));
        }
        Ok(obs)
    }
}

/// Frozen held-out benchmark boundary preventing evaluation sentences from leaking into BCLR.
#[derive(Debug, Default, Clone)]
pub struct FrozenWritingBenchmark {
    frozen_sentences: BTreeSet<String>,
}

impl FrozenWritingBenchmark {
    /// Construct an empty frozen boundary.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a frozen held-out sentence (normalized to lowercase trimmed text).
    pub fn freeze_sentence(&mut self, sentence: &str) {
        self.frozen_sentences
            .insert(sentence.trim().to_ascii_lowercase());
    }

    fn contains_sentence(&self, sentence: &str) -> bool {
        self.frozen_sentences
            .contains(&sentence.trim().to_ascii_lowercase())
    }
}

impl HeldOutBoundary<WritingWellKey> for FrozenWritingBenchmark {
    fn is_held_out(&self, key: &WritingWellKey) -> bool {
        match key {
            WritingWellKey::GecSpan { context, .. }
            | WritingWellKey::Confusable { context, .. }
            | WritingWellKey::SynonymPreference { context, .. } => self.contains_sentence(context),
            WritingWellKey::NliPair {
                premise,
                hypothesis,
            } => self.contains_sentence(premise) || self.contains_sentence(hypothesis),
        }
    }
}

/// In-memory fast-path [`EpisodicStore`] synced atomically by `bclr`.
#[derive(Debug, Default, Clone)]
pub struct InMemoryEpisodicStore {
    entries: BTreeMap<WritingWellKey, WritingWellLabel>,
}

impl InMemoryEpisodicStore {
    /// Create an empty episodic store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of active poison-free episodic overrides.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` when no episodic overrides are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl EpisodicStore<WritingWellKey, WritingWellLabel> for InMemoryEpisodicStore {
    type Error = WritingWellError;

    fn sync(
        &mut self,
        entries: &BTreeMap<WritingWellKey, WritingWellLabel>,
    ) -> Result<(), Self::Error> {
        self.entries = entries.clone();
        Ok(())
    }

    fn lookup(&self, key: &WritingWellKey) -> Option<&WritingWellLabel> {
        self.entries.get(key)
    }
}

/// Adaptive multi-task writing analyzer combining [`WritingWellMT`] with [`bclr::BclrRuntime`].
///
/// - **Fast path**: consults [`InMemoryEpisodicStore`] before neural inference, applying
///   verified user corrections and false-positive suppressions immediately.
/// - **Slow path**: accumulates poison-free supervision in `bclr`'s quarantine ledger,
///   emits fresh-weight consolidation snapshots on idle, gates promotion on frozen benchmarks,
///   and rolls back automatically when the online circuit breaker trips.
#[derive(Debug, Clone)]
pub struct AdaptiveWritingModel {
    model: WritingWellMT,
    runtime: BclrRuntime<WritingWellKey, WritingWellLabel, String>,
    episodic: InMemoryEpisodicStore,
    held_out: FrozenWritingBenchmark,
    sanitizer: WritingWellSanitizer,
}

impl AdaptiveWritingModel {
    /// Create an adaptive writing model anchored on `baseline_id` and `model`.
    pub fn new(
        baseline_id: String,
        model: WritingWellMT,
        min_pending_examples: NonZeroUsize,
        circuit_breaker: CircuitBreakerConfig,
        held_out: FrozenWritingBenchmark,
    ) -> Self {
        let runtime = BclrRuntime::new(
            RuntimeConfig {
                min_pending_examples,
                circuit_breaker,
            },
            baseline_id,
        );
        Self {
            model,
            runtime,
            episodic: InMemoryEpisodicStore::new(),
            held_out,
            sanitizer: WritingWellSanitizer,
        }
    }

    /// Construct with default BCLR parameters (5 pending examples, circuit breaker 8 samples / 35%).
    pub fn with_defaults(
        baseline_id: String,
        model: WritingWellMT,
        held_out: FrozenWritingBenchmark,
    ) -> Result<Self, WritingWellError> {
        let min_pending = NonZeroUsize::new(5).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("min_pending"),
        ))?;
        let min_samples = NonZeroU64::new(8).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("min_samples"),
        ))?;
        let denom = NonZeroU64::new(100).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("denom"),
        ))?;
        let cb = CircuitBreakerConfig::new(min_samples, 35, denom)?;
        Ok(Self::new(baseline_id, model, min_pending, cb, held_out))
    }

    /// Access the underlying neural model.
    pub fn model(&self) -> &WritingWellMT {
        &self.model
    }

    /// Access the underlying `bclr` state machine.
    pub fn runtime(&self) -> &BclrRuntime<WritingWellKey, WritingWellLabel, String> {
        &self.runtime
    }

    /// Access the fast-path episodic store.
    pub fn episodic(&self) -> &InMemoryEpisodicStore {
        &self.episodic
    }

    /// Currently active model identifier tracked by `bclr`.
    pub fn active_model_id(&self) -> &str {
        self.runtime.active_model()
    }

    fn apply_step(
        &mut self,
        event: Event<WritingWellKey, WritingWellLabel, String>,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        let effects = self.runtime.step(event, &self.sanitizer, &self.held_out)?;
        for effect in &effects {
            if let Effect::SyncEpisodic(map) = effect {
                self.episodic.sync(map)?;
            }
        }
        Ok(effects)
    }

    /// Ingest an external oracle correction (fast-path episodic sync + quarantine join).
    pub fn record_correction(
        &mut self,
        key: WritingWellKey,
        label: WritingWellLabel,
        source: OracleSource,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.apply_step(Event::Observe(Observation::new(key, label, source)))
    }

    /// Signal editor idle time to check whether slow-path consolidation should start.
    pub fn on_idle(
        &mut self,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.apply_step(Event::IdleTick)
    }

    /// Report completion of a slow-path fresh-weight training run.
    pub fn complete_training(
        &mut self,
        run_id: RunId,
        candidate_id: String,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.apply_step(Event::TrainingFinished {
            run_id,
            candidate: candidate_id,
        })
    }

    /// Report frozen benchmark gate verdict for `run_id`.
    pub fn complete_benchmark(
        &mut self,
        run_id: RunId,
        verdict: GateVerdict,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.apply_step(Event::BenchmarkFinished { run_id, verdict })
    }

    /// Report online user acceptance or rejection/undo to the circuit breaker.
    pub fn record_online_feedback(
        &mut self,
        accepted: bool,
    ) -> Result<Vec<Effect<WritingWellKey, WritingWellLabel, String>>, WritingWellError> {
        self.apply_step(Event::OnlineFeedback { accepted })
    }

    /// Fast-path predicate: `true` if the user previously marked `(context, token)` as a false positive.
    pub fn is_suppressed_false_positive(&self, context: &str, token: &str) -> bool {
        let key = WritingWellKey::GecSpan {
            context: context.to_string(),
            token: token.to_string(),
        };
        matches!(
            self.episodic.lookup(&key),
            Some(WritingWellLabel::IgnoreFalsePositive)
        )
    }

    /// Predict confusable word with fast-path episodic override before neural inference.
    pub fn predict_confusable_adaptive(
        &self,
        context: &str,
        word_idx: usize,
    ) -> Option<ConfusablePrediction> {
        let key = WritingWellKey::Confusable {
            context: context.to_string(),
            word_idx,
        };
        if let Some(WritingWellLabel::ConfusableWord(label)) = self.episodic.lookup(&key) {
            return Some(ConfusablePrediction {
                label: label.clone(),
                confidence: 1.0,
            });
        }
        self.model.predict_confusable(context, word_idx)
    }

    /// Predict sentence-pair NLI with fast-path episodic override before neural inference.
    pub fn predict_nli_adaptive(&self, premise: &str, hypothesis: &str) -> NliPrediction {
        let key = WritingWellKey::NliPair {
            premise: premise.to_string(),
            hypothesis: hypothesis.to_string(),
        };
        if let Some(WritingWellLabel::NliRelation(label)) = self.episodic.lookup(&key) {
            let probs = match label {
                NliLabel::Entailment => [1.0, 0.0, 0.0],
                NliLabel::Contradiction => [0.0, 1.0, 0.0],
                NliLabel::Neutral => [0.0, 0.0, 1.0],
            };
            return NliPrediction {
                label: *label,
                probs,
            };
        }
        self.model.predict_nli(premise, hypothesis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tiny_model() -> Result<WritingWellMT, WritingWellError> {
        let d = 8usize;
        let d_ff = 16usize;
        let vocab_size = 8usize;
        let max_len = 16usize;
        let syn_dim = 4usize;

        let config_json = serde_json::json!({
            "vocab_size": vocab_size,
            "d_model": d,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": d_ff,
            "max_len": max_len,
            "gec_tags": ["KEEP", "FIX_3SG_VERB"],
            "confusable_classes": ["NONE", "there", "their"],
            "syn_dim": syn_dim,
            "nli_labels": ["entailment", "contradiction", "neutral"],
            "vocab": {
                "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                "there": 4, "is": 5, "a": 6, "bug": 7
            }
        });

        let specs: Vec<(&str, Vec<usize>)> = vec![
            ("tok_emb.weight", vec![vocab_size, d]),
            ("pos_emb.weight", vec![max_len, d]),
            ("emb_ln.weight", vec![d]),
            ("emb_ln.bias", vec![d]),
            ("blocks.0.ln1.weight", vec![d]),
            ("blocks.0.ln1.bias", vec![d]),
            ("blocks.0.qkv.weight", vec![3 * d, d]),
            ("blocks.0.qkv.bias", vec![3 * d]),
            ("blocks.0.proj.weight", vec![d, d]),
            ("blocks.0.proj.bias", vec![d]),
            ("blocks.0.ln2.weight", vec![d]),
            ("blocks.0.ln2.bias", vec![d]),
            ("blocks.0.fc1.weight", vec![d_ff, d]),
            ("blocks.0.fc1.bias", vec![d_ff]),
            ("blocks.0.fc2.weight", vec![d, d_ff]),
            ("blocks.0.fc2.bias", vec![d]),
            ("final_ln.weight", vec![d]),
            ("final_ln.bias", vec![d]),
            ("gec_head.weight", vec![2, d]),
            ("gec_head.bias", vec![2]),
            ("confusable_head.weight", vec![3, d]),
            ("confusable_head.bias", vec![3]),
            ("syn_proj.weight", vec![syn_dim, d]),
            ("syn_proj.bias", vec![syn_dim]),
            ("nli_head.weight", vec![3, d]),
            ("nli_head.bias", vec![3]),
        ];

        let mut header_map = serde_json::Map::new();
        let mut raw_data = Vec::new();
        for (name, shape) in specs {
            let elems: usize = shape.iter().product();
            let start = raw_data.len();
            for i in 0..elems {
                let val = ((i % 5) as f32 - 2.0) * 0.05;
                raw_data.extend_from_slice(&val.to_le_bytes());
            }
            let end = raw_data.len();
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
            .map_err(|e| WritingWellError::ModelLoad(e.to_string()))?;
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + raw_data.len());
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.extend_from_slice(&raw_data);

        let cfg_bytes = serde_json::to_vec(&config_json)
            .map_err(|e| WritingWellError::ModelLoad(e.to_string()))?;
        WritingWellMT::from_bytes(&cfg_bytes, &st_bytes)
    }

    #[test]
    fn fast_path_correction_and_poison_quarantine_work_end_to_end() -> Result<(), WritingWellError>
    {
        let model = build_tiny_model()?;
        let mut held = FrozenWritingBenchmark::new();
        held.freeze_sentence("Their is a frozen benchmark sentence.");

        let min_pending = NonZeroUsize::new(2).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("min_pending"),
        ))?;
        let min_samples = NonZeroU64::new(2).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("min_samples"),
        ))?;
        let denom = NonZeroU64::new(100).ok_or(WritingWellError::Continual(
            BclrError::InvalidConfig("denom"),
        ))?;
        let cb = CircuitBreakerConfig::new(min_samples, 40, denom)?;

        let mut adaptive =
            AdaptiveWritingModel::new("multitask-v1".to_string(), model, min_pending, cb, held);

        // 1. Frozen benchmark sentence is rejected (zero leakage).
        let leak = adaptive.record_correction(
            WritingWellKey::Confusable {
                context: "Their is a frozen benchmark sentence.".to_string(),
                word_idx: 0,
            },
            WritingWellLabel::ConfusableWord("there".to_string()),
            OracleSource::UserCorrection,
        );
        assert_eq!(
            leak,
            Err(WritingWellError::Continual(BclrError::HeldOutLeakage))
        );

        // 2. Valid correction applies immediately on the fast episodic path.
        let ctx = "There is a bug";
        let _ = adaptive.record_correction(
            WritingWellKey::Confusable {
                context: ctx.to_string(),
                word_idx: 0,
            },
            WritingWellLabel::ConfusableWord("there".to_string()),
            OracleSource::UserCorrection,
        )?;
        let pred = adaptive
            .predict_confusable_adaptive(ctx, 0)
            .ok_or_else(|| WritingWellError::ModelLoad("missing confusable pred".into()))?;
        assert_eq!(pred.label, "there");
        assert!((pred.confidence - 1.0).abs() < 1e-6);

        // 3. Conflicting correction quarantines the key (poison resistance).
        let _ = adaptive.record_correction(
            WritingWellKey::Confusable {
                context: ctx.to_string(),
                word_idx: 0,
            },
            WritingWellLabel::ConfusableWord("their".to_string()),
            OracleSource::UserCorrection,
        )?;
        assert_eq!(adaptive.runtime().ledger().conflicted_count(), 1);
        assert!(adaptive.episodic().is_empty());

        // 4. False-positive suppression + slow-path consolidation + rollback.
        let _ = adaptive.record_correction(
            WritingWellKey::GecSpan {
                context: "S-expressions parse cleanly.".to_string(),
                token: "S-expressions".to_string(),
            },
            WritingWellLabel::IgnoreFalsePositive,
            OracleSource::ExplicitLabel,
        )?;
        assert!(
            adaptive.is_suppressed_false_positive("S-expressions parse cleanly.", "S-expressions")
        );

        let train_eff = adaptive.on_idle()?;
        assert!(matches!(
            train_eff.first(),
            Some(Effect::StartTraining { run_id, .. }) if *run_id == RunId::new(1)
        ));

        let bench_eff = adaptive.complete_training(RunId::new(1), "multitask-v2".to_string())?;
        assert!(matches!(
            bench_eff.first(),
            Some(Effect::StartBenchmark { .. })
        ));

        let act_eff = adaptive.complete_benchmark(RunId::new(1), GateVerdict::Pass)?;
        assert!(matches!(
            act_eff.first(),
            Some(Effect::ActivateModel { model }) if model == "multitask-v2"
        ));
        assert_eq!(adaptive.active_model_id(), "multitask-v2");

        // Two consecutive rejections (2/2 = 100% > 40%) trigger automatic rollback.
        assert!(adaptive.record_online_feedback(false)?.is_empty());
        let rb_eff = adaptive.record_online_feedback(false)?;
        assert!(matches!(
            rb_eff.first(),
            Some(Effect::RollbackModel { to }) if to == "multitask-v1"
        ));
        assert_eq!(adaptive.active_model_id(), "multitask-v1");
        Ok(())
    }
}
