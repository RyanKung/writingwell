//! Pure-Rust, zero-external-ML-dependency multi-task Transformer inference.
//!
//! Loads `config.json` and `model.safetensors` exported by
//! `training/train_multitask.py` and runs all four task heads over one shared
//! Pre-Norm Transformer encoder:
//! 1. GEC token edit tagging (`predict_gec`)
//! 2. Confusable-word contextual disambiguation (`predict_confusable`)
//! 3. Contextual synonym reranking via L2-normalized cosine similarity (`rerank_synonyms`)
//! 4. Sentence-pair NLI / coherence classification (`predict_nli`)

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::WritingWellError;

const UNK_ID: usize = 1;
const CLS_ID: usize = 2;
const SEP_ID: usize = 3;
const LAYER_NORM_EPS: f32 = 1e-5;
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// NLI / coherence relation between two adjacent sentences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NliLabel {
    /// Hypothesis follows from or is supported by the premise.
    Entailment,
    /// Hypothesis directly contradicts the premise.
    Contradiction,
    /// Neither entailed nor contradicted.
    Neutral,
}

/// Configuration metadata exported in `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct MlConfig {
    /// Vocabulary size including special tokens (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`).
    pub vocab_size: usize,
    /// Hidden dimension of the shared Transformer encoder.
    pub d_model: usize,
    /// Number of attention heads per Transformer layer.
    pub n_heads: usize,
    /// Number of Pre-Norm Transformer blocks.
    pub n_layers: usize,
    /// Feed-forward intermediate width.
    pub d_ff: usize,
    /// Maximum supported token sequence length.
    pub max_len: usize,
    /// Ordered GEC edit tag vocabulary.
    pub gec_tags: Vec<String>,
    /// Ordered confusable-word class vocabulary.
    pub confusable_classes: Vec<String>,
    /// Output dimension of the L2-normalized synonym projection head.
    pub syn_dim: usize,
    /// Ordered NLI label names (`["entailment", "contradiction", "neutral"]`).
    pub nli_labels: Vec<String>,
    /// Lowercased token string to integer ID mapping.
    pub vocab: HashMap<String, usize>,
}

/// Single token-level GEC edit prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct GecPrediction {
    /// Lowercased input token.
    pub token: String,
    /// Predicted GEC edit tag (e.g. `"KEEP"`, `"FIX_3SG_VERB"`).
    pub tag: String,
    /// Softmax probability of the predicted tag in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Contextual confusable-word disambiguation result.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfusablePrediction {
    /// Predicted confusable class (e.g. `"there"`, `"their"`, `"they're"`).
    pub label: String,
    /// Softmax probability of the predicted class in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Scored synonym candidate returned by [`WritingWellMT::rerank_synonyms`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedSynonym {
    /// Candidate synonym word.
    pub word: String,
    /// Candidate gloss / definition text.
    pub gloss: String,
    /// Cosine similarity between contextual token vector and gloss vector.
    pub score: f32,
}

/// Sentence-pair NLI classification result for Prolog fact injection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NliPrediction {
    /// Predicted relation (`Entailment`, `Contradiction`, or `Neutral`).
    pub label: NliLabel,
    /// Softmax probabilities ordered `[entailment, contradiction, neutral]`.
    pub probs: [f32; 3],
}

#[derive(Debug, Clone)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct SafeTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Debug, Clone)]
struct LinearWeights {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Debug, Clone)]
struct TransformerBlockWeights {
    ln1: LayerNormWeights,
    qkv: LinearWeights,
    proj: LinearWeights,
    ln2: LayerNormWeights,
    fc1: LinearWeights,
    fc2: LinearWeights,
}

/// Pure-Rust multi-task Transformer model (`WritingWellMT`).
#[derive(Debug, Clone)]
pub struct WritingWellMT {
    config: MlConfig,
    tok_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    emb_ln: LayerNormWeights,
    blocks: Vec<TransformerBlockWeights>,
    final_ln: LayerNormWeights,
    gec_head: LinearWeights,
    confusable_head: LinearWeights,
    syn_proj: LinearWeights,
    nli_head: LinearWeights,
}

/// Deterministic tokenizer matching `training/data.py`:
/// `[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]`, lowercased.
pub fn tokenize_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            let mut word = String::new();
            word.push(ch.to_ascii_lowercase());
            while let Some(&next) = chars.peek() {
                if next.is_ascii_alphanumeric() {
                    word.push(next.to_ascii_lowercase());
                    let _ = chars.next();
                } else {
                    break;
                }
            }
            if chars.peek() == Some(&'\'') {
                let mut lookahead = chars.clone();
                let _ = lookahead.next();
                if lookahead.peek().is_some_and(char::is_ascii_alphabetic) {
                    let _ = chars.next();
                    word.push('\'');
                    while let Some(&next) = chars.peek() {
                        if next.is_ascii_alphabetic() {
                            word.push(next.to_ascii_lowercase());
                            let _ = chars.next();
                        } else {
                            break;
                        }
                    }
                }
            }
            tokens.push(word);
        } else {
            tokens.push(ch.to_lowercase().to_string());
        }
    }

    tokens
}

fn parse_safetensors_f32(bytes: &[u8]) -> Result<HashMap<String, Tensor>, WritingWellError> {
    let len_bytes = bytes.get(0..8).ok_or_else(|| {
        WritingWellError::ModelLoad("safetensors file shorter than 8 bytes".into())
    })?;
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(len_bytes);
    let header_len = usize::try_from(u64::from_le_bytes(len_arr))
        .map_err(|_| WritingWellError::ModelLoad("safetensors header length overflow".into()))?;

    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| WritingWellError::ModelLoad("safetensors header offset overflow".into()))?;
    let header_slice = bytes
        .get(8..data_start)
        .ok_or_else(|| WritingWellError::ModelLoad("safetensors header truncated".into()))?;

    let raw_header: HashMap<String, serde_json::Value> = serde_json::from_slice(header_slice)
        .map_err(|e| {
            WritingWellError::ModelLoad(format!("invalid safetensors header JSON: {e}"))
        })?;

    let mut tensors = HashMap::with_capacity(raw_header.len());
    for (name, val) in raw_header {
        if name == "__metadata__" {
            continue;
        }
        let entry: SafeTensorEntry = serde_json::from_value(val).map_err(|e| {
            WritingWellError::ModelLoad(format!("invalid tensor metadata for '{name}': {e}"))
        })?;
        if entry.dtype != "F32" {
            return Err(WritingWellError::ModelLoad(format!(
                "unsupported dtype '{}' for tensor '{name}' (expected F32)",
                entry.dtype
            )));
        }
        let [rel_start, rel_end] = entry.data_offsets;
        if rel_start > rel_end || (rel_end - rel_start) % 4 != 0 {
            return Err(WritingWellError::ModelLoad(format!(
                "invalid byte offsets [{rel_start}, {rel_end}] for tensor '{name}'"
            )));
        }
        let abs_start = data_start.checked_add(rel_start).ok_or_else(|| {
            WritingWellError::ModelLoad(format!("offset overflow for tensor '{name}'"))
        })?;
        let abs_end = data_start.checked_add(rel_end).ok_or_else(|| {
            WritingWellError::ModelLoad(format!("offset overflow for tensor '{name}'"))
        })?;
        let raw = bytes.get(abs_start..abs_end).ok_or_else(|| {
            WritingWellError::ModelLoad(format!("truncated data for tensor '{name}'"))
        })?;

        let expected_elems = entry.shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                WritingWellError::ModelLoad(format!("shape product overflow for tensor '{name}'"))
            })
        })?;
        if expected_elems != raw.len() / 4 {
            return Err(WritingWellError::ModelLoad(format!(
                "tensor '{name}' element count mismatch: shape expects {expected_elems}, buffer has {}",
                raw.len() / 4
            )));
        }

        let mut data = Vec::with_capacity(expected_elems);
        for chunk in raw.chunks_exact(4) {
            let mut b = [0u8; 4];
            b.copy_from_slice(chunk);
            data.push(f32::from_le_bytes(b));
        }
        tensors.insert(
            name,
            Tensor {
                shape: entry.shape,
                data,
            },
        );
    }

    Ok(tensors)
}

fn take_tensor(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, WritingWellError> {
    let t = tensors
        .remove(name)
        .ok_or_else(|| WritingWellError::ModelLoad(format!("missing tensor '{name}'")))?;
    if t.shape.as_slice() != expected_shape {
        return Err(WritingWellError::ModelLoad(format!(
            "tensor '{name}' shape mismatch: expected {:?}, got {:?}",
            expected_shape, t.shape
        )));
    }
    Ok(t.data)
}

fn take_layer_norm(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    dim: usize,
) -> Result<LayerNormWeights, WritingWellError> {
    let weight = take_tensor(tensors, &format!("{prefix}.weight"), &[dim])?;
    let bias = take_tensor(tensors, &format!("{prefix}.bias"), &[dim])?;
    Ok(LayerNormWeights { weight, bias })
}

fn take_linear(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<LinearWeights, WritingWellError> {
    let weight = take_tensor(tensors, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let bias = take_tensor(tensors, &format!("{prefix}.bias"), &[out_dim])?;
    Ok(LinearWeights {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

fn layer_norm_vec(x: &[f32], ln: &LayerNormWeights) -> Vec<f32> {
    let dim = x.len();
    if dim == 0 {
        return Vec::new();
    }
    let denom = dim as f32;
    let mean = x.iter().copied().sum::<f32>() / denom;
    let var = x
        .iter()
        .map(|&v| {
            let diff = v - mean;
            diff * diff
        })
        .sum::<f32>()
        / denom;
    let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();

    x.iter()
        .zip(ln.weight.iter().zip(ln.bias.iter()))
        .map(|(&v, (&w, &b))| (v - mean) * inv_std * w + b)
        .collect()
}

fn linear_vec(x: &[f32], lin: &LinearWeights) -> Vec<f32> {
    let mut out = Vec::with_capacity(lin.out_dim);
    for (row_idx, &bias) in lin.bias.iter().enumerate() {
        let start = row_idx.saturating_mul(lin.in_dim);
        let end = start.saturating_add(lin.in_dim);
        let dot = lin.weight.get(start..end).map_or(0.0, |row| {
            row.iter().zip(x.iter()).map(|(&w, &v)| w * v).sum()
        });
        out.push(dot + bias);
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f32;
    for &v in logits {
        let e = (v - max_val).exp();
        sum += e;
        exps.push(e);
    }
    if sum <= 0.0 {
        return vec![0.0; logits.len()];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|&x| x / norm).collect()
}

fn argmax_prob(logits: &[f32]) -> Option<(usize, f32)> {
    let probs = softmax(logits);
    let mut best_idx = None;
    let mut best_p = f32::NEG_INFINITY;
    for (idx, &p) in probs.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best_idx = Some(idx);
        }
    }
    best_idx.map(|idx| (idx, best_p))
}

impl WritingWellMT {
    /// Load a `WritingWellMT` model from raw `config.json` and `model.safetensors` bytes.
    ///
    /// Compatible with native targets and `wasm32-unknown-unknown` (no filesystem I/O).
    pub fn from_bytes(
        config_json: &[u8],
        safetensors_bytes: &[u8],
    ) -> Result<Self, WritingWellError> {
        let config: MlConfig = serde_json::from_slice(config_json)
            .map_err(|e| WritingWellError::ModelLoad(format!("invalid config.json: {e}")))?;

        if config.d_model == 0
            || config.n_heads == 0
            || !config.d_model.is_multiple_of(config.n_heads)
        {
            return Err(WritingWellError::ModelLoad(format!(
                "invalid transformer dimensions: d_model={}, n_heads={}",
                config.d_model, config.n_heads
            )));
        }
        if config.max_len < 3 {
            return Err(WritingWellError::ModelLoad(format!(
                "max_len must be >= 3, got {}",
                config.max_len
            )));
        }

        let mut tensors = parse_safetensors_f32(safetensors_bytes)?;
        let d = config.d_model;

        let tok_emb = take_tensor(&mut tensors, "tok_emb.weight", &[config.vocab_size, d])?;
        let pos_emb = take_tensor(&mut tensors, "pos_emb.weight", &[config.max_len, d])?;
        let emb_ln = take_layer_norm(&mut tensors, "emb_ln", d)?;

        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let p = format!("blocks.{i}");
            blocks.push(TransformerBlockWeights {
                ln1: take_layer_norm(&mut tensors, &format!("{p}.ln1"), d)?,
                qkv: take_linear(&mut tensors, &format!("{p}.qkv"), d, 3 * d)?,
                proj: take_linear(&mut tensors, &format!("{p}.proj"), d, d)?,
                ln2: take_layer_norm(&mut tensors, &format!("{p}.ln2"), d)?,
                fc1: take_linear(&mut tensors, &format!("{p}.fc1"), d, config.d_ff)?,
                fc2: take_linear(&mut tensors, &format!("{p}.fc2"), config.d_ff, d)?,
            });
        }

        let final_ln = take_layer_norm(&mut tensors, "final_ln", d)?;
        let gec_head = take_linear(&mut tensors, "gec_head", d, config.gec_tags.len())?;
        let confusable_head = take_linear(
            &mut tensors,
            "confusable_head",
            d,
            config.confusable_classes.len(),
        )?;
        let syn_proj = take_linear(&mut tensors, "syn_proj", d, config.syn_dim)?;
        let nli_head = take_linear(&mut tensors, "nli_head", d, config.nli_labels.len())?;

        Ok(Self {
            config,
            tok_emb,
            pos_emb,
            emb_ln,
            blocks,
            final_ln,
            gec_head,
            confusable_head,
            syn_proj,
            nli_head,
        })
    }

    /// Load a `WritingWellMT` model from a directory containing `config.json` and `model.safetensors`.
    pub fn from_dir(dir: &Path) -> Result<Self, WritingWellError> {
        let cfg_bytes = std::fs::read(dir.join("config.json"))
            .map_err(|e| WritingWellError::ModelLoad(format!("failed to read config.json: {e}")))?;
        let st_bytes = std::fs::read(dir.join("model.safetensors")).map_err(|e| {
            WritingWellError::ModelLoad(format!("failed to read model.safetensors: {e}"))
        })?;
        Self::from_bytes(&cfg_bytes, &st_bytes)
    }

    /// Access the loaded model configuration.
    pub fn config(&self) -> &MlConfig {
        &self.config
    }

    fn token_id(&self, token: &str) -> usize {
        self.config.vocab.get(token).copied().unwrap_or(UNK_ID)
    }

    fn encode_single_ids(&self, text: &str) -> (Vec<usize>, Vec<String>) {
        let mut words = tokenize_words(text);
        let limit = self.config.max_len.saturating_sub(2);
        words.truncate(limit);
        let mut ids = Vec::with_capacity(words.len() + 2);
        ids.push(CLS_ID);
        for w in &words {
            ids.push(self.token_id(w));
        }
        ids.push(SEP_ID);
        (ids, words)
    }

    fn encode_pair_ids(&self, text_a: &str, text_b: &str) -> Vec<usize> {
        let budget = self.config.max_len.saturating_sub(3);
        let mut a_words = tokenize_words(text_a);
        a_words.truncate(budget / 2);
        let mut b_words = tokenize_words(text_b);
        b_words.truncate(budget.saturating_sub(a_words.len()));

        let mut ids = Vec::with_capacity(a_words.len() + b_words.len() + 3);
        ids.push(CLS_ID);
        for w in &a_words {
            ids.push(self.token_id(w));
        }
        ids.push(SEP_ID);
        for w in &b_words {
            ids.push(self.token_id(w));
        }
        ids.push(SEP_ID);
        ids
    }

    fn encode_hidden(&self, ids: &[usize]) -> Vec<Vec<f32>> {
        let d = self.config.d_model;
        let seq_len = ids.len().min(self.config.max_len);
        let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(seq_len);

        for (pos, &tok_id) in ids.iter().take(seq_len).enumerate() {
            let clamped_id = if tok_id < self.config.vocab_size {
                tok_id
            } else {
                UNK_ID
            };
            let t_start = clamped_id.saturating_mul(d);
            let p_start = pos.saturating_mul(d);
            let mut sum = vec![0.0_f32; d];
            if let (Some(t_slice), Some(p_slice)) = (
                self.tok_emb.get(t_start..t_start.saturating_add(d)),
                self.pos_emb.get(p_start..p_start.saturating_add(d)),
            ) {
                for ((dst, &tv), &pv) in sum.iter_mut().zip(t_slice.iter()).zip(p_slice.iter()) {
                    *dst = tv + pv;
                }
            }
            hidden.push(layer_norm_vec(&sum, &self.emb_ln));
        }

        let n_heads = self.config.n_heads;
        let head_dim = d / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for block in &self.blocks {
            // 1. Pre-Norm Multi-Head Self-Attention
            let qkvs: Vec<Vec<f32>> = hidden
                .iter()
                .map(|x| linear_vec(&layer_norm_vec(x, &block.ln1), &block.qkv))
                .collect();

            let mut attn_outputs: Vec<Vec<f32>> = vec![vec![0.0_f32; d]; seq_len];
            for h in 0..n_heads {
                let h_off = h.saturating_mul(head_dim);
                let q_start = h_off;
                let k_start = d.saturating_add(h_off);
                let v_start = (2 * d).saturating_add(h_off);

                for (i, qkv_i) in qkvs.iter().enumerate() {
                    let Some(q_vec) = qkv_i.get(q_start..q_start.saturating_add(head_dim)) else {
                        continue;
                    };
                    let mut scores = Vec::with_capacity(seq_len);
                    for qkv_j in &qkvs {
                        let dot = qkv_j.get(k_start..k_start.saturating_add(head_dim)).map_or(
                            0.0,
                            |k_vec| {
                                q_vec
                                    .iter()
                                    .zip(k_vec.iter())
                                    .map(|(&a, &b)| a * b)
                                    .sum::<f32>()
                            },
                        );
                        scores.push(dot * scale);
                    }
                    let weights = softmax(&scores);

                    if let Some(out_i) = attn_outputs.get_mut(i)
                        && let Some(dst_head) = out_i.get_mut(h_off..h_off.saturating_add(head_dim))
                    {
                        for (&w, qkv_j) in weights.iter().zip(qkvs.iter()) {
                            if let Some(v_vec) =
                                qkv_j.get(v_start..v_start.saturating_add(head_dim))
                            {
                                for (dst, &vv) in dst_head.iter_mut().zip(v_vec.iter()) {
                                    *dst += w * vv;
                                }
                            }
                        }
                    }
                }
            }

            for (x_i, attn_i) in hidden.iter_mut().zip(attn_outputs.iter()) {
                let projected = linear_vec(attn_i, &block.proj);
                for (dst, &delta) in x_i.iter_mut().zip(projected.iter()) {
                    *dst += delta;
                }
            }

            // 2. Pre-Norm FFN with tanh-approximated GELU
            for x_i in &mut hidden {
                let h2 = layer_norm_vec(x_i, &block.ln2);
                let mut ff = linear_vec(&h2, &block.fc1);
                for v in &mut ff {
                    *v = gelu_tanh(*v);
                }
                let ff_out = linear_vec(&ff, &block.fc2);
                for (dst, &delta) in x_i.iter_mut().zip(ff_out.iter()) {
                    *dst += delta;
                }
            }
        }

        hidden
            .iter()
            .map(|x| layer_norm_vec(x, &self.final_ln))
            .collect()
    }

    /// Raw GEC head logits for every encoded sequence position (including `[CLS]` and `[SEP]`).
    pub fn forward_gec_logits(&self, text: &str) -> Vec<Vec<f32>> {
        let (ids, _) = self.encode_single_ids(text);
        self.encode_hidden(&ids)
            .iter()
            .map(|h| linear_vec(h, &self.gec_head))
            .collect()
    }

    /// Raw confusable head logits for every encoded sequence position.
    pub fn forward_confusable_logits(&self, text: &str) -> Vec<Vec<f32>> {
        let (ids, _) = self.encode_single_ids(text);
        self.encode_hidden(&ids)
            .iter()
            .map(|h| linear_vec(h, &self.confusable_head))
            .collect()
    }

    /// L2-normalized synonym projection vector at sequence position `seq_pos` (0 = `[CLS]`).
    pub fn forward_syn_vec(&self, text: &str, seq_pos: usize) -> Option<Vec<f32>> {
        let (ids, _) = self.encode_single_ids(text);
        let hidden = self.encode_hidden(&ids);
        let h = hidden.get(seq_pos)?;
        Some(l2_normalize(&linear_vec(h, &self.syn_proj)))
    }

    /// Raw NLI logits `[entailment, contradiction, neutral]` for `(premise, hypothesis)`.
    pub fn forward_nli_logits(&self, premise: &str, hypothesis: &str) -> Vec<f32> {
        let ids = self.encode_pair_ids(premise, hypothesis);
        let hidden = self.encode_hidden(&ids);
        hidden
            .first()
            .map_or_else(Vec::new, |cls| linear_vec(cls, &self.nli_head))
    }

    /// Task 1: Predict per-token GEC edit tags for `text`.
    pub fn predict_gec(&self, text: &str) -> Vec<GecPrediction> {
        let (ids, words) = self.encode_single_ids(text);
        let hidden = self.encode_hidden(&ids);
        let mut results = Vec::with_capacity(words.len());
        for (idx, word) in words.into_iter().enumerate() {
            let Some(h) = hidden.get(idx.saturating_add(1)) else {
                break;
            };
            let logits = linear_vec(h, &self.gec_head);
            if let Some((tag_idx, confidence)) = argmax_prob(&logits)
                && let Some(tag) = self.config.gec_tags.get(tag_idx)
            {
                results.push(GecPrediction {
                    token: word,
                    tag: tag.clone(),
                    confidence,
                });
            }
        }
        results
    }

    /// Task 2: Disambiguate the confusable word at 0-based `word_idx` in `text`.
    pub fn predict_confusable(&self, text: &str, word_idx: usize) -> Option<ConfusablePrediction> {
        let (ids, words) = self.encode_single_ids(text);
        if word_idx >= words.len() {
            return None;
        }
        let hidden = self.encode_hidden(&ids);
        let h = hidden.get(word_idx.saturating_add(1))?;
        let logits = linear_vec(h, &self.confusable_head);
        let (cls_idx, confidence) = argmax_prob(&logits)?;
        let label = self.config.confusable_classes.get(cls_idx)?.clone();
        Some(ConfusablePrediction { label, confidence })
    }

    /// Task 3: Rerank candidate `(word, gloss)` synonyms by contextual cosine similarity.
    pub fn rerank_synonyms(
        &self,
        context: &str,
        word_idx: usize,
        candidates: &[(&str, &str)],
    ) -> Vec<RankedSynonym> {
        let Some(ctx_vec) = self.forward_syn_vec(context, word_idx.saturating_add(1)) else {
            return Vec::new();
        };
        let mut ranked = Vec::with_capacity(candidates.len());
        for &(word, gloss) in candidates {
            let score = self.forward_syn_vec(gloss, 0).map_or(0.0, |g_vec| {
                ctx_vec
                    .iter()
                    .zip(g_vec.iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
            });
            ranked.push(RankedSynonym {
                word: word.to_string(),
                gloss: gloss.to_string(),
                score,
            });
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        ranked
    }

    /// Task 4: Classify `(premise, hypothesis)` for Prolog `entails/3` and `contradicts/3`.
    pub fn predict_nli(&self, premise: &str, hypothesis: &str) -> NliPrediction {
        let logits = self.forward_nli_logits(premise, hypothesis);
        let probs_vec = softmax(&logits);
        let probs = [
            probs_vec.first().copied().unwrap_or(0.0),
            probs_vec.get(1).copied().unwrap_or(0.0),
            probs_vec.get(2).copied().unwrap_or(0.0),
        ];
        let best_idx = argmax_prob(&logits).map_or(2, |(idx, _)| idx);
        let label = match self.config.nli_labels.get(best_idx).map(String::as_str) {
            Some("entailment") => NliLabel::Entailment,
            Some("contradiction") => NliLabel::Contradiction,
            _ => NliLabel::Neutral,
        };
        NliPrediction { label, probs }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde::Deserialize;

    use super::*;

    #[derive(Deserialize)]
    struct ParityFixture {
        single_text: String,
        gec_logits_tok2: Vec<f32>,
        conf_logits_tok1: Vec<f32>,
        syn_vec_tok2: Vec<f32>,
        pair_a: String,
        pair_b: String,
        nli_logits: Vec<f32>,
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, WritingWellError> {
        if a.len() != b.len() {
            return Err(WritingWellError::ModelLoad(format!(
                "parity length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        Ok(diff)
    }

    #[test]
    fn tokenizer_matches_python_regex_contract() {
        assert_eq!(
            tokenize_words("They're checking it's cache, isn't it?"),
            vec![
                "they're", "checking", "it's", "cache", ",", "isn't", "it", "?"
            ]
        );
        assert_eq!(
            tokenize_words("S-expressions & 'quoted'."),
            vec!["s", "-", "expressions", "&", "'", "quoted", "'", "."]
        );
    }

    #[test]
    fn safetensors_rejects_truncated_input() {
        let err = parse_safetensors_f32(&[1, 2, 3]);
        assert!(err.is_err());
    }

    #[test]
    fn synthetic_safetensors_roundtrip_runs_all_four_heads() -> Result<(), WritingWellError> {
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
                "he": 4, "go": 5, "fast": 6, "rapid": 7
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
                let val = ((i % 7) as f32 - 3.0) * 0.05;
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
        let model = WritingWellMT::from_bytes(&cfg_bytes, &st_bytes)?;

        assert_eq!(model.predict_gec("He go").len(), 2);
        assert!(model.predict_confusable("He go", 1).is_some());
        assert_eq!(
            model
                .rerank_synonyms("He go fast", 2, &[("rapid", "rapid")])
                .len(),
            1
        );
        let nli = model.predict_nli("He go", "He go");
        let sum: f32 = nli.probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn pytorch_to_rust_numerical_parity_and_all_four_heads() -> Result<(), WritingWellError> {
        let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/multitask-v1");
        if !model_dir.join("model.safetensors").exists() {
            return Ok(());
        }

        let model = WritingWellMT::from_dir(&model_dir)?;
        let parity_bytes = std::fs::read(model_dir.join("parity.json"))
            .map_err(|e| WritingWellError::ModelLoad(e.to_string()))?;
        let parity: ParityFixture = serde_json::from_slice(&parity_bytes)
            .map_err(|e| WritingWellError::ModelLoad(e.to_string()))?;

        // 1. Exact numerical parity against PyTorch CPU float32 outputs (< 1e-4)
        let gec_all = model.forward_gec_logits(&parity.single_text);
        let gec_tok2 = gec_all
            .get(2)
            .ok_or_else(|| WritingWellError::ModelLoad("missing gec tok 2".into()))?;
        let gec_diff = max_abs_diff(gec_tok2, &parity.gec_logits_tok2)?;
        assert!(gec_diff < 1e-4, "GEC parity diff too large: {gec_diff}");

        let conf_all = model.forward_confusable_logits(&parity.single_text);
        let conf_tok1 = conf_all
            .get(1)
            .ok_or_else(|| WritingWellError::ModelLoad("missing conf tok 1".into()))?;
        let conf_diff = max_abs_diff(conf_tok1, &parity.conf_logits_tok1)?;
        assert!(
            conf_diff < 1e-4,
            "Confusable parity diff too large: {conf_diff}"
        );

        let syn_tok2 = model
            .forward_syn_vec(&parity.single_text, 2)
            .ok_or_else(|| WritingWellError::ModelLoad("missing syn vec tok 2".into()))?;
        let syn_diff = max_abs_diff(&syn_tok2, &parity.syn_vec_tok2)?;
        assert!(syn_diff < 1e-4, "Synonym parity diff too large: {syn_diff}");

        let nli_logits = model.forward_nli_logits(&parity.pair_a, &parity.pair_b);
        let nli_diff = max_abs_diff(&nli_logits, &parity.nli_logits)?;
        assert!(nli_diff < 1e-4, "NLI parity diff too large: {nli_diff}");

        let t0 = std::time::Instant::now();
        let iters = 200u32;
        for _ in 0..iters {
            let _ = model.predict_gec("He go to school every morning.");
        }
        let avg_us = t0.elapsed().as_micros() / u128::from(iters);
        println!(
            "parity max_abs_diff: gec={gec_diff:.2e} conf={conf_diff:.2e} syn={syn_diff:.2e} nli={nli_diff:.2e} | avg_gec_latency={avg_us}us"
        );

        // 2. End-to-end semantic sanity checks across all 4 heads
        let gec = model.predict_gec("He go to school every morning.");
        let go_pred = gec
            .get(1)
            .ok_or_else(|| WritingWellError::ModelLoad("missing word 1".into()))?;
        assert_eq!(go_pred.token, "go");
        assert_eq!(go_pred.tag, "FIX_3SG_VERB");

        let conf = model
            .predict_confusable("Caching has a large affect on latency.", 4)
            .ok_or_else(|| WritingWellError::ModelLoad("missing confusable pred".into()))?;
        assert_eq!(conf.label, "effect");

        let ranked = model.rerank_synonyms(
            "He runs fast during the race.",
            2,
            &[
                ("starve", "abstaining from food"),
                ("quickly", "quickly with high speed"),
            ],
        );
        let top_syn = ranked
            .first()
            .ok_or_else(|| WritingWellError::ModelLoad("empty synonym ranking".into()))?;
        assert_eq!(top_syn.word, "quickly");

        let nli_contra = model.predict_nli(
            "Caching reduces latency.",
            "Caching does not reduce latency.",
        );
        assert_eq!(nli_contra.label, NliLabel::Contradiction);

        let nli_entail = model.predict_nli(
            "Every test passed without errors.",
            "The test suite succeeded.",
        );
        assert_eq!(nli_entail.label, NliLabel::Entailment);

        Ok(())
    }
}
