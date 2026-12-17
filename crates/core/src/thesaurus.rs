//! Embedded offline Princeton WordNet 3.0/3.1 thesaurus, antonym table,
//! hypernym links, and irregular morphological lemmatizer.
//!
//! All lexical data is compiled into `data/wordnet.tsv.zlib` (2.0 MiB, 74k+ synsets,
//! 63k+ English lemmas, 3.1k+ antonym pairs, 5.4k+ morphological exceptions) and
//! lazily inflated once via [`OnceLock`] into a compact, zero-copy flat arena
//! (~11 MiB total RAM, 5 contiguous allocations) so it fits comfortably inside
//! constrained WebAssembly and Cloudflare Workers memory budgets.

use std::collections::HashSet;
use std::io::Read;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;

use crate::model::{PosTag, SynonymEntry};

const WORDNET_ZLIB: &[u8] = include_bytes!("../data/wordnet.tsv.zlib");

/// Byte range `[start, end)` indexing into `WordNetIndex::raw`.
#[derive(Clone, Copy)]
struct StrSpan {
    start: u32,
    end: u32,
}

impl StrSpan {
    fn from_subslice(base: &str, sub: &str) -> Self {
        let base_ptr = base.as_ptr() as usize;
        let sub_ptr = sub.as_ptr() as usize;
        let start = sub_ptr.saturating_sub(base_ptr);
        let end = start.saturating_add(sub.len());
        Self {
            start: u32::try_from(start).unwrap_or(0),
            end: u32::try_from(end).unwrap_or(0),
        }
    }

    fn as_str(self, raw: &str) -> &str {
        raw.get(self.start as usize..self.end as usize)
            .unwrap_or("")
    }
}

struct SynsetRecord {
    id: u32,
    pos: PosTag,
    hypernym: Option<u32>,
    members: StrSpan,
    gloss: StrSpan,
}

struct WordNetIndex {
    raw: Box<str>,
    synsets: Box<[SynsetRecord]>,
    lemma_links: Box<[(StrSpan, u32)]>,
    unique_lemma_count: usize,
    antonyms: Box<[(StrSpan, StrSpan)]>,
    exceptions: Box<[(StrSpan, StrSpan)]>,
}

impl WordNetIndex {
    fn synset(&self, id: u32) -> Option<&SynsetRecord> {
        self.synsets
            .binary_search_by_key(&id, |rec| rec.id)
            .ok()
            .and_then(|idx| self.synsets.get(idx))
    }

    fn synset_ids(&self, lemma: &str) -> &[(StrSpan, u32)] {
        let raw = &self.raw;
        let start = self
            .lemma_links
            .partition_point(|(span, _)| span.as_str(raw) < lemma);
        let tail = self.lemma_links.get(start..).unwrap_or(&[]);
        let len = tail.partition_point(|(span, _)| span.as_str(raw) == lemma);
        tail.get(..len).unwrap_or(&[])
    }

    fn has_lemma(&self, lemma: &str) -> bool {
        !self.synset_ids(lemma).is_empty()
    }

    fn exception(&self, inflected: &str) -> Option<&str> {
        let raw = &self.raw;
        self.exceptions
            .binary_search_by(|(k, _)| k.as_str(raw).cmp(inflected))
            .ok()
            .and_then(|idx| self.exceptions.get(idx))
            .map(|(_, v)| v.as_str(raw))
    }

    fn antonyms_of(&self, lemma: &str) -> &[(StrSpan, StrSpan)] {
        let raw = &self.raw;
        let start = self
            .antonyms
            .partition_point(|(a, _)| a.as_str(raw) < lemma);
        let tail = self.antonyms.get(start..).unwrap_or(&[]);
        let len = tail.partition_point(|(a, _)| a.as_str(raw) == lemma);
        tail.get(..len).unwrap_or(&[])
    }

    fn members_iter<'a>(&'a self, rec: &SynsetRecord) -> impl Iterator<Item = &'a str> {
        rec.members
            .as_str(&self.raw)
            .split(',')
            .filter(|w| !w.is_empty())
    }

    fn gloss_str(&self, rec: &SynsetRecord) -> &str {
        rec.gloss.as_str(&self.raw)
    }
}

static WORDNET: OnceLock<WordNetIndex> = OnceLock::new();

fn parse_pos(code: &str) -> PosTag {
    match code {
        "n" => PosTag::Noun,
        "v" => PosTag::Verb,
        "a" => PosTag::Adjective,
        "r" => PosTag::Adverb,
        _ => PosTag::Other,
    }
}

fn load_wordnet() -> WordNetIndex {
    let mut decoder = ZlibDecoder::new(WORDNET_ZLIB);
    let mut raw_buf = String::with_capacity(8 * 1024 * 1024);
    let _ = decoder.read_to_string(&mut raw_buf);
    let raw: Box<str> = raw_buf.into_boxed_str();

    let mut synsets: Vec<SynsetRecord> = Vec::with_capacity(75_000);
    let mut lemma_links: Vec<(StrSpan, u32)> = Vec::with_capacity(145_000);
    let mut antonyms: Vec<(StrSpan, StrSpan)> = Vec::with_capacity(7_000);
    let mut exceptions: Vec<(StrSpan, StrSpan)> = Vec::with_capacity(6_000);

    for line in raw.lines() {
        let mut cols = line.split('\t');
        let Some(tag) = cols.next() else {
            continue;
        };
        match tag {
            "S" => {
                let (Some(id_s), Some(pos_s), Some(hyp_s), Some(words_s), Some(gloss_s)) = (
                    cols.next(),
                    cols.next(),
                    cols.next(),
                    cols.next(),
                    cols.next(),
                ) else {
                    continue;
                };
                let Ok(id) = id_s.parse::<u32>() else {
                    continue;
                };
                let hypernym = if hyp_s.is_empty() {
                    None
                } else {
                    hyp_s.parse::<u32>().ok()
                };
                for member in words_s.split(',').filter(|w| !w.is_empty()) {
                    lemma_links.push((StrSpan::from_subslice(&raw, member), id));
                }
                synsets.push(SynsetRecord {
                    id,
                    pos: parse_pos(pos_s),
                    hypernym,
                    members: StrSpan::from_subslice(&raw, words_s),
                    gloss: StrSpan::from_subslice(&raw, gloss_s),
                });
            }
            "A" => {
                if let (Some(w1), Some(w2)) = (cols.next(), cols.next()) {
                    let s1 = StrSpan::from_subslice(&raw, w1);
                    let s2 = StrSpan::from_subslice(&raw, w2);
                    antonyms.push((s1, s2));
                    antonyms.push((s2, s1));
                }
            }
            "E" => {
                if let (Some(inflected), Some(base)) = (cols.next(), cols.next()) {
                    exceptions.push((
                        StrSpan::from_subslice(&raw, inflected),
                        StrSpan::from_subslice(&raw, base),
                    ));
                }
            }
            _ => {}
        }
    }

    synsets.sort_unstable_by_key(|rec| rec.id);
    lemma_links.sort_unstable_by(|(a, id_a), (b, id_b)| {
        a.as_str(&raw)
            .cmp(b.as_str(&raw))
            .then_with(|| id_a.cmp(id_b))
    });
    antonyms.sort_unstable_by(|(a, _), (b, _)| a.as_str(&raw).cmp(b.as_str(&raw)));
    exceptions.sort_unstable_by(|(a, _), (b, _)| a.as_str(&raw).cmp(b.as_str(&raw)));

    let mut unique_lemma_count = 0usize;
    let mut prev: Option<&str> = None;
    for (span, _) in &lemma_links {
        let cur = span.as_str(&raw);
        if prev != Some(cur) {
            unique_lemma_count = unique_lemma_count.saturating_add(1);
            prev = Some(cur);
        }
    }

    WordNetIndex {
        raw,
        synsets: synsets.into_boxed_slice(),
        lemma_links: lemma_links.into_boxed_slice(),
        unique_lemma_count,
        antonyms: antonyms.into_boxed_slice(),
        exceptions: exceptions.into_boxed_slice(),
    }
}

fn index() -> &'static WordNetIndex {
    WORDNET.get_or_init(load_wordnet)
}

/// High-frequency basic English words (used to estimate advanced vocabulary ratio).
const BASIC_WORDS: &[&str] = &[
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say",
    "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so",
    "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like",
    "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some",
    "could", "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over",
    "think", "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us", "is", "are",
    "was", "were", "been", "has", "had", "does", "did", "very", "much", "many", "more", "big",
    "small", "bad", "old", "fast", "slow", "hard", "easy", "thing", "things", "really", "lot",
];

/// Return total number of unique lemmas indexed in the embedded WordNet database.
pub fn vocabulary_size() -> usize {
    index().unique_lemma_count
}

/// Normalize an English word token using WordNet's irregular exception table
/// and morphological suffix rules.
pub fn normalize_lemma(raw: &str) -> String {
    let lower = raw
        .trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase();
    if lower.is_empty() {
        return lower;
    }
    let idx = index();
    if let Some(base) = idx.exception(&lower) {
        return base.to_owned();
    }
    if idx.has_lemma(&lower) {
        return lower;
    }
    if lower.len() <= 3 {
        return lower;
    }
    if let Some(stem) = lower.strip_suffix("ies")
        && stem.len() >= 2
    {
        let cand = format!("{stem}y");
        if idx.has_lemma(&cand) {
            return cand;
        }
    }
    if let Some(stem) = lower.strip_suffix("ing")
        && stem.len() >= 3
    {
        let cand_e = format!("{stem}e");
        if idx.has_lemma(&cand_e) {
            return cand_e;
        }
        if idx.has_lemma(stem) {
            return stem.to_owned();
        }
        if stem.len() >= 4 {
            let bytes = stem.as_bytes();
            if bytes.last() == bytes.get(bytes.len().saturating_sub(2)) {
                let dedup = stem.get(..stem.len().saturating_sub(1)).unwrap_or(stem);
                if idx.has_lemma(dedup) {
                    return dedup.to_owned();
                }
            }
        }
    }
    if let Some(stem) = lower.strip_suffix("ed")
        && stem.len() >= 3
    {
        let cand_e = format!("{stem}e");
        if idx.has_lemma(&cand_e) {
            return cand_e;
        }
        if idx.has_lemma(stem) {
            return stem.to_owned();
        }
        if stem.len() >= 4 {
            let bytes = stem.as_bytes();
            if bytes.last() == bytes.get(bytes.len().saturating_sub(2)) {
                let dedup = stem.get(..stem.len().saturating_sub(1)).unwrap_or(stem);
                if idx.has_lemma(dedup) {
                    return dedup.to_owned();
                }
            }
        }
    }
    if let Some(stem) = lower.strip_suffix("es")
        && stem.len() >= 3
        && idx.has_lemma(stem)
    {
        return stem.to_owned();
    }
    if let Some(stem) = lower.strip_suffix('s')
        && !lower.ends_with("ss")
        && !lower.ends_with("us")
        && !lower.ends_with("is")
        && stem.len() >= 3
        && idx.has_lemma(stem)
    {
        return stem.to_owned();
    }
    lower
}

/// Return true if `word` appears in the embedded WordNet index.
pub fn has_synset(word: &str) -> bool {
    let norm = normalize_lemma(word);
    index().has_lemma(&norm)
}

/// Return the primary gloss for `word` (preferring `preferred_pos` when given).
pub fn lookup_definition(word: &str, preferred_pos: Option<PosTag>) -> Option<&'static str> {
    let idx = index();
    let norm = normalize_lemma(word);
    let links = idx.synset_ids(&norm);
    if links.is_empty() {
        return None;
    }
    if let Some(pos) = preferred_pos {
        for &(_, id) in links {
            if let Some(rec) = idx.synset(id)
                && rec.pos == pos
            {
                return Some(idx.gloss_str(rec));
            }
        }
    }
    links
        .first()
        .and_then(|&(_, id)| idx.synset(id))
        .map(|rec| idx.gloss_str(rec))
}

/// Look up synonyms for `word`, prioritizing senses matching `preferred_pos`.
pub fn lookup_synonyms(
    word: &str,
    preferred_pos: Option<PosTag>,
    limit: usize,
) -> Vec<SynonymEntry> {
    let idx = index();
    let norm = normalize_lemma(word);
    let links = idx.synset_ids(&norm);
    if links.is_empty() {
        return Vec::new();
    }

    let mut matching: Vec<&SynsetRecord> =
        links.iter().filter_map(|&(_, id)| idx.synset(id)).collect();

    if let Some(pos) = preferred_pos {
        matching.sort_by_key(|rec| usize::from(rec.pos != pos));
    }

    let mut results = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(norm);

    for rec in matching {
        let gloss = idx.gloss_str(rec);
        for member in idx.members_iter(rec) {
            if results.len() >= limit {
                return results;
            }
            if seen.insert(member.to_owned()) {
                results.push(SynonymEntry {
                    word: member.to_owned(),
                    pos: rec.pos,
                    gloss: gloss.to_owned(),
                });
            }
        }
    }

    // If direct synsets yielded fewer than `limit` items, fall back to direct hypernym lemmas.
    if results.len() < limit {
        for &(_, id) in links {
            let Some(rec) = idx.synset(id) else {
                continue;
            };
            let Some(hyp_id) = rec.hypernym else {
                continue;
            };
            let Some(hyp) = idx.synset(hyp_id) else {
                continue;
            };
            if let Some(pos) = preferred_pos
                && hyp.pos != pos
            {
                continue;
            }
            let gloss = idx.gloss_str(hyp);
            for member in idx.members_iter(hyp) {
                if results.len() >= limit {
                    return results;
                }
                if seen.insert(member.to_owned()) {
                    results.push(SynonymEntry {
                        word: member.to_owned(),
                        pos: hyp.pos,
                        gloss: gloss.to_owned(),
                    });
                }
            }
        }
    }

    results
}

/// Return true if two lemmas are identical, share a WordNet synset, or have a
/// direct hypernym/hyponym relation.
pub fn are_synonyms(a: &str, b: &str) -> bool {
    let na = normalize_lemma(a);
    let nb = normalize_lemma(b);
    if na == nb {
        return true;
    }
    let idx = index();
    let links_a = idx.synset_ids(&na);
    let links_b = idx.synset_ids(&nb);
    if links_a.is_empty() || links_b.is_empty() {
        return false;
    }

    let set_b: HashSet<u32> = links_b.iter().map(|&(_, id)| id).collect();
    for &(_, id_a) in links_a {
        if set_b.contains(&id_a) {
            return true;
        }
        if let Some(rec_a) = idx.synset(id_a)
            && let Some(hyp_a) = rec_a.hypernym
            && set_b.contains(&hyp_a)
        {
            return true;
        }
    }
    let set_a: HashSet<u32> = links_a.iter().map(|&(_, id)| id).collect();
    for &(_, id_b) in links_b {
        if let Some(rec_b) = idx.synset(id_b)
            && let Some(hyp_b) = rec_b.hypernym
            && set_a.contains(&hyp_b)
        {
            return true;
        }
    }
    false
}

/// Return true if two lemmas are known WordNet antonyms (directly or via shared synset).
pub fn are_antonyms(a: &str, b: &str) -> bool {
    let na = normalize_lemma(a);
    let nb = normalize_lemma(b);
    if na == nb {
        return false;
    }
    let idx = index();
    let raw = &idx.raw;
    if idx
        .antonyms_of(&na)
        .iter()
        .any(|&(_, ant)| ant.as_str(raw) == nb)
    {
        return true;
    }
    // Also check one-hop synonym-to-antonym expansion for direct synset members.
    for &(_, id) in idx.synset_ids(&na).iter().take(3) {
        if let Some(rec) = idx.synset(id) {
            for m in idx.members_iter(rec) {
                if idx
                    .antonyms_of(m)
                    .iter()
                    .any(|&(_, ant)| ant.as_str(raw) == nb)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Return true if `word` is in the high-frequency basic vocabulary tier.
pub fn is_basic_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    BASIC_WORDS.contains(&lower.as_str())
}

/// Return true if `word` is considered an advanced/academic content word.
pub fn is_advanced_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    lower.len() >= 7 && !is_basic_word(&lower)
}
