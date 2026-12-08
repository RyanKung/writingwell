//! Embedded offline Princeton WordNet 3.0/3.1 thesaurus, antonym table,
//! hypernym links, and irregular morphological lemmatizer.
//!
//! All lexical data is compiled into `data/wordnet.tsv.zlib` (2.0 MiB, 74k+ synsets,
//! 63k+ English lemmas, 3.1k+ antonym pairs, 5.4k+ morphological exceptions) and
//! lazily inflated once via [`OnceLock`], requiring zero external files on native
//! FFI, Emacs dynamic modules, and WebAssembly.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;

use crate::model::{PosTag, SynonymEntry};

const WORDNET_ZLIB: &[u8] = include_bytes!("../data/wordnet.tsv.zlib");

struct SynsetRecord {
    pos: PosTag,
    hypernym: Option<u32>,
    members: Vec<String>,
    gloss: String,
}

struct WordNetIndex {
    synsets: HashMap<u32, SynsetRecord>,
    lemma_to_synsets: HashMap<String, Vec<u32>>,
    antonyms: HashMap<String, Vec<String>>,
    exceptions: HashMap<String, String>,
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
    let mut raw = String::new();
    let _ = decoder.read_to_string(&mut raw);

    let mut synsets: HashMap<u32, SynsetRecord> = HashMap::with_capacity(75_000);
    let mut lemma_to_synsets: HashMap<String, Vec<u32>> = HashMap::with_capacity(65_000);
    let mut antonyms: HashMap<String, Vec<String>> = HashMap::with_capacity(4_000);
    let mut exceptions: HashMap<String, String> = HashMap::with_capacity(6_000);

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
                let members: Vec<String> = words_s
                    .split(',')
                    .filter(|w| !w.is_empty())
                    .map(str::to_owned)
                    .collect();
                for member in &members {
                    lemma_to_synsets.entry(member.clone()).or_default().push(id);
                }
                synsets.insert(
                    id,
                    SynsetRecord {
                        pos: parse_pos(pos_s),
                        hypernym,
                        members,
                        gloss: gloss_s.to_owned(),
                    },
                );
            }
            "A" => {
                if let (Some(w1), Some(w2)) = (cols.next(), cols.next()) {
                    antonyms
                        .entry(w1.to_owned())
                        .or_default()
                        .push(w2.to_owned());
                    antonyms
                        .entry(w2.to_owned())
                        .or_default()
                        .push(w1.to_owned());
                }
            }
            "E" => {
                if let (Some(inflected), Some(base)) = (cols.next(), cols.next()) {
                    exceptions.insert(inflected.to_owned(), base.to_owned());
                }
            }
            _ => {}
        }
    }

    WordNetIndex {
        synsets,
        lemma_to_synsets,
        antonyms,
        exceptions,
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
    index().lemma_to_synsets.len()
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
    if let Some(base) = idx.exceptions.get(&lower) {
        return base.clone();
    }
    if idx.lemma_to_synsets.contains_key(&lower) {
        return lower;
    }
    if lower.len() <= 3 {
        return lower;
    }
    if let Some(stem) = lower.strip_suffix("ies")
        && stem.len() >= 2
    {
        let cand = format!("{stem}y");
        if idx.lemma_to_synsets.contains_key(&cand) {
            return cand;
        }
    }
    if let Some(stem) = lower.strip_suffix("ing")
        && stem.len() >= 3
    {
        let cand_e = format!("{stem}e");
        if idx.lemma_to_synsets.contains_key(&cand_e) {
            return cand_e;
        }
        if idx.lemma_to_synsets.contains_key(stem) {
            return stem.to_owned();
        }
        if stem.len() >= 4 {
            let bytes = stem.as_bytes();
            if bytes.last() == bytes.get(bytes.len().saturating_sub(2)) {
                let dedup = stem.get(..stem.len().saturating_sub(1)).unwrap_or(stem);
                if idx.lemma_to_synsets.contains_key(dedup) {
                    return dedup.to_owned();
                }
            }
        }
    }
    if let Some(stem) = lower.strip_suffix("ed")
        && stem.len() >= 3
    {
        let cand_e = format!("{stem}e");
        if idx.lemma_to_synsets.contains_key(&cand_e) {
            return cand_e;
        }
        if idx.lemma_to_synsets.contains_key(stem) {
            return stem.to_owned();
        }
        if stem.len() >= 4 {
            let bytes = stem.as_bytes();
            if bytes.last() == bytes.get(bytes.len().saturating_sub(2)) {
                let dedup = stem.get(..stem.len().saturating_sub(1)).unwrap_or(stem);
                if idx.lemma_to_synsets.contains_key(dedup) {
                    return dedup.to_owned();
                }
            }
        }
    }
    if let Some(stem) = lower.strip_suffix("es")
        && stem.len() >= 3
        && idx.lemma_to_synsets.contains_key(stem)
    {
        return stem.to_owned();
    }
    if let Some(stem) = lower.strip_suffix('s')
        && !lower.ends_with("ss")
        && !lower.ends_with("us")
        && !lower.ends_with("is")
        && stem.len() >= 3
        && idx.lemma_to_synsets.contains_key(stem)
    {
        return stem.to_owned();
    }
    lower
}

/// Return true if `word` appears in the embedded WordNet index.
pub fn has_synset(word: &str) -> bool {
    let norm = normalize_lemma(word);
    index().lemma_to_synsets.contains_key(&norm)
}

/// Return the primary gloss for `word` (preferring `preferred_pos` when given).
pub fn lookup_definition(word: &str, preferred_pos: Option<PosTag>) -> Option<&'static str> {
    let idx = index();
    let norm = normalize_lemma(word);
    let ids = idx.lemma_to_synsets.get(&norm)?;
    if let Some(pos) = preferred_pos {
        for id in ids {
            if let Some(rec) = idx.synsets.get(id)
                && rec.pos == pos
            {
                return Some(rec.gloss.as_str());
            }
        }
    }
    ids.first()
        .and_then(|id| idx.synsets.get(id))
        .map(|rec| rec.gloss.as_str())
}

/// Look up synonyms for `word`, prioritizing senses matching `preferred_pos`.
pub fn lookup_synonyms(
    word: &str,
    preferred_pos: Option<PosTag>,
    limit: usize,
) -> Vec<SynonymEntry> {
    let idx = index();
    let norm = normalize_lemma(word);
    let Some(ids) = idx.lemma_to_synsets.get(&norm) else {
        return Vec::new();
    };

    let mut matching: Vec<&SynsetRecord> =
        ids.iter().filter_map(|id| idx.synsets.get(id)).collect();

    if let Some(pos) = preferred_pos {
        matching.sort_by_key(|rec| usize::from(rec.pos != pos));
    }

    let mut results = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(norm);

    for rec in matching {
        for member in &rec.members {
            if results.len() >= limit {
                return results;
            }
            if seen.insert(member.clone()) {
                results.push(SynonymEntry {
                    word: member.clone(),
                    pos: rec.pos,
                    gloss: rec.gloss.clone(),
                });
            }
        }
    }

    // If direct synsets yielded fewer than `limit` items, fall back to direct hypernym lemmas.
    if results.len() < limit {
        for id in ids {
            let Some(rec) = idx.synsets.get(id) else {
                continue;
            };
            let Some(hyp_id) = rec.hypernym else {
                continue;
            };
            let Some(hyp) = idx.synsets.get(&hyp_id) else {
                continue;
            };
            if let Some(pos) = preferred_pos
                && hyp.pos != pos
            {
                continue;
            }
            for member in &hyp.members {
                if results.len() >= limit {
                    return results;
                }
                if seen.insert(member.clone()) {
                    results.push(SynonymEntry {
                        word: member.clone(),
                        pos: hyp.pos,
                        gloss: hyp.gloss.clone(),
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
    let (Some(ids_a), Some(ids_b)) = (idx.lemma_to_synsets.get(&na), idx.lemma_to_synsets.get(&nb))
    else {
        return false;
    };

    let set_b: HashSet<u32> = ids_b.iter().copied().collect();
    for &id_a in ids_a {
        if set_b.contains(&id_a) {
            return true;
        }
        if let Some(rec_a) = idx.synsets.get(&id_a)
            && let Some(hyp_a) = rec_a.hypernym
            && set_b.contains(&hyp_a)
        {
            return true;
        }
    }
    let set_a: HashSet<u32> = ids_a.iter().copied().collect();
    for &id_b in ids_b {
        if let Some(rec_b) = idx.synsets.get(&id_b)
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
    if let Some(ants) = idx.antonyms.get(&na)
        && ants.iter().any(|x| x == &nb)
    {
        return true;
    }
    // Also check one-hop synonym-to-antonym expansion for direct synset members.
    if let Some(ids_a) = idx.lemma_to_synsets.get(&na) {
        for id in ids_a.iter().take(3) {
            if let Some(rec) = idx.synsets.get(id) {
                for m in &rec.members {
                    if let Some(ants) = idx.antonyms.get(m)
                        && ants.iter().any(|x| x == &nb)
                    {
                        return true;
                    }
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
