//! Typed sparse memory: exact, learnable instantly, O(N+E). Typed composition, contradiction
//! status, MDL abstraction, interventions, and hypotheses tested on held-out documents.
use anyhow::Result;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use tokenizers::Tokenizer;

pub const RELS: [&str; 6] = ["is a", "causes", "increases", "decreases", "depends on", "is part of"];
const ISA: u8 = 0;
const CAUSES: u8 = 1;
const UP: u8 = 2;
const DOWN: u8 = 3;
const DEPENDS: u8 = 4;
const PART: u8 = 5;

/// (pattern, relation, object comes first). Passive and active voice give the same edge.
const PATTERNS: [(&str, u8, bool); 24] = [
    ("is inversely proportional to", DOWN, true), ("is directly proportional to", UP, true),
    ("is proportional to", UP, true), ("is a type of", ISA, false), ("is a kind of", ISA, false),
    ("is caused by", CAUSES, true), ("are caused by", CAUSES, true), ("is part of", PART, false),
    ("results from", CAUSES, true), ("because of", CAUSES, true), ("consists of", PART, true),
    ("depends on", DEPENDS, false), ("results in", CAUSES, false), ("leads to", CAUSES, false),
    ("due to", CAUSES, true), ("is a", ISA, false), ("is an", ISA, false), ("causes", CAUSES, false),
    ("produces", CAUSES, false), ("increases", UP, false), ("decreases", DOWN, false),
    ("reduces", DOWN, false), ("raises", UP, false), ("lowers", DOWN, false),
];

const STOP: &str = "a an the this that these those it its they their we our you your he she his her i one \
which what who whom whose there here and or but so then thus also as of in on at to for from by with into \
about than such some any all each every no not is are was were be been being has have had do does did can \
could may might will would should must if when while because how why where more most less very other \
another following same new example figure section chapter value result way case";

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Edge {
    pub n: u32,
    pub neg: u32,
    pub hedged: u32,
    pub past: u32,
    pub conditions: Vec<String>,
    pub example: String,
    pub source: String,
}

impl Edge {
    /// absolute / relative to context / contradictory / uncertain
    pub fn status(&self) -> &'static str {
        match (self.n > 0, self.neg > 0) {
            (true, true) if !self.conditions.is_empty() => "relative au contexte",
            (true, true) => "contradictoire",
            (false, _) => "nié",
            _ if self.hedged * 2 > self.n => "incertain",
            _ if !self.conditions.is_empty() => "sous condition",
            _ => "affirmé",
        }
    }
    fn holds(&self, min: u32) -> bool {
        self.n >= min && self.n > 2 * self.neg
    }
}

pub type Key = (String, u8, String);

#[derive(Default)]
pub struct Graph {
    pub edges: HashMap<Key, Edge>,
}

fn singular(w: &str) -> String {
    match w.strip_suffix('s') {
        Some(b) if w.len() > 3 && !w.ends_with("ss") && !w.ends_with("is") && !w.ends_with("us") => b.into(),
        _ => w.into(),
    }
}

fn concept<'a>(words: impl Iterator<Item = &'a str>, stop: &HashSet<&str>) -> Vec<String> {
    words.take_while(|w| !stop.contains(w) && w.len() > 1 && w.chars().all(|c| c.is_alphabetic() || c == '-'))
        .take(4).map(singular).collect()
}

impl Graph {
    /// Retrieve relevant recorded sentences for use as context during generation.
    pub fn context(&self, question: &str, limit: usize) -> Vec<(&Key, &Edge)> {
        let stop: HashSet<&str> = STOP.split_whitespace().collect();
        let q = format!(" {} ", question.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| !w.is_empty()).map(singular).collect::<Vec<_>>().join(" "));
        let mut ranked = Vec::new();
        for (key, edge) in &self.edges {
            let named = |s: &str| q.contains(&format!(" {s} ")) && s.split_whitespace().any(|w| !stop.contains(w));
            let (subject, object) = (named(&key.0), named(&key.2));
            if !(subject || object) || !edge.holds(1) || edge.neg > 0 || edge.example.is_empty() {
                continue;
            }
            let mut check = Graph::default();
            check.add_text(&edge.example, &edge.source);
            if !check.edges.get(key).is_some_and(|e| e.n > 0 && e.neg == 0 && e.hedged == 0 && e.past == 0) {
                continue;
            }
            let score = 4 * (subject as usize + object as usize)
                + key.0.split_whitespace().count().min(3) * subject as usize
                + key.2.split_whitespace().count().min(3) * object as usize;
            ranked.push((score, key, edge));
        }
        ranked.sort_by(|(sa, ka, a), (sb, kb, b)| sb.cmp(sa).then(b.n.cmp(&a.n)).then(ka.cmp(kb)));
        let mut seen = HashSet::new();
        ranked.into_iter().filter(|(_, _, e)| seen.insert(e.example.to_lowercase()))
            .take(limit).map(|(_, k, e)| (k, e)).collect()
    }

    pub fn add_text(&mut self, text: &str, source: &str) {
        let stop: HashSet<&str> = STOP.split_whitespace().collect();
        for sentence in text.split(['.', '!', '?', '\n', ';', ':']) {
            if sentence.len() < 8 || sentence.len() > 400 || sentence.contains(['$', '\\', '=', '|']) {
                continue;
            }
            let lower = sentence.to_lowercase();
            let (mut cond, mut main) = (None, Vec::new());
            for clause in lower.split(',') {
                let mut words: Vec<&str> = clause.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric())).collect();
                if let Some(i) = words.iter().position(|w| ["when", "if", "while", "unless", "under"].contains(w)) {
                    cond = Some(words.split_off(i).join(" "));
                } else if words.windows(2).next().is_some_and(|w| w == ["at", "constant"]) {
                    cond = Some(words.drain(..).collect::<Vec<_>>().join(" "));
                }
                main.extend(words);
            }
            let has = |set: &[&str]| main.iter().any(|w| set.contains(w));
            let (neg, hedged, past) = (has(&["not", "never", "cannot"]), has(&["may", "might", "can", "could", "possibly"]), has(&["was", "were", "did"]));
            main.retain(|w| !["not", "never", "cannot", "may", "might", "can", "could", "possibly", "does", "do", "did", "will", "would", "also", "usually", "often", "always", "directly"].contains(w) || *w == "directly");
            for w in main.iter_mut() {
                // plural subjects take the bare verb
                *w = match *w {
                    "cause" => "causes", "increase" => "increases", "decrease" => "decreases", "reduce" => "reduces",
                    "raise" => "raises", "produce" => "produces", "lead" => "leads", "result" => "results",
                    "depend" => "depends", "lower" => "lowers", other => other,
                };
            }
            for (pattern, rel, reversed) in PATTERNS {
                let p: Vec<&str> = pattern.split(' ').collect();
                let Some(i) = main.windows(p.len()).position(|w| w == p) else { continue };
                let mut left = concept(main[..i].iter().rev().copied(), &stop);
                left.reverse();
                let before = i.checked_sub(left.len() + 1).map(|j| main[j]);
                let mut right = i + p.len();
                while main.get(right).is_some_and(|w| ["a", "an", "the", "its", "their"].contains(w)) {
                    right += 1;
                }
                let right = concept(main[right..].iter().copied(), &stop);
                // "the mass of the X increases" has an ambiguous head: skip rather than guess
                if left.is_empty() || left.len() > 3 || right.is_empty() || right.len() > 3 || matches!(before, Some("of")) {
                    break;
                }
                let (mut s, mut o) = (left.join(" "), right.join(" "));
                if reversed {
                    std::mem::swap(&mut s, &mut o);
                }
                if s != o {
                    let e = self.edges.entry((s, rel, o)).or_default();
                    if neg { e.neg += 1 } else { e.n += 1 }
                    e.hedged += hedged as u32;
                    e.past += past as u32;
                    if let Some(c) = cond.as_ref().filter(|c| e.conditions.len() < 3 && !e.conditions.contains(c)) {
                        e.conditions.push(c.clone());
                    }
                    if e.example.is_empty() {
                        e.example = sentence.trim().to_string();
                        e.source = source.to_string();
                    }
                }
                break;
            }
        }
    }

    /// Read a token file back into text and extract from it.
    pub fn from_tokens(tok: &Tokenizer, path: &Path) -> Result<Graph> {
        let bytes = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?)? };
        let mut g = Graph::default();
        let source = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let total = bytes.len();
        for (i, block) in bytes.chunks(2 * 4096 * 64).enumerate() {
            let ids: Vec<u32> = block.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
            let texts = tok.decode_batch(&ids.chunks(4096).collect::<Vec<_>>(), true).map_err(anyhow::Error::msg)?;
            texts.iter().for_each(|t| g.add_text(t, &source));
            if i % 200 == 199 {
                println!("knowledge {source} {:.0}% ({} relations)", 100.0 * (i * block.len()) as f64 / total as f64, g.edges.len());
            }
            if g.edges.len() > 3_000_000 {
                g.edges.retain(|_, e| e.n + e.neg > 1); // bound memory
            }
        }
        Ok(g)
    }

    pub fn load(path: &Path) -> Result<Graph> {
        if !path.exists() {
            return Ok(Graph::default());
        }
        let v: Vec<(Key, Edge)> = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?;
        Ok(Graph { edges: v.into_iter().collect() })
    }

    /// Keeps what was seen twice, plus everything taught explicitly.
    pub fn save(&self, path: &Path) -> Result<()> {
        let v: Vec<(&Key, &Edge)> = self.edges.iter()
            .filter(|(_, e)| e.n + e.neg > 1 || !e.source.ends_with(".bin")).collect();
        serde_json::to_writer(std::io::BufWriter::new(std::fs::File::create(path)?), &v)?;
        Ok(())
    }

    fn adjacency(&self, min: u32) -> HashMap<&str, Vec<(u8, &str, u32)>> {
        let mut degree: HashMap<&str, usize> = HashMap::new();
        for ((s, _, o), e) in &self.edges {
            if e.holds(min) {
                *degree.entry(s).or_default() += 1;
                *degree.entry(o).or_default() += 1;
            }
        }
        let mut adj: HashMap<&str, Vec<(u8, &str, u32)>> = HashMap::new();
        for ((s, r, o), e) in &self.edges {
            // very generic words would connect everything with everything
            // facts taught on purpose always count, and come first
            let taught = !e.source.ends_with(".bin");
            if e.holds(min) && (taught || degree[s.as_str()] < 200 && degree[o.as_str()] < 200) {
                adj.entry(s).or_default().push((*r, o, e.n + if taught { 1_000_000 } else { 0 }));
            }
        }
        adj.values_mut().for_each(|v| {
            v.sort_by(|a, b| b.2.cmp(&a.2).then(a.1.cmp(b.1)));
            v.truncate(40);
        });
        adj
    }

    fn contradicts(&self, k: &Key) -> bool {
        let opposite = match k.1 { UP => Some(DOWN), DOWN => Some(UP), _ => None };
        self.edges.get(k).is_some_and(|e| e.neg > 0)
            || opposite.is_some_and(|r| self.edges.contains_key(&(k.0.clone(), r, k.2.clone())))
    }

    /// Typed composition a -r1-> b -r2-> c. Incompatible types compose to nothing.
    /// Returns new relations ranked by number of independent paths, then support.
    pub fn derive(&self, min: u32) -> Vec<(Key, usize, u32, Vec<String>)> {
        let adj = self.adjacency(min);
        let mut found: HashMap<Key, (u32, Vec<String>)> = HashMap::new();
        for (a, out) in &adj {
            for &(r1, b, w1) in out {
                for &(r2, c, w2) in adj.get(b).map(Vec::as_slice).unwrap_or(&[]) {
                    let Some(r) = compose_rel(r1, r2) else { continue };
                    let key = (a.to_string(), r, c.to_string());
                    if *a == c || self.edges.contains_key(&key) || self.contradicts(&key) {
                        continue;
                    }
                    let f = found.entry(key).or_default();
                    f.0 += w1.min(w2);
                    if !f.1.iter().any(|x| x == b) {
                        f.1.push(b.to_string());
                    }
                }
            }
        }
        let mut v: Vec<_> = found.into_iter().map(|(k, (w, via))| (k, via.len(), w, via)).collect();
        v.sort_by(|x, y| (y.1, y.2, &x.0).cmp(&(x.1, x.2, &y.0)));
        v
    }

    /// Residual discovery on the graph: k concepts sharing m relations cost k*m edges, or k+m through
    /// one new concept. Create it when that is shorter (MDL), then predict the missing features of
    /// near-members.
    pub fn abstractions(&self, min: u32) -> (Vec<(Vec<String>, Vec<(u8, String)>, usize)>, Vec<Key>) {
        let adj = self.adjacency(min);
        let features: HashMap<&str, BTreeSet<(u8, &str)>> =
            adj.iter().map(|(s, v)| (*s, v.iter().take(20).map(|&(r, o, _)| (r, o)).collect())).collect();
        let mut pairs: HashMap<((u8, &str), (u8, &str)), Vec<&str>> = HashMap::new();
        for (s, f) in &features {
            let f: Vec<_> = f.iter().copied().collect();
            for i in 0..f.len() {
                for j in i + 1..f.len() {
                    pairs.entry((f[i], f[j])).or_default().push(s);
                }
            }
        }
        let mut cands = Vec::new();
        for members in pairs.values().filter(|m| m.len() >= 3 && m.len() <= 200) {
            let mut common = features[members[0]].clone();
            members.iter().for_each(|m| common = common.intersection(&features[m]).copied().collect());
            let (k, m) = (members.len(), common.len());
            if k * m > k + m {
                let mut members = members.clone();
                members.sort();
                cands.push((k * m - k - m, members, common));
            }
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut used = HashSet::new();
        let (mut concepts, mut predicted) = (Vec::new(), Vec::new());
        for (gain, members, common) in cands {
            if members.iter().any(|m| used.contains(m)) {
                continue;
            }
            used.extend(members.iter().copied());
            if common.len() >= 3 {
                for (s, f) in &features {
                    let missing: Vec<_> = common.difference(f).collect();
                    if missing.len() == 1 && !members.contains(s) {
                        predicted.push((s.to_string(), missing[0].0, missing[0].1.to_string()));
                    }
                }
            }
            concepts.push((members.iter().map(|s| s.to_string()).collect(),
                common.iter().map(|(r, o)| (*r, o.to_string())).collect(), gain));
            if concepts.len() == 100 {
                break;
            }
        }
        predicted.retain(|k| !self.edges.contains_key(k) && !self.contradicts(k));
        (concepts, predicted)
    }

    /// Validation: how often is a prediction stated in documents it was not derived from,
    /// compared with the same predictions with their objects shuffled?
    pub fn test_on(&self, predictions: &[Key], heldout: &Graph) -> (usize, usize) {
        let hit = |k: &Key| heldout.edges.get(k).is_some_and(|e| e.n > 0);
        let mut objects: Vec<&String> = predictions.iter().map(|k| &k.2).collect();
        objects.shuffle(&mut StdRng::seed_from_u64(0));
        let random = predictions.iter().zip(objects).filter(|(k, o)| hit(&(k.0.clone(), k.1, (*o).clone()))).count();
        (predictions.iter().filter(|k| hit(k)).count(), random)
    }

    /// Stored relations about the concepts named in a question, best supported first.
    pub fn about(&self, question: &str, limit: usize) -> Vec<(&Key, &Edge)> {
        let q = format!(" {} ", question.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| !w.is_empty()).map(singular).collect::<Vec<_>>().join(" "));
        let names = |c: &str| q.contains(&format!(" {c} "));
        let mut v: Vec<_> = self.edges.iter().filter(|((s, _, o), _)| names(s) || names(o)).collect();
        v.sort_by_key(|((s, _, o), e)| (std::cmp::Reverse((names(s) as u32 + names(o) as u32, e.n)), s.clone(), o.clone()));
        v.truncate(limit);
        v
    }

    /// L(S, u): push an intervention ("x goes up") through the signed relations.
    pub fn intervene(&self, concept: &str, up: bool) -> Vec<(String, bool, String)> {
        let adj = self.adjacency(1);
        let mut seen = HashSet::from([concept.to_string()]);
        let mut frontier = vec![(concept.to_string(), up, concept.to_string())];
        let mut out = Vec::new();
        for _ in 0..3 {
            let mut next = Vec::new();
            for (c, up, path) in &frontier {
                for &(r, o, _) in adj.get(c.as_str()).map(Vec::as_slice).unwrap_or(&[]) {
                    if (r == UP || r == DOWN) && seen.insert(o.to_string()) {
                        let dir = *up == (r == UP);
                        next.push((o.to_string(), dir, format!("{path} → {o}")));
                    }
                }
            }
            out.extend(next.clone());
            frontier = next;
        }
        out
    }
}

/// Which pairs of relation types can be chained, and what results.
fn compose_rel(a: u8, b: u8) -> Option<u8> {
    Some(match (a, b) {
        (ISA, ISA) => ISA,
        (ISA, CAUSES | UP | DOWN | DEPENDS) => b, // a kind inherits what its class does
        (CAUSES, CAUSES) => CAUSES,
        (CAUSES, UP) | (UP, UP) | (DOWN, DOWN) => UP,
        (UP, DOWN) | (DOWN, UP) => DOWN,
        (PART, PART) => PART,
        (DEPENDS, DEPENDS) => DEPENDS,
        _ => return None,
    })
}

pub fn show(k: &Key) -> String {
    format!("{} {} {}", k.0, RELS[k.1 as usize], k.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_composes_and_abstracts() {
        let mut g = Graph::default();
        g.add_text("Friction causes heat. The expansion is caused by heat. Heat does not cause cold.", "t");
        assert!(g.edges.contains_key(&("friction".into(), CAUSES, "heat".into())));
        assert!(g.edges.contains_key(&("heat".into(), CAUSES, "expansion".into())));
        assert_eq!(g.edges[&("heat".into(), CAUSES, "cold".into())].neg, 1);
        assert!(g.derive(1).iter().any(|d| d.0 == ("friction".into(), CAUSES, "expansion".into())));
        for s in ["pipe", "cable", "road"] {
            g.add_text(&format!("A {s} is a conduit. A {s} depends on capacity. A {s} causes loss."), "t");
        }
        assert!(g.abstractions(1).0.iter().any(|c| c.0.len() == 3 && c.1.len() == 3));
    }
}
