//! Meaning-first cognitive state. The legacy neural experiment is independent of this engine.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

type Roles = BTreeMap<String, String>;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Proposition {
    pub predicate: String,
    pub roles: Roles,
    pub conditions: Roles,
    pub negative: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evidence {
    pub source: String,
    pub observed_at: u64,
    pub text: String,
    pub kind: String,
    pub retracted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Claim {
    pub id: u64,
    pub proposition: Proposition,
    pub evidence: Vec<Evidence>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Law {
    pub result: String,
    pub powers: BTreeMap<String, i32>,
    pub source: String,
    #[serde(default)]
    pub observed_at: u64,
    #[serde(default)]
    pub retracted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Strategy {
    pub successes: u64,
    pub failures: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct State {
    pub claims: Vec<Claim>,
    pub laws: Vec<Law>,
    pub associations: BTreeMap<String, f64>,
    pub strategies: BTreeMap<String, Strategy>,
    pub episodes: Vec<Evidence>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    pub input: String,
    pub concepts: Vec<String>,
    pub observations: Roles,
    pub requested: Option<String>,
    pub activated: Vec<(String, f64)>,
    pub claims: Vec<u64>,
    pub propositions: Vec<Claim>,
    pub inference: Option<String>,
    pub rule: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Hypothesis {
    pub predicate: String,
    pub shared_object: String,
    pub members: Vec<String>,
    pub supporting_claims: Vec<u64>,
    pub status: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanStep {
    pub claim: u64,
    pub role: String,
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn clean(s: &str) -> String {
    let s = s.trim().trim_matches(|c: char| !c.is_alphanumeric() && c != ' ').to_lowercase();
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    for prefix in ["the ", "an ", "a "] {
        if let Some(rest) = s.strip_prefix(prefix) { return rest.to_string(); }
    }
    s
}

fn concepts(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty())
        .filter(|w| !["the","a","an","is","are","to","of","and","or","what","why","how","does","do",
            "happens","while","at","remains","constant","increases","decreases","increase","decrease",
            "because","therefore","when","if","it","its","by","for","with"].contains(w))
        .map(str::to_string).collect::<BTreeSet<_>>().into_iter().collect()
}

fn proposition(predicate: &str, subject: String, object: String) -> Option<Proposition> {
    if subject.is_empty() || object.is_empty() || subject == object { return None; }
    Some(Proposition {
        predicate: predicate.into(),
        roles: BTreeMap::from([("subject".into(), subject), ("object".into(), object)]),
        conditions: Roles::new(),
        negative: false,
    })
}

// Ordered longest first. Each construction records the semantic direction of the roles.
const VERBS: &[(&str, &str, &str)] = &[
    ("is a type of", "is_a", "is a type of"),
    ("is a kind of", "is_a", "is a kind of"),
    ("is part of", "part_of", "is part of"),
    ("depends on", "depends_on", "depends on"),
    ("is caused by", "caused_by", "is caused by"),
    ("is not a", "is_a", "is a"),
    ("does not cause", "causes", "causes"),
    ("is an", "is_a", "is"),
    ("is a", "is_a", "is"),
    ("contains", "contains", "contains"),
    ("produces", "produces", "produces"),
    ("stores", "stores", "stores"),
    ("requires", "requires", "requires"),
    ("uses", "uses", "uses"),
    ("causes", "causes", "causes"),
    ("powers", "powers", "powers"),
    ("reduces", "reduces", "reduces"),
    ("enables", "enables", "enables"),
    ("performs", "performs", "performs"),
];

fn parse_clause(s: &str) -> Option<Proposition> {
    let lower = s.trim().to_lowercase();
    let (main, condition) = if let Some((a, b)) = lower.split_once(" at constant ") {
        (a, Some(clean(b)))
    } else { (lower.as_str(), None) };
    for &(surface, pred, _) in VERBS {
        let marker = format!(" {surface} ");
        if let Some((s, o)) = main.split_once(&marker) {
            let mut p = proposition(pred, clean(s), clean(o))?;
            p.negative = surface.contains("not");
            if let Some(c) = condition { p.conditions.insert(c, "constant".into()); }
            return Some(p);
        }
    }
    None
}

fn sentences(s: &str) -> impl Iterator<Item=&str> {
    s.split(['.', '!', '?', '\n']).map(str::trim).filter(|s| !s.is_empty())
}

impl State {
    pub fn path(data: &str) -> PathBuf { Path::new(data).join("cognitive.json") }

    pub fn load(data: &str) -> Result<Self> {
        let path = Self::path(data);
        if !path.exists() { return Ok(Self::default()); }
        Ok(serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("reading {}", path.display()))?)
    }

    pub fn save(&self, data: &str) -> Result<()> {
        std::fs::create_dir_all(data)?;
        let path = Self::path(data);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    fn observe(&mut self, p: Proposition, source: &str, text: &str) -> u64 {
        let evidence = Evidence { source: source.into(), observed_at: now(), text: text.into(),
            kind: "observation".into(), retracted: false };
        if let Some(c) = self.claims.iter_mut().find(|c| c.proposition == p) {
            if !c.evidence.iter().any(|e| e.source == source && e.text == text && !e.retracted) {
                c.evidence.push(evidence);
            }
            return c.id;
        }
        let id = self.claims.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        self.claims.push(Claim { id, proposition: p, evidence: vec![evidence] });
        id
    }

    /// Accept declarative observations and explicit multiplicative laws.
    pub fn learn(&mut self, text: &str, source: &str) -> (usize, usize, usize) {
        let (mut count, mut laws, mut skipped) = (0, 0, 0);
        for s in sentences(text) {
            if let Some(law) = parse_law(s, source) {
                if !self.laws.iter().any(|l| l.result == law.result && l.powers == law.powers && l.source == source) {
                    self.laws.push(law);
                    laws += 1;
                }
                continue;
            }
            let causal = s.to_lowercase().split_once(" because ")
                .and_then(|(effect, cause)| Some((parse_clause(effect)?, parse_clause(cause)?)));
            if let Some((effect, cause)) = causal {
                let effect_id = self.observe(effect, source, s);
                let cause_id = self.observe(cause, source, s);
                let link = Proposition {
                    predicate: "because".into(),
                    roles: BTreeMap::from([("effect".into(), format!("claim:{effect_id}")),
                        ("cause".into(), format!("claim:{cause_id}"))]),
                    conditions: Roles::new(), negative: false,
                };
                self.observe(link, source, s);
                count += 3;
            } else if let Some(p) = parse_clause(s) {
                let names: Vec<_> = p.roles.values().cloned().collect();
                for a in &names {
                    for b in &names {
                        if a != b {
                            let key = format!("{a} → {b}");
                            let w = self.associations.entry(key).or_default();
                            *w = (*w + 0.1).min(1.0);
                        }
                    }
                }
                self.observe(p, source, s);
                count += 1;
            } else { skipped += 1; }
        }
        self.episodes.push(Evidence { source: source.into(), observed_at: now(), text: text.into(),
            kind: "learning_session".into(), retracted: false });
        (count, laws, skipped)
    }

    pub fn retract(&mut self, id: u64) -> Result<()> {
        let claim = self.claims.iter_mut().find(|c| c.id == id).context("unknown claim id")?;
        for e in &mut claim.evidence { e.retracted = true; }
        Ok(())
    }

    pub fn retract_source(&mut self, source: &str) {
        for claim in &mut self.claims {
            for e in &mut claim.evidence {
                if e.source == source { e.retracted = true; }
            }
        }
        for law in &mut self.laws {
            if law.source == source { law.retracted = true; }
        }
        for e in &mut self.episodes {
            if e.source == source { e.retracted = true; }
        }
    }

    pub fn feedback(&mut self, strategy: &str, success: bool) -> Result<()> {
        anyhow::ensure!(["definition", "relation", "cause", "law"].contains(&strategy), "unknown strategy");
        let score = self.strategies.entry(strategy.into()).or_default();
        if success { score.successes += 1; } else { score.failures += 1; }
        Ok(())
    }

    fn preference(&self, strategy: &str) -> f64 {
        let s = self.strategies.get(strategy).cloned().unwrap_or_default();
        (s.successes + 1) as f64 / (s.successes + s.failures + 2) as f64
    }

    fn active(c: &Claim) -> bool { c.evidence.iter().any(|e| !e.retracted) }

    fn supported(&self, c: &Claim) -> bool {
        Self::active(c) && !c.proposition.negative &&
            !self.claims.iter().any(|other| Self::active(other) && other.proposition.negative &&
                other.proposition.predicate == c.proposition.predicate &&
                other.proposition.roles == c.proposition.roles &&
                other.proposition.conditions == c.proposition.conditions)
    }

    /// Find a recurring relation across distinct subjects. These are hypotheses,
    /// and never become facts through repetition alone.
    pub fn hypotheses(&self) -> Vec<Hypothesis> {
        let mut groups: BTreeMap<(String, String), BTreeMap<String, u64>> = BTreeMap::new();
        for c in self.claims.iter().filter(|c| self.supported(c) && c.proposition.conditions.is_empty()) {
            let p = &c.proposition;
            if let (Some(s), Some(o)) = (p.roles.get("subject"), p.roles.get("object")) {
                groups.entry((p.predicate.clone(), o.clone())).or_default().insert(s.clone(), c.id);
            }
        }
        groups.into_iter().filter(|(_, members)| members.len() >= 3)
            .map(|((predicate, shared_object), members)| Hypothesis {
                predicate, shared_object, members: members.keys().cloned().collect(),
                supporting_claims: members.values().copied().collect(),
                status: "unverified abstraction".into(),
            }).collect()
    }

    fn realize_plan(&self, plan: &[PlanStep]) -> String {
        let mut sentences = Vec::new();
        for step in plan {
            if let Some(c) = self.claims.iter().find(|c| c.id == step.claim && self.supported(c)) {
                if let Some(s) = realize(&c.proposition) {
                    if !sentences.contains(&s) { sentences.push(s); }
                }
            }
        }
        sentences.join(" ")
    }

    pub fn trace(&self, input: &str) -> Trace {
        let lower = input.to_lowercase();
        let mut observations = Roles::new();
        let clauses = lower.replace(" while ", ".").replace(" when ", ".").replace(" and ", ".");
        for clause in clauses.split(['.', ',', ';']) {
            let clause = clause.trim().trim_start_matches("the ");
            for (suffix, direction) in [(" remains constant", "constant"), (" is constant", "constant"),
                (" increases", "increasing"), (" decreases", "decreasing"), (" increases", "increasing")] {
                if let Some(name) = clause.strip_suffix(suffix) {
                    observations.insert(clean(name), direction.into());
                }
            }
        }
        let requested = lower.rsplit_once("what happens to ").map(|(_, s)| clean(s.trim_end_matches('?')))
            .or_else(|| lower.strip_prefix("what is ").map(|s| clean(s.trim_end_matches('?'))))
            .or_else(|| lower.rsplit_once("therefore the ").map(|(_, s)| clean(s.trim_end_matches(['?', '.']))));
        let concepts: Vec<_> = concepts(input).into_iter().chain(observations.keys().cloned())
            .collect::<BTreeSet<_>>().into_iter().collect();
        let activation = self.activate(input);
        let mut claims: Vec<_> = self.claims.iter().filter(|c| Self::active(c))
            .filter_map(|c| {
                let score: f64 = c.proposition.roles.values().map(|r| activation.get(r).copied().unwrap_or(0.0)).sum();
                (score > 0.0).then_some((c.id, score))
            }).collect();
        claims.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let inference = requested.as_ref().and_then(|result| self.infer(result, &observations));
        let (inference, rule) = inference.map(|(a,b)| (Some(a), Some(b))).unwrap_or_default();
        let claims: Vec<u64> = claims.into_iter().take(12).map(|x| x.0).collect();
        let propositions = self.claims.iter().filter(|c| claims.contains(&c.id)).cloned().collect();
        Trace { input: input.into(), concepts, observations, requested,
            activated: activation.into_iter().collect(), claims, propositions,
            inference, rule }
    }

    /// Restarted propagation over active concept associations. Association is not evidence of causation.
    fn activate(&self, input: &str) -> BTreeMap<String, f64> {
        let q = concepts(input);
        let mut seed = BTreeMap::new();
        for c in self.claims.iter().filter(|c| Self::active(c)) {
            for name in c.proposition.roles.values() {
                if q.iter().any(|w| name.split_whitespace().any(|n| n == w)) {
                    seed.insert(name.clone(), 1.0);
                }
            }
        }
        if seed.is_empty() { return seed; }
        let n = seed.len() as f64;
        for v in seed.values_mut() { *v /= n; }
        let mut adjacency: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for c in self.claims.iter().filter(|c| Self::active(c)) {
            let names: Vec<_> = c.proposition.roles.values().collect();
            for a in &names {
                for b in &names {
                    if a == b { continue; }
                    let weight = self.associations.get(&format!("{a} → {b}")).copied().unwrap_or(0.1);
                    adjacency.entry((*a).clone()).or_default().insert((*b).clone(), weight.max(0.01));
                }
            }
        }
        let mut a = seed.clone();
        for _ in 0..4 {
            let mut next: BTreeMap<String, f64> = seed.iter().map(|(k,v)| (k.clone(), 0.55 * v)).collect();
            for (from, v) in &a {
                if let Some(edges) = adjacency.get(from) {
                    let total: f64 = edges.values().sum();
                    for (to, weight) in edges {
                        *next.entry(to.clone()).or_default() += 0.45 * v * weight / total;
                    }
                } else {
                    for (to, weight) in &seed {
                        *next.entry(to.clone()).or_default() += 0.45 * v * weight;
                    }
                }
            }
            a = next;
        }
        let mut ranked: Vec<_> = a.into_iter().filter(|(_,v)| *v > 0.01).collect();
        ranked.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(24);
        ranked.into_iter().collect()
    }

    fn infer(&self, result: &str, obs: &Roles) -> Option<(String, String)> {
        let mut conclusions = Vec::new();
        for law in self.laws.iter().filter(|l| l.result == result && !l.retracted) {
            let mut sign = 0i32;
            let mut valid = true;
            for (var, power) in &law.powers {
                match obs.get(var).map(String::as_str) {
                    Some("constant") => (),
                    Some("increasing") if sign == 0 => sign = power.signum(),
                    Some("decreasing") if sign == 0 => sign = -power.signum(),
                    _ => { valid = false; break; }
                }
            }
            if valid && sign != 0 {
                let direction = if sign > 0 { "increases" } else { "decreases" };
                conclusions.push((format!("{result} {direction}"), format!("{} = {} [{}], assuming positive variables",
                    law.result, format_powers(&law.powers), law.source)));
            }
        }
        let first = conclusions.first()?.clone();
        conclusions.iter().all(|c| c.0 == first.0).then_some(first)
    }

    pub fn answer(&self, input: &str) -> (String, Trace) {
        let t = self.trace(input);
        if let Some(inference) = &t.inference {
            let mut out = capitalize(inference);
            out.push_str(". ");
            if let Some(rule) = &t.rule { out.push_str(&format!("This follows from {rule}.")); }
            return (out, t);
        }
        let lower = input.to_lowercase();
        let question = lower.trim().trim_end_matches(['?', '.']);
        // Explain an event only when its causal link is present and both claims are active.
        if let Some(effect) = question.strip_prefix("why ") {
            let effect = effect.strip_prefix("does ").unwrap_or(effect);
            let effect = effect.replace(" is ", " is a ");
            let parsed = parse_clause(&effect);
            let target = self.claims.iter().find(|c| self.supported(c) &&
                parsed.as_ref().is_some_and(|p| p == &c.proposition));
            if let Some(target) = target {
                let key = format!("claim:{}", target.id);
                for link in self.claims.iter().filter(|c| Self::active(c) && c.proposition.predicate == "because"
                    && c.proposition.roles.get("effect") == Some(&key)) {
                    let cause = link.proposition.roles.get("cause");
                    if let Some(c) = self.claims.iter().find(|c| self.supported(c) &&
                        cause.is_some_and(|id| id == &format!("claim:{}", c.id))) {
                        if let (Some(a), Some(b)) = (realize(&target.proposition), realize(&c.proposition)) {
                            return (format!("{a} The recorded reason is that {}.", lower_first(&b).trim_end_matches('.')), t);
                        }
                    }
                }
            }
        }
        if let Some(subject) = question.strip_prefix("what causes ") {
            let object = clean(subject);
            let mut sentences = Vec::new();
            for c in self.claims.iter().filter(|c| self.supported(c) &&
                c.proposition.conditions.is_empty() && c.proposition.predicate == "causes" &&
                c.proposition.roles.get("object") == Some(&object)).take(3) {
                if let Some(s) = realize(&c.proposition) { sentences.push(s); }
            }
            if !sentences.is_empty() { return (sentences.join(" "), t); }
        }
        let subject = lower.strip_prefix("what is ").or_else(|| lower.strip_prefix("what does "))
            .or_else(|| lower.strip_prefix("describe ")).or_else(|| lower.strip_prefix("explain "))
            .or_else(|| lower.strip_prefix("tell me about ")).map(|s| {
                let s = s.trim_end_matches(['?', '.']);
                let s = s.strip_suffix(" produce").or_else(|| s.strip_suffix(" contain"))
                    .or_else(|| s.strip_suffix(" use")).unwrap_or(s);
                clean(s)
            });
        let Some(subject) = subject else { return ("I don't have a supported interpretation of that question yet.".into(), t) };
        let mut candidates: Vec<_> = self.claims.iter().filter(|c| self.supported(c))
            .filter(|c| c.proposition.roles.get("subject") == Some(&subject))
            .filter(|c| c.proposition.conditions.is_empty() && !c.proposition.negative)
            .filter(|c| !self.claims.iter().any(|other| Self::active(other)
                && other.proposition.negative && other.proposition.predicate == c.proposition.predicate
                && other.proposition.roles == c.proposition.roles && other.proposition.conditions == c.proposition.conditions))
            .collect();
        let requested_pred = if question.ends_with(" produce") { Some("produces") }
            else if question.ends_with(" contain") { Some("contains") }
            else if question.ends_with(" use") { Some("uses") } else { None };
        if let Some(pred) = requested_pred { candidates.retain(|c| c.proposition.predicate == pred); }
        let strategy = if question.starts_with("what is ") { "definition" } else { "relation" };
        candidates.sort_by(|a,b| {
            let rank = |c: &Claim| {
                let kind = if c.proposition.predicate == "is_a" { "definition" } else { "relation" };
                self.preference(kind) + if kind == strategy { 1.0 } else { 0.0 }
            };
            rank(b).total_cmp(&rank(a)).then(a.id.cmp(&b.id))
        });
        let plan: Vec<_> = candidates.into_iter().take(3).map(|c| PlanStep {
            claim: c.id, role: if c.proposition.predicate == "is_a" { "definition" } else { "elaboration" }.into(),
        }).collect();
        let text = self.realize_plan(&plan);
        if text.is_empty() {
            ("I don't have enough supported knowledge to answer that yet.".into(), t)
        } else { (text, t) }
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map(|c| c.to_uppercase().collect::<String>() + chars.as_str()).unwrap_or_default()
}

fn lower_first(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map(|c| c.to_lowercase().collect::<String>() + chars.as_str()).unwrap_or_default()
}

fn article(s: &str) -> &'static str {
    if s.starts_with(['a','e','i','o','u']) { "an" } else { "a" }
}

/// Realize a proposition using its roles and grammatical construction.
fn realize(p: &Proposition) -> Option<String> {
    let s = p.roles.get("subject")?;
    let o = p.roles.get("object")?;
    let verb = if p.predicate == "is_a" { format!("is {}", article(o)) }
        else { VERBS.iter().find(|(_, pred, _)| *pred == p.predicate).map(|(_,_,v)| v.to_string())? };
    Some(format!("{} {} {}.", capitalize(s), verb, o))
}

fn parse_law(s: &str, source: &str) -> Option<Law> {
    let s = s.strip_prefix("law ").or_else(|| s.strip_prefix("Law "))?;
    let (result, expr) = s.split_once('=')?;
    let result = clean(result);
    if result.is_empty() { return None; }
    let mut powers = BTreeMap::new();
    let mut sign = 1;
    let mut part = String::new();
    for c in expr.chars().chain(std::iter::once('*')) {
        if c == '*' || c == '/' {
            let name = clean(&part);
            if name.is_empty() || !name.chars().all(|c| c.is_alphabetic() || c == ' ') { return None; }
            *powers.entry(name).or_insert(0) += sign;
            sign = if c == '/' { -1 } else { 1 };
            part.clear();
        } else { part.push(c); }
    }
    powers.retain(|_,v| *v != 0);
    if powers.is_empty() || powers.contains_key(&result) { return None; }
    Some(Law { result, powers, source: source.into(), observed_at: now(), retracted: false })
}

fn format_powers(powers: &BTreeMap<String, i32>) -> String {
    let mut numerator = Vec::new();
    let mut denominator = Vec::new();
    for (name, power) in powers {
        let value = if power.abs() == 1 { name.clone() } else { format!("{name}^{}", power.abs()) };
        if *power > 0 { numerator.push(value); } else { denominator.push(value); }
    }
    let n = if numerator.is_empty() { "1".into() } else { numerator.join(" * ") };
    if denominator.is_empty() { n } else { format!("{n} / ({})", denominator.join(" * ")) }
}
