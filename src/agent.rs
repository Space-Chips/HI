//! The continual-learning loop: remember (instantly), notice ignorance, verify, study a new field
//! without forgetting, reuse learned transformations.
use crate::knowledge::{show, Graph};
use crate::model::Model;
use crate::tools::{transport, Lab};
use crate::train::{self, Data, Opt};
use anyhow::Result;
use candle_core::{Device, Tensor};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

fn memory(data: &str) -> PathBuf {
    Path::new(data).join("knowledge.json")
}

/// Build the typed memory from the corpus and test its hypotheses on held-out documents.
pub fn know(data: &str, tok: &Tokenizer) -> Result<()> {
    let dir = Path::new(data);
    let g = Graph::from_tokens(tok, &dir.join("train.bin"))?;
    let mut held = Graph::from_tokens(tok, &dir.join("val.bin"))?;
    held.edges.extend(Graph::from_tokens(tok, &dir.join("test.bin"))?.edges);
    g.save(&memory(data))?;
    let g = Graph::load(&memory(data))?;
    println!("memory: {} relations seen at least twice", g.edges.len());
    let derived = g.derive(2);
    let top: Vec<_> = derived.iter().take(2000).map(|d| d.0.clone()).collect();
    let (hit, random) = g.test_on(&top, &held);
    println!("composition: {} hypotheses; of the best {}, {hit} stated in held-out docs (shuffled control {random})",
        derived.len(), top.len());
    for (k, paths, _, via) in derived.iter().take(10) {
        println!("  {}   [{paths} paths, via {}]", show(k), via[..via.len().min(3)].join(", "));
    }
    let (concepts, predicted) = g.abstractions(2);
    let (hit, random) = g.test_on(&predicted, &held);
    println!("abstraction: {} new concepts; {} transfers, {hit} confirmed held-out (control {random})",
        concepts.len(), predicted.len());
    for (members, common, gain) in concepts.iter().take(5) {
        let common: Vec<String> = common.iter().map(|(r, o)| format!("{} {o}", crate::knowledge::RELS[*r as usize])).collect();
        println!("  {} :: {}   [saves {gain} edges]", members[..members.len().min(6)].join(", "), common.join("; "));
    }
    Ok(())
}

/// Instant learning, no retraining.
pub fn learn(data: &str, file: &str) -> Result<()> {
    let mut g = Graph::load(&memory(data))?;
    let before = g.edges.len();
    g.add_text(&fs::read_to_string(file)?, file);
    g.save(&memory(data))?;
    println!("{} new relations remembered", g.edges.len() - before);
    Ok(())
}

pub fn what(data: &str, concept: &str, up: bool) -> Result<()> {
    for (c, dir, path) in Graph::load(&memory(data))?.intervene(&concept.to_lowercase(), up).iter().take(20) {
        println!("{c} {}   ({path})", if *dir { "↑" } else { "↓" });
    }
    Ok(())
}

/// Generate a response from the model, with relevant memory as optional context.
pub fn ask(lab: &Lab, question: &str, n: usize) -> Result<()> {
    let g = Graph::load(&memory(&lab.data))?;
    let facts = g.context(question, 4);
    let mut prompt = String::new();
    if !facts.is_empty() {
        prompt.push_str("Background information:\n");
        for (_, e) in facts {
            prompt.push_str(&format!("{}\n", e.example));
        }
        prompt.push('\n');
    }
    prompt.push_str(&format!("Question: {question}\nAnswer:"));
    println!("{}", lab.answer(&prompt, n)?);
    Ok(())
}

/// Store a transformation learned from "A<tab>B" example lines.
pub fn teach(lab: &Lab, dir: &str, name: &str, file: &str) -> Result<()> {
    let mut sums: [Vec<Option<(Tensor, Tensor)>>; 2] = [Vec::new(), Vec::new()];
    let mut n = 0;
    for line in fs::read_to_string(file)?.lines() {
        let Some((a, b)) = line.split_once('\t') else { continue };
        for (sum, text) in sums.iter_mut().zip([a, b]) {
            let state = lab.read(text)?.0;
            if sum.is_empty() {
                *sum = state;
            } else {
                for (s, x) in sum.iter_mut().zip(state) {
                    if let (Some(s), Some(x)) = (s.as_mut(), x) {
                        s.0 = (&s.0 + &x.0)?;
                    }
                }
            }
        }
        n += 1;
    }
    anyhow::ensure!(n > 0, "no 'A<tab>B' lines in {file}");
    let mut out = HashMap::new();
    for (side, sum) in sums.iter().enumerate() {
        for (i, s) in sum.iter().enumerate() {
            if let Some((m, _)) = s {
                out.insert(format!("{side}.{i}"), (m / n as f64)?);
            }
        }
    }
    candle_core::safetensors::save(&out, Path::new(dir).join(format!("transform-{name}.safetensors")))?;
    println!("transformation {name} apprise sur {n} exemples");
    Ok(())
}

pub fn apply(lab: &Lab, dir: &str, name: &str, text: &str, n: usize) -> Result<()> {
    let t = candle_core::safetensors::load(Path::new(dir).join(format!("transform-{name}.safetensors")), &lab.model.dev)?;
    let c = lab.read(text)?;
    let side = |k: usize| -> Vec<Option<(Tensor, Tensor)>> {
        (0..c.0.len()).map(|i| t.get(&format!("{k}.{i}")).zip(c.0[i].as_ref()).map(|(m, s)| (m.clone(), s.1.clone()))).collect()
    };
    let moved = (transport(&c.0, &side(0), &side(1), &lab.model.dev)?, c.1);
    println!("{text}{}", lab.decode(&lab.generate(&moved, n, None)?.0)?);
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Strategy {
    lr: f64,
    replay_every: usize,
    shared_lr: f64,
    tries: u32,
    gain: f64,
}

/// Untried first, then the best mean gain plus an exploration bonus; once all are tried,
/// invent a variant of the best one.
fn choose(path: &Path) -> (Vec<Strategy>, usize) {
    let new = |lr, replay_every, shared_lr| Strategy { lr, replay_every, shared_lr, tries: 0, gain: 0.0 };
    let mut all: Vec<Strategy> = fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| vec![new(5e-4, 4, 0.1), new(1e-3, 3, 0.03), new(3e-4, 2, 0.3)]);
    if let Some(i) = all.iter().position(|s| s.tries == 0) {
        return (all, i);
    }
    let total: u32 = all.iter().map(|s| s.tries).sum();
    let value = |s: &Strategy| s.gain / s.tries as f64 + 0.02 * ((total as f64).ln() / s.tries as f64).sqrt();
    let best = (0..all.len()).max_by(|&a, &b| value(&all[a]).total_cmp(&value(&all[b]))).unwrap_or(0);
    if total % 4 == 3 && all.len() < 12 {
        let b = all[best].clone();
        let f = if total % 8 == 3 { 2.0 } else { 0.5 };
        all.push(new(b.lr * f, b.replay_every, b.shared_lr / f));
        let i = all.len() - 1;
        return (all, i);
    }
    (all, best)
}

/// Study a new field: grow a space for it, freeze the older ones, rehearse old data, and keep the
/// result only if the new exam improves and no old exam gets worse.
pub fn study(data: &str, out: &str, name: &str, file: &str, steps: usize, dev: &Device) -> Result<()> {
    let (data, out) = (Path::new(data), Path::new(out));
    let domains = data.join("domains");
    fs::create_dir_all(&domains)?;
    let tok = Tokenizer::from_file(data.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let text = fs::read_to_string(file)?;
    let mut ids = Vec::new();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    for chunk in lines.chunks(16) {
        ids.extend_from_slice(tok.encode(chunk.concat(), false).map_err(anyhow::Error::msg)?.get_ids());
    }
    anyhow::ensure!(ids.len() > 4000, "a field needs at least a few thousand tokens");
    let cut = ids.len() * 9 / 10;
    for (split, part) in [("train", &ids[..cut]), ("val", &ids[cut..])] {
        let mut f = fs::File::create(domains.join(format!("{name}.{split}.bin")))?;
        for &i in part {
            f.write_all(&(i as u16).to_le_bytes())?;
        }
    }

    let (ctx, batch) = (256, 8);
    let open = |p: PathBuf| Data::open(&p, ctx.min(ids.len() / 20), batch, dev);
    let mut exams = vec![("base".to_string(), open(data.join("val.bin"))?)];
    let mut old_train = vec![open(data.join("train.bin"))?];
    for entry in fs::read_dir(&domains)? {
        let file = entry?.file_name().to_string_lossy().into_owned();
        if let Some(d) = file.strip_suffix(".val.bin") {
            exams.push((d.to_string(), open(domains.join(&file))?));
            if d != name {
                old_train.push(open(domains.join(format!("{d}.train.bin")))?);
            }
        }
    }
    let (model, step) = train::load(out, dev)?;
    let score = |m: &Model| -> Result<Vec<f64>> { exams.iter().map(|e| train::evaluate(m, &e.1, 8)).collect() };
    let before = score(&model)?;

    let mut new = open(domains.join(format!("{name}.train.bin")))?;
    new.focus_on_hardest(&model)?; // study what is least known
    let mut candidate = model.duplicate()?;
    let old_spaces = candidate.cfg.spaces;
    let (dirs, _, _) = train::discover(&candidate, &new, 1)?;
    candidate.grow(&dirs)?;
    let mut opt = Opt::new();
    opt.frozen = old_spaces;
    let meta = data.join("meta.json");
    let (mut strategies, chosen) = choose(&meta);
    let how = strategies[chosen].clone();
    opt.shared_lr = how.shared_lr;
    println!("strategy {chosen}: lr {}, replay 1 in {}, shared x{}", how.lr, how.replay_every, how.shared_lr);
    for j in 0..steps {
        let src = if j % how.replay_every == 0 { &old_train[(j / how.replay_every) % old_train.len()] } else { &new };
        let ce = train::step(&candidate, &mut opt, src, j as u64, how.lr * ((j + 1) as f64 / 50.0).min(1.0))?;
        if j % 50 == 0 {
            println!("study {name} {j}/{steps} loss {ce:.3}");
        }
    }
    let after = score(&candidate)?;
    let mut better = false;
    let mut forgot = false;
    for (i, (exam, _)) in exams.iter().enumerate() {
        println!("exam {exam:12} {:.3} -> {:.3}", before[i], after[i]);
        if exam == name {
            better = after[i] < before[i] - 0.02;
        } else {
            forgot |= after[i] > before[i] + 0.05;
        }
    }
    // learning to learn: score the strategy by what it gained minus what it lost
    let gain: f64 = exams.iter().enumerate().map(|(i, e)| {
        let d = before[i] - after[i];
        if e.0 == name { d } else { d.min(0.0) }
    }).sum();
    strategies[chosen].tries += 1;
    strategies[chosen].gain += gain;
    fs::write(&meta, serde_json::to_vec(&strategies)?)?;
    if better && !forgot {
        train::save(&candidate, out, step)?;
        println!("kept: {name} learned in space {old_spaces}");
    } else {
        println!("rejected ({})", if forgot { "old knowledge degraded" } else { "no real gain" });
    }
    Ok(())
}

/// Relational tests by forced choice: which ending does the model find more likely?
pub fn probe(lab: &Lab) -> Result<()> {
    let tests: [(&str, &str, &str, &str); 8] = [
        ("cause", "A stone falls because of", " gravity.", " magnetism."),
        ("cause", "Ice melts because of", " heat.", " cold."),
        ("meaning", "The force increases while the mass remains constant. Therefore the acceleration", " increases.", " decreases."),
        ("meaning", "The force decreases while the mass remains constant. Therefore the acceleration", " decreases.", " increases."),
        ("meaning", "The mass increases while the force remains constant. Therefore the acceleration", " decreases.", " increases."),
        ("new case", "Doubling the force doubles the acceleration. Therefore tripling the force", " triples it.", " doubles it."),
        ("new case", "Doubling the mass doubles the weight. Therefore tripling the mass", " triples it.", " doubles it."),
        ("new case", "Doubling the price doubles the cost. Therefore tripling the price", " triples it.", " doubles it."),
    ];
    let mut score: std::collections::BTreeMap<&str, (u32, u32)> = Default::default();
    for (kind, start, right, wrong) in tests {
        let p = |end: &str| -> Result<f64> {
            let ids = lab.tok.encode(end, false).map_err(anyhow::Error::msg)?;
            lab.likelihood(start, ids.get_ids())
        };
        let s = score.entry(kind).or_default();
        s.0 += (p(right)? > p(wrong)?) as u32;
        s.1 += 1;
    }
    for (kind, (ok, n)) in score {
        println!("neural {kind:10}: {ok}/{n} (chance {})", n as f32 / 2.0);
    }
    Ok(())
}
