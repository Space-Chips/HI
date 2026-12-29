//! Using a trained model: generation, state algebra, hypothesis engine, inspection, benchmark.
use crate::model::{Model, State};
use crate::train::{evaluate, Data};
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use rand::Rng;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Lab {
    pub model: Model,
    pub tok: Tokenizer,
    pub data: String,
}

type Read = (State, Vec<f32>);


impl Lab {
    fn ids(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.tok.encode(text, false).map_err(anyhow::Error::msg)?;
        anyhow::ensure!(!e.get_ids().is_empty(), "empty text");
        Ok(e.get_ids().to_vec())
    }

    fn tensor(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(Tensor::from_vec(ids.to_vec(), (1, ids.len()), &self.model.dev)?)
    }

    /// Text -> semantic state: one composed torsor per cell, constant size whatever the length.
    pub fn read(&self, text: &str) -> Result<Read> {
        let ids = self.ids(text)?;
        let out = self.model.forward(&self.tensor(&ids)?, None, None, None)?;
        let last = out.h.narrow(1, ids.len() - 1, 1)?;
        Ok((out.state, self.model.head(&last)?.get(0)?.to_vec1()?))
    }

    pub fn generate(&self, (state, logits): &Read, n: usize, budget: Option<f32>) -> Result<(Vec<u32>, usize)> {
        let eod = self.tok.token_to_id("<eod>").context("eod")?;
        let (mut state, mut logits) = (state.clone(), logits.clone());
        let (mut out, mut exits) = (Vec::new(), 0);
        for _ in 0..n {
            let next = sample(&logits, 0.8, 40);
            if next == eod {
                break;
            }
            out.push(next);
            let o = self.model.forward(&self.tensor(&[next])?, Some(&state), None, budget)?;
            exits += o.exit as usize;
            logits = self.model.head(&o.h)?.get(0)?.to_vec1()?;
            state = o.state;
        }
        Ok((out, exits))
    }

    /// Generate an answer while discouraging repeated phrases.
    pub fn answer(&self, prompt: &str, n: usize) -> Result<String> {
        let (mut state, mut logits) = self.read(prompt)?;
        let eod = self.tok.token_to_id("<eod>").context("eod")?;
        let mut out: Vec<u32> = Vec::new();
        for _ in 0..n {
            let mut adjusted = logits.clone();
            for &id in &out {
                adjusted[id as usize] -= 0.35;
            }
            if out.len() >= 3 {
                let tail = &out[out.len() - 3..];
                for window in out.windows(4) {
                    if &window[..3] == tail {
                        adjusted[window[3] as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            let next = sample(&adjusted, 0.7, 30);
            if next == eod { break; }
            out.push(next);
            let o = self.model.forward(&self.tensor(&[next])?, Some(&state), None, None)?;
            logits = self.model.head(&o.h)?.get(0)?.to_vec1()?;
            state = o.state;
        }
        let text = self.decode(&out)?;
        Ok(text.split("\nQuestion:").next().unwrap_or("").trim().to_string())
    }

    /// exp(-mean loss) of `answer` following `prompt`.
    pub fn likelihood(&self, prompt: &str, answer: &[u32]) -> Result<f64> {
        let mut all = self.ids(prompt)?;
        let from = all.len() - 1;
        all.extend_from_slice(answer);
        let out = self.model.forward(&self.tensor(&all[..all.len() - 1])?, None, None, None)?;
        let nll = self.model.nll(&out.h, &self.tensor(&all[1..])?)?;
        Ok((-nll.narrow(0, from, answer.len())?.mean_all()?.to_scalar::<f32>()? as f64).exp())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok.decode(ids, true).map_err(anyhow::Error::msg)
    }

    pub fn gen(&self, prompt: &str, n: usize, budget: Option<f32>) -> Result<()> {
        let (ids, exits) = self.generate(&self.read(prompt)?, n, budget)?;
        println!("{prompt}{}", self.decode(&ids)?);
        if budget.is_some() {
            println!("\n[{exits}/{} tokens stopped at half depth]", ids.len());
        }
        Ok(())
    }

    /// Apply the transformation a -> b to c.
    pub fn analogy(&self, a: &str, b: &str, c: &str, n: usize) -> Result<()> {
        let (a, b, cr) = (self.read(a)?, self.read(b)?, self.read(c)?);
        let moved = (transport(&cr.0, &a.0, &b.0, &self.model.dev)?, cr.1);
        println!("{c}{}", self.decode(&self.generate(&moved, n, None)?.0)?);
        Ok(())
    }

    /// Hypothesis engine: compose and transfer the states of two ideas, then rank candidates by
    /// J = novelty + 2*coherence + 2*verified - 0.2*length.
    pub fn hypotheses(&self, a: &str, b: &str) -> Result<()> {
        let (ra, rb, plain) = (self.read(a)?, self.read(b)?, self.read(&format!("{a} {b}"))?);
        let dev = &self.model.dev;
        let ops = [
            ("composition A then B", (then(&ra.0, &rb.0, dev)?, rb.1.clone())),
            ("composition B then A", (then(&rb.0, &ra.0, dev)?, ra.1.clone())),
            ("transfer (A->B) onto A", (transport(&ra.0, &ra.0, &rb.0, dev)?, ra.1.clone())),
            ("plain prompt A+B", plain),
        ];
        let train = Data::open(&Path::new(&self.data).join("train.bin"), 1, 1, dev)?;
        let mut known = ngrams(&(0..train.len().min(20_000_000)).map(|i| train.token(i)).collect::<Vec<_>>());
        known.sort_unstable();
        let mut ranked = Vec::new();
        for (name, start) in &ops {
            for _ in 0..4 {
                let ids = self.generate(start, 60, None)?.0;
                if ids.len() < 9 {
                    continue;
                }
                let text = self.decode(&ids)?;
                let grams = ngrams(&ids);
                let novelty = grams.iter().filter(|g| known.binary_search(g).is_err()).count() as f64 / grams.len() as f64;
                // coherence is judged from a fresh state, not the one that produced the text
                let out = self.model.forward(&self.tensor(&ids[..ids.len() - 1])?, None, None, None)?;
                let y = self.tensor(&ids[1..])?;
                let coherence = (-self.model.nll(&out.h, &y)?.mean_all()?.to_scalar::<f32>()? as f64 / 4.0).exp();
                let verified = verified(&text);
                let j = novelty + 2.0 * coherence + 2.0 * verified - 0.2 * ids.len() as f64 / 60.0;
                ranked.push((j, novelty, coherence, verified, *name, text));
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (j, nov, coh, ver, name, text) in ranked.into_iter().take(5) {
            println!("J={j:.2} novelty={nov:.2} coherence={coh:.2} verified={ver:.2} [{name}]\n{text}\n");
        }
        Ok(())
    }

    /// Which spaces each token moves, layer by layer.
    pub fn inspect(&self, text: &str) -> Result<()> {
        let ids = self.ids(text)?;
        let out = self.model.forward(&self.tensor(&ids)?, None, None, None)?;
        let routes = out.routes.iter().map(|r| r.to_vec2::<f32>()).collect::<Result<Vec<_>, _>>()?;
        for (t, &id) in ids.iter().enumerate() {
            let cols: Vec<String> = routes.iter().map(|layer| {
                let mut order: Vec<usize> = (0..self.model.cfg.spaces).collect();
                order.sort_by(|&a, &b| layer[t][b].total_cmp(&layer[t][a]));
                let mut top = order[..self.model.cfg.k].to_vec();
                top.sort();
                top.iter().map(|s| format!("{s:>3}")).collect()
            }).collect();
            println!("{:16} {}", format!("{:?}", self.decode(&[id])?), cols.join(" |"));
        }
        Ok(())
    }

    /// A: all spaces. B: only selected spaces. C: B plus early exit. Compare only at equal loss.
    pub fn bench(&mut self, budget: f32) -> Result<()> {
        let test = Data::open(&Path::new(&self.data).join("test.bin"), 256, 8, &self.model.dev)?;
        let ids: Vec<u32> = (0..160.min(test.len())).map(|i| test.token(i)).collect();
        let (k, spaces) = (self.model.cfg.k, self.model.cfg.spaces);
        for (name, top, sparse, budget) in [("A dense", spaces, false, None), ("B selective", k, true, None),
            ("C selective+adaptive", k, true, Some(budget))] {
            self.model.cfg.k = top;
            self.model.sparse = sparse;
            let loss = evaluate(&self.model, &test, 6)?;
            let mut state = self.model.forward(&self.tensor(&ids[..32])?, None, None, None)?.state;
            let (mut exits, mut right) = (0, 0);
            let t0 = Instant::now();
            for t in 32..ids.len() - 1 {
                let o = self.model.forward(&self.tensor(&ids[t..t + 1])?, Some(&state), None, budget)?;
                let logits: Vec<f32> = self.model.head(&o.h)?.get(0)?.to_vec1()?;
                let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
                exits += o.exit as usize;
                right += (best as u32 == ids[t + 1]) as usize;
                state = o.state;
            }
            let steps = ids.len() - 33;
            println!("{name:22} test loss {loss:.3}  {:6.1} ms/token  top-1 {:2.0}%  early exits {exits}/{steps}",
                1000.0 * t0.elapsed().as_secs_f64() / steps as f64, 100.0 * right as f64 / steps as f64);
            if name == "A dense" {
                let bytes: usize = state.iter().flatten().map(|(m, p)| 4 * (m.elem_count() + p.elem_count())).sum();
                println!("state carried between tokens: {} KB, independent of context length", bytes / 1024);
            }
        }
        Ok(())
    }
}

fn sample(logits: &[f32], temperature: f32, top_k: usize) -> u32 {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(top_k);
    let p: Vec<f32> = order.iter().map(|&i| ((logits[i] - logits[order[0]]) / temperature).exp()).collect();
    let mut x = rand::rng().random::<f32>() * p.iter().sum::<f32>();
    for (i, q) in order.iter().zip(&p) {
        x -= q;
        if x <= 0.0 {
            return *i as u32;
        }
    }
    order[0] as u32
}

type M4 = [f32; 16];

fn mul(a: &M4, b: &M4) -> M4 {
    std::array::from_fn(|i| (0..4).map(|k| a[i / 4 * 4 + k] * b[k * 4 + i % 4]).sum())
}

/// Closest rotation to the linear part (which also carries the decay), by Gram-Schmidt.
fn rotation(m: &M4) -> M4 {
    let mut c: Vec<[f32; 3]> = (0..3).map(|j| [m[j], m[4 + j], m[8 + j]]).collect();
    for i in 0..3 {
        for j in 0..i {
            let d: f32 = (0..3).map(|k| c[i][k] * c[j][k]).sum();
            let o = c[j];
            (0..3).for_each(|k| c[i][k] -= d * o[k]);
        }
        let n = c[i].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
        c[i].iter_mut().for_each(|x| *x /= n);
    }
    std::array::from_fn(|i| match (i / 4, i % 4) {
        (r, k) if r < 3 && k < 3 => c[k][r],
        (3, 3) => 1.0,
        _ => 0.0,
    })
}

fn map_torsors(states: &[&State], dev: &Device, f: impl Fn(&[M4]) -> M4) -> Result<State> {
    (0..states[0].len())
        .map(|layer| {
            // a thinking pass that was never run stays at the identity
            if states.iter().any(|s| s.get(layer).map_or(true, Option::is_none)) {
                return Ok(states[0][layer].clone());
            }
            let at = |s: &State| s[layer].clone().unwrap();
            let flat: Vec<Vec<f32>> = states.iter()
                .map(|s| Ok(at(s).0.flatten_all()?.to_vec1()?))
                .collect::<Result<_>>()?;
            let mut out = Vec::with_capacity(flat[0].len());
            for c in 0..flat[0].len() / 16 {
                let ms: Vec<M4> = flat.iter().map(|v| v[c * 16..(c + 1) * 16].try_into().unwrap()).collect();
                out.extend(f(&ms));
            }
            let shape = at(states[0]).0.dims().to_vec();
            Ok(Some((Tensor::from_vec(out, shape, dev)?, at(states[states.len() - 1]).1)))
        })
        .collect()
}

/// Screw composition: `a` followed by `b`. Exact for the first layer; approximate for deeper
/// layers, whose motions depend on what came before.
fn then(a: &State, b: &State, dev: &Device) -> Result<State> {
    map_torsors(&[a, b], dev, |m| mul(&m[1], &m[0]))
}

/// Transport the difference a -> b (rotation and translation) onto c.
pub fn transport(c: &State, a: &State, b: &State, dev: &Device) -> Result<State> {
    let mut out = map_torsors(&[c, a, b], dev, |m| {
        let (rc, ra, rb) = (m[0], rotation(&m[1]), rotation(&m[2]));
        let ra_t: M4 = std::array::from_fn(|i| ra[i % 4 * 4 + i / 4]);
        let mut out = mul(&mul(&rb, &ra_t), &rc);
        for r in 0..3 {
            out[r * 4 + 3] = rc[r * 4 + 3] + m[2][r * 4 + 3] - m[1][r * 4 + 3];
        }
        out
    })?;
    out.iter_mut().zip(c).for_each(|(o, c)| {
        if let (Some(o), Some(c)) = (o.as_mut(), c.as_ref()) {
            o.1 = c.1.clone();
        }
    });
    Ok(out)
}

fn ngrams(ids: &[u32]) -> Vec<u64> {
    ids.windows(8).map(|w| w.iter().fold(0u64, |h, &x| h.wrapping_mul(1_000_003).wrapping_add(x as u64))).collect()
}

/// Recursive descent over + - * /. Returns None on anything else.
fn arithmetic(s: &str) -> Option<f64> {
    fn expr(c: &[u8], i: &mut usize, level: u8) -> Option<f64> {
        if level == 2 {
            let start = *i;
            if c.get(*i) == Some(&b'-') {
                *i += 1;
            }
            while c.get(*i).is_some_and(|b| b.is_ascii_digit() || *b == b'.') {
                *i += 1;
            }
            return std::str::from_utf8(&c[start..*i]).ok()?.parse().ok();
        }
        let ops: &[u8] = if level == 0 { b"+-" } else { b"*/" };
        let mut v = expr(c, i, level + 1)?;
        while let Some(&op) = c.get(*i).filter(|o| ops.contains(o)) {
            *i += 1;
            let w = expr(c, i, level + 1)?;
            v = match op {
                b'+' => v + w,
                b'-' => v - w,
                b'*' => v * w,
                _ => v / w,
            };
        }
        Some(v)
    }
    let c: Vec<u8> = s.bytes().filter(|b| *b != b' ').collect();
    let mut i = 0;
    let v = expr(&c, &mut i, 0)?;
    (i == c.len()).then_some(v)
}

/// Predictive power: share of explicit numeric equalities in the text that actually hold.
pub fn verified(text: &str) -> f64 {
    let math = |c: char| c.is_ascii_digit() || " .+-*/".contains(c);
    let parts: Vec<&str> = text.split('=').collect();
    let (mut total, mut ok) = (0, 0);
    for pair in parts.windows(2) {
        let start = pair[0].rfind(|c| !math(c)).map_or(0, |i| i + pair[0][i..].chars().next().unwrap().len_utf8());
        // a letter or ^ glued to the expression means it is algebra, not arithmetic
        let raw = &pair[0][start..];
        if pair[0][..start].ends_with(|c: char| c.is_alphanumeric() || c == '^')
            && (!raw.starts_with(' ') || raw.trim_start().starts_with(['+', '-', '*', '/']))
        {
            continue;
        }
        let lhs = pair[0][start..].trim();
        let end = pair[1].find(|c| !math(c)).unwrap_or(pair[1].len());
        if pair[1][end..].starts_with(|c: char| c.is_alphabetic() || c == '^' || c == '(') {
            continue;
        }
        let rhs = pair[1][..end].trim().trim_end_matches('.');
        if !lhs.trim_start_matches('-').contains(['+', '-', '*', '/']) {
            continue;
        }
        if let (Some(a), Some(b)) = (arithmetic(lhs), arithmetic(rhs)) {
            total += 1;
            ok += ((a - b).abs() <= 1e-3 * b.abs().max(1.0)) as usize;
        }
    }
    if total == 0 { 0.0 } else { ok as f64 / total as f64 }
}

#[cfg(test)]
mod tests {
    #[test]
    fn checks_arithmetic() {
        assert_eq!(super::verified("so 2 + 3*4 = 14."), 1.0);
        assert_eq!(super::verified("then 7 - 2 = 4, and 2x + 1 = 5"), 0.0);
        assert_eq!(super::verified("x = 3"), 0.0);
    }
}
