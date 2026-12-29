//! Training, residual discovery (where is the geometry insufficient?) and validation (MDL).
use crate::model::{per_space, Cfg, Model};
use anyhow::{Context, Result};
use candle_core::{backprop::GradStore, Device, Tensor, Var, D};
use candle_nn::ops::softmax;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

pub struct Data {
    map: memmap2::Mmap,
    ctx: usize,
    batch: usize,
    dev: Device,
    hard: Vec<usize>,
}

impl Data {
    pub fn open(path: &Path, ctx: usize, batch: usize, dev: &Device) -> Result<Self> {
        let file = fs::File::open(path).with_context(|| format!("{} (run `cw data` first)", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let ctx = ctx.min(map.len() / 2 - 2);
        Ok(Data { map, ctx, batch, dev: dev.clone(), hard: Vec::new() })
    }
    pub fn len(&self) -> usize {
        self.map.len() / 2
    }
    pub fn token(&self, i: usize) -> u32 {
        u16::from_le_bytes([self.map[2 * i], self.map[2 * i + 1]]) as u32
    }
    /// Curriculum: remember the half of the passages the model predicts worst.
    pub fn focus_on_hardest(&mut self, model: &Model) -> Result<()> {
        let mut scored = Vec::new();
        for i in 0..((self.len() - 1) / self.ctx).min(256) {
            let j = i * self.ctx;
            let row = |a: usize| Tensor::from_vec((a..a + self.ctx).map(|i| self.token(i)).collect::<Vec<_>>(), (1, self.ctx), &self.dev);
            let out = model.forward(&row(j)?, None, None, None)?;
            scored.push((model.nll(&out.h, &row(j + 1)?)?.mean_all()?.to_scalar::<f32>()?, j));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.hard = scored.iter().take(scored.len() / 2).map(|s| s.1).collect();
        Ok(())
    }
    /// Deterministic for a seed, so control and candidate see the same data.
    pub fn get(&self, seed: u64) -> Result<(Tensor, Tensor)> {
        let mut rng = StdRng::seed_from_u64(seed);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..self.batch {
            let mut j = rng.random_range(0..self.len() - self.ctx - 1);
            if !self.hard.is_empty() && rng.random::<bool>() {
                j = self.hard[rng.random_range(0..self.hard.len())].min(self.len() - self.ctx - 2);
            }
            x.extend((j..j + self.ctx).map(|i| self.token(i)));
            y.extend((j + 1..j + self.ctx + 1).map(|i| self.token(i)));
        }
        let shape = (self.batch, self.ctx);
        Ok((Tensor::from_vec(x, shape, &self.dev)?, Tensor::from_vec(y, shape, &self.dev)?))
    }
}

/// AdamW with global-norm clipping.
pub struct Opt {
    t: i32,
    m: HashMap<String, (Tensor, Tensor)>,
    /// spaces below this index do not change
    pub frozen: usize,
    /// learning-rate factor for weights shared by all spaces
    pub shared_lr: f64,
    pub rank: usize,
}

impl Opt {
    pub fn new() -> Self {
        Opt { t: 0, m: HashMap::new(), frozen: 0, shared_lr: 1.0, rank: Cfg::default().rank }
    }
    fn step(&mut self, vars: &[(String, &Var)], grads: &GradStore, lr: f64) -> Result<()> {
        const B1: f64 = 0.9;
        const B2: f64 = 0.95;
        self.t += 1;
        let mut sq: Option<Tensor> = None;
        for (_, v) in vars {
            if let Some(g) = grads.get(v.as_tensor()) {
                let s = g.sqr()?.sum_all()?;
                sq = Some(match sq {
                    Some(a) => (a + s)?,
                    None => s,
                });
            }
        }
        let total = sq.context("no gradients")?.to_scalar::<f32>()?.sqrt() as f64;
        anyhow::ensure!(total.is_finite(), "gradient diverged; last checkpoint kept");
        let clip = (1.0 / (total + 1e-6)).min(1.0);
        for (name, v) in vars {
            let Some(g) = grads.get(v.as_tensor()) else { continue };
            let mut g = (g * clip)?.detach();
            let owned = per_space(name, self.rank);
            if let Some((dim, unit)) = owned.filter(|_| self.frozen > 0) {
                let (cut, all) = (self.frozen * unit, g.dim(dim)?);
                g = Tensor::cat(&[&g.narrow(dim, 0, cut)?.zeros_like()?, &g.narrow(dim, cut, all - cut)?], dim)?;
            }
            let lr = if owned.is_none() { lr * self.shared_lr } else { lr };
            let (m, s) = match self.m.get(name) {
                Some((m, s)) => (((m * B1)? + (&g * (1.0 - B1))?)?, ((s * B2)? + (g.sqr()? * (1.0 - B2))?)?),
                None => ((&g * (1.0 - B1))?, (g.sqr()? * (1.0 - B2))?),
            };
            let (m, s) = (m.detach(), s.detach()); // no autograd history across steps
            let mh = (&m / (1.0 - B1.powi(self.t)))?;
            let sh = (&s / (1.0 - B2.powi(self.t)))?;
            let decay = if v.rank() > 1 && self.frozen == 0 { 1.0 - lr * 0.05 } else { 1.0 };
            v.set(&((v.as_detached_tensor() * decay)? - ((mh / (sh.sqrt()? + 1e-8)?)? * lr)?)?)?;
            self.m.insert(name.clone(), (m, s));
        }
        Ok(())
    }
}

pub fn step(model: &Model, opt: &mut Opt, data: &Data, seed: u64, lr: f64) -> Result<f32> {
    let (x, y) = data.get(seed)?;
    // a random thinking depth, so that every depth is usable
    let passes = (seed % (model.cfg.think as u64 + 1)) as usize;
    let (total, ce) = model.loss(&x, &y, passes)?;
    opt.rank = model.cfg.rank;
    let grads = total.backward()?;
    opt.step(&model.vars(), &grads, lr)?;
    Ok(ce.to_scalar::<f32>()?)
}

pub fn evaluate(model: &Model, data: &Data, batches: u64) -> Result<f64> {
    let mut sum = 0.0;
    for i in 0..batches {
        let (x, y) = data.get(1_000_000_000 + i)?;
        let out = model.forward(&x, None, None, None)?;
        sum += model.nll(&out.h, &y)?.mean_all()?.to_scalar::<f32>()? as f64;
    }
    Ok(sum / batches as f64)
}

/// Orthonormalise columns (modified Gram-Schmidt).
fn orthonormal(cols: &mut [Vec<f64>]) {
    for i in 0..cols.len() {
        for j in 0..i {
            let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(a, b)| a * b).sum();
            let other = cols[j].clone();
            cols[i].iter_mut().zip(other).for_each(|(a, b)| *a -= dot * b);
        }
        let n = cols[i].iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
        cols[i].iter_mut().for_each(|a| *a /= n);
    }
}

/// Top principal directions of the residual rows [n, d] by orthogonal iteration.
fn principal(rows: &Tensor, k: usize) -> Result<Vec<Vec<f64>>> {
    let c = rows.broadcast_sub(&rows.mean_keepdim(0)?)?.contiguous()?;
    let g = c.t()?.contiguous()?.matmul(&c)?.to_vec2::<f32>()?;
    let d = g.len();
    let mut rng = StdRng::seed_from_u64(1);
    let mut q: Vec<Vec<f64>> = (0..k).map(|_| (0..d).map(|_| rng.random::<f64>() - 0.5).collect()).collect();
    for _ in 0..40 {
        q = q.iter().map(|v| g.iter().map(|r| r.iter().zip(v).map(|(&a, b)| a as f64 * b).sum()).collect()).collect();
        orthonormal(&mut q);
    }
    Ok(q)
}

/// Residual of a token = E[target] - E[predicted]: the direction its features should have moved.
/// A structure counts as recurring only if two disjoint halves of the data find the same subspace.
pub fn discover(model: &Model, data: &Data, seed: u64) -> Result<(Tensor, f64, f64)> {
    let (d, r) = (model.cfg.d, model.cfg.rank);
    let k = 8.min(r);
    let mut halves = [Vec::new(), Vec::new()];
    for i in 0..8u64 {
        let (x, y) = data.get(seed + i)?;
        let out = model.forward(&x, None, None, None)?;
        let nll = model.nll(&out.h, &y)?.to_vec1::<f32>()?;
        let mut sorted = nll.clone();
        sorted.sort_by(f32::total_cmp);
        let cut = sorted[sorted.len() * 3 / 4];
        // worst-predicted quarter, capped to keep memory flat
        let idx: Vec<u32> = (0..nll.len() as u32).filter(|&j| nll[j as usize] >= cut).take(512).collect();
        let idx = Tensor::new(idx, &model.dev)?;
        let h = out.h.reshape(((), d))?.index_select(&idx, 0)?;
        let p = softmax(&model.head(&h)?, D::Minus1)?;
        let target = model.emb.index_select(&y.flatten_all()?.index_select(&idx, 0)?, 0)?;
        halves[(i % 2) as usize].push((target - p.matmul(&model.emb)?)?.detach());
    }
    let a = principal(&Tensor::cat(&halves[0], 0)?, k)?;
    let b = principal(&Tensor::cat(&halves[1], 0)?, k)?;
    let overlap = a.iter().flat_map(|u| b.iter().map(move |v| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>().powi(2)))
        .sum::<f64>() / k as f64;
    let mut rng = StdRng::seed_from_u64(seed);
    let scale = (d as f32).powf(-0.5);
    let dirs: Vec<f32> = (0..d * r)
        .map(|i| {
            let (row, col) = (i / r, i % r);
            if col < k { a[col][row] as f32 } else { (rng.random::<f32>() - 0.5) * 3.5 * scale }
        })
        .collect();
    Ok((Tensor::from_vec(dirs, (d, r), &model.dev)?, overlap, k as f64 / d as f64))
}

pub fn save(model: &Model, dir: &Path, step: usize) -> Result<()> {
    fs::create_dir_all(dir)?;
    let tensors: HashMap<String, Tensor> =
        model.vars().into_iter().map(|(n, v)| (n, v.as_detached_tensor())).collect();
    candle_core::safetensors::save(&tensors, dir.join("model.tmp"))?;
    fs::rename(dir.join("model.tmp"), dir.join("model.safetensors"))?;
    fs::write(dir.join("state.json"), serde_json::to_string(&serde_json::json!({"cfg": model.cfg, "step": step}))?)?;
    Ok(())
}

pub fn load(dir: &Path, dev: &Device) -> Result<(Model, usize)> {
    let meta: serde_json::Value = serde_json::from_str(&fs::read_to_string(dir.join("state.json"))?)?;
    let cfg: Cfg = serde_json::from_value(meta["cfg"].clone())?;
    let mut model = Model::new(cfg, dev)?;
    let mut t = candle_core::safetensors::load(dir.join("model.safetensors"), dev)?;
    let mut get = |n: &str| -> Result<Var> { Ok(Var::from_tensor(&t.remove(n).with_context(|| format!("missing {n}"))?)?) };
    model.emb = get("emb")?;
    model.lnw = get("lnw")?;
    model.lnb = get("lnb")?;
    for (i, l) in model.layers.iter_mut().enumerate() {
        for (n, v) in l.vars_mut() {
            *v = get(&format!("{i}.{n}"))?;
        }
    }
    Ok((model, meta["step"].as_u64().unwrap_or(0) as usize))
}

pub struct Args {
    pub data: String,
    pub out: String,
    pub steps: usize,
    pub batch: usize,
    pub ctx: usize,
    pub lr: f64,
    pub grow_every: usize,
    pub trial_steps: usize,
    pub max_spaces: usize,
    pub beta: f64,
    pub eval_every: usize,
    pub think: usize,
    pub small: bool,
}

pub fn run(a: &Args, dev: &Device) -> Result<()> {
    let out = Path::new(&a.out);
    fs::create_dir_all(out)?;
    let train = Data::open(&Path::new(&a.data).join("train.bin"), a.ctx, a.batch, dev)?;
    let val = Data::open(&Path::new(&a.data).join("val.bin"), a.ctx, a.batch, dev)?;
    let (mut model, start) = if out.join("state.json").exists() {
        load(out, dev)?
    } else {
        let cfg = if a.small {
            Cfg { d: 96, spaces: 4, cells: 6, rank: 16, layers: 2, k: 2, ..Cfg::default() }
        } else {
            Cfg::default()
        };
        (Model::new(cfg, dev)?, 0)
    };
    model.cfg.think = a.think;
    println!("{:.1} M params, {:.1} M train tokens, {:?}", model.params() as f64 / 1e6, train.len() as f64 / 1e6, dev);
    let mut logfile = fs::OpenOptions::new().create(true).append(true).open(out.join("log.jsonl"))?;
    let mut log = |v: serde_json::Value| -> Result<()> {
        println!("{v}");
        writeln!(logfile, "{v}")?;
        Ok(())
    };
    let lr_at = |i: usize| {
        let warm = ((i + 1) as f64 / 300.0).min(1.0);
        a.lr * warm * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * i as f64 / a.steps as f64).cos()))
    };
    // optimiser moments are not saved: a resumed run re-warms them
    let mut opt = Opt::new();
    let (mut it, mut t0, mut acc, mut n) = (start, Instant::now(), 0.0, 0);
    while it < a.steps {
        acc += step(&model, &mut opt, &train, it as u64, lr_at(it))? as f64;
        it += 1;
        n += 1;
        if it % 20 == 0 || it == a.steps {
            let tok_s = (n * a.batch * train.ctx) as f64 / t0.elapsed().as_secs_f64();
            log(serde_json::json!({"step": it, "loss": acc / n as f64, "tok_s": tok_s as u64, "spaces": model.cfg.spaces}))?;
            (t0, acc, n) = (Instant::now(), 0.0, 0);
        }
        if it % a.eval_every == 0 || it == a.steps {
            log(serde_json::json!({"step": it, "val": evaluate(&model, &val, 16)?}))?;
            save(&model, out, it)?;
            (t0, acc, n) = (Instant::now(), 0.0, 0);
        }
        if a.grow_every > 0 && it % a.grow_every == 0 && model.cfg.spaces < a.max_spaces && it + a.trial_steps < a.steps {
            let (dirs, overlap, chance) = discover(&model, &train, 700_000_000 + it as u64)?;
            let mut rec = serde_json::json!({"step": it, "residual_overlap": overlap, "chance": chance});
            if overlap > (4.0 * chance).min(0.12) {
                // Same batches with and without the new space. Keep it only if the bits saved on the
                // corpus exceed beta x the bits needed to describe it (minimum description length).
                let mut candidate = model.duplicate()?;
                candidate.grow(&dirs)?;
                let added = candidate.params() - model.params();
                let mut losses = [0.0; 2];
                for (slot, m) in [&model, &candidate].into_iter().enumerate() {
                    let mut o = Opt::new();
                    for j in 0..a.trial_steps {
                        let warm = ((j + 1) as f64 / 50.0).min(1.0);
                        step(m, &mut o, &train, (it + j) as u64, lr_at(it) * warm)?;
                    }
                    losses[slot] = evaluate(m, &val, 32)?;
                }
                let gain = (losses[0] - losses[1]) * train.len() as f64 / std::f64::consts::LN_2;
                let cost = a.beta * 2.0 * added as f64; // ~2 bits per stored parameter
                let keep = gain > cost;
                if keep {
                    model = candidate;
                }
                rec = serde_json::json!({"step": it, "residual_overlap": overlap, "control": losses[0],
                    "candidate": losses[1], "gain_bits": gain, "cost_bits": cost, "accepted": keep,
                    "spaces": model.cfg.spaces});
                it += a.trial_steps;
                opt = Opt::new();
                save(&model, out, it)?;
            }
            log(rec)?;
            // reorganise: a space almost never selected is removed if the exam does not suffer
            let (x, _) = train.get(800_000_000 + it as u64)?;
            let routes = model.forward(&x, None, None, None)?.routes;
            let mut used = vec![0f32; model.cfg.spaces];
            for r in &routes {
                let v = r.to_vec2::<f32>()?;
                for row in &v {
                    let mut order: Vec<usize> = (0..row.len()).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                    order[..model.cfg.k].iter().for_each(|&s| used[s] += 1.0 / (v.len() * routes.len()) as f32);
                }
            }
            if let Some(s) = (0..used.len()).find(|&s| used[s] < 0.01 && model.cfg.spaces > model.cfg.k + 1) {
                let mut smaller = model.duplicate()?;
                smaller.prune(s)?;
                if evaluate(&smaller, &val, 16)? < evaluate(&model, &val, 16)? + 0.005 {
                    model = smaller;
                    opt = Opt::new();
                    save(&model, out, it)?;
                    log(serde_json::json!({"step": it, "pruned_space": s, "spaces": model.cfg.spaces}))?;
                }
            }
            (t0, acc, n) = (Instant::now(), 0.0, 0);
        }
    }
    save(&model, out, it)
}
