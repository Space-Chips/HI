//! Cognitive Weave v2: a sequence model made of composed semantic torsors. No attention.
//!
//! Each token is a screw motion {Ω, V} acting on C frames in each of S semantic spaces.
//! Reading is composing motions. Composition is associative, so training is a parallel prefix
//! scan and generation keeps a constant-size state. A space not selected for a token applies
//! the identity: nothing is computed into it and nothing is forgotten.
use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::ops::{log_softmax, sigmoid, softmax};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub struct Cfg {
    pub vocab: usize,
    pub d: usize,
    pub spaces: usize,
    pub cells: usize,
    pub rank: usize,
    pub layers: usize,
    pub k: usize,
    /// extra passes over the upper half of the layers, used when in doubt
    #[serde(default)]
    pub think: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { vocab: 16000, d: 384, spaces: 8, cells: 16, rank: 64, layers: 6, k: 3, think: 1 }
    }
}

macro_rules! layer {
    ($($f:ident),*) => {
        pub struct Layer { $(pub $f: Var),* }
        impl Layer {
            pub fn vars(&self) -> Vec<(&'static str, &Var)> { vec![$((stringify!($f), &self.$f)),*] }
            pub fn vars_mut(&mut self) -> Vec<(&'static str, &mut Var)> { vec![$((stringify!($f), &mut self.$f)),*] }
        }
    };
}
// mix: previous-token (bigram) context. tau: memory timescales. anchor: point where a torsor is read.
layer!(ln1w, ln1b, ln2w, ln2b, mix, router, win, wscr, wrd, wout, tau, anchor, upw, upb, downw, downb);

/// Per layer: composed torsors [B, S*C*16] and the previous token's features [B, d].
pub type State = Vec<Option<(Tensor, Tensor)>>;

pub struct Out {
    pub h: Tensor,
    pub mid: Tensor,
    pub state: State,
    pub routes: Vec<Tensor>,
    pub exit: bool,
}

/// Parameters owned by one space: (dimension that indexes spaces, width per space).
pub fn per_space(name: &str, rank: usize) -> Option<(usize, usize)> {
    match name.rsplit('.').next()? {
        "router" => Some((1, 1)),
        "win" => Some((1, rank)),
        "wout" => Some((0, rank)),
        "wscr" | "wrd" | "tau" | "anchor" => Some((0, 1)),
        _ => None,
    }
}

pub struct Model {
    pub cfg: Cfg,
    pub emb: Var,
    pub lnw: Var,
    pub lnb: Var,
    pub layers: Vec<Layer>,
    /// compute only the selected spaces (inference)
    pub sparse: bool,
    pub dev: Device,
}

fn randn(std: f64, shape: &[usize], dev: &Device) -> Result<Tensor> {
    Ok(Tensor::randn(0f32, std as f32, shape, dev)?)
}

fn norm(x: &Tensor, w: &Var, b: &Var) -> Result<Tensor> {
    let c = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    let n = c.broadcast_div(&(var + 1e-5)?.sqrt()?)?;
    Ok(n.broadcast_mul(w)?.broadcast_add(b)?)
}

/// `later @ earlier` for stacks of 4x4 transforms stored flat: both [B, T, F], F = 16 * cells.
pub fn compose(later: &Tensor, earlier: &Tensor) -> Result<Tensor> {
    let shape = later.dims().to_vec();
    let m = |t: &Tensor| -> Result<Tensor> { Ok(t.contiguous()?.reshape(((), 4, 4))?) };
    Ok(m(later)?.matmul(&m(earlier)?)?.reshape(shape)?)
}

/// All prefix compositions along dim 1: out[t] = m[t] @ ... @ m[0]. Work-efficient, log depth.
pub fn scan(m: &Tensor) -> Result<Tensor> {
    let (b, t, f) = m.dims3()?;
    if t == 1 {
        return Ok(m.clone());
    }
    let n = t / 2;
    let pairs = m.narrow(1, 0, 2 * n)?.contiguous()?.reshape((b, n, 2, f))?;
    let odd = scan(&compose(&pairs.narrow(2, 1, 1)?.squeeze(2)?, &pairs.narrow(2, 0, 1)?.squeeze(2)?)?)?;
    let mut evens = vec![m.narrow(1, 0, 1)?];
    let rest = (t - 1) / 2;
    if rest > 0 {
        let idx: Vec<u32> = (1..=rest as u32).map(|i| 2 * i).collect();
        let at = m.contiguous()?.index_select(&Tensor::new(idx, m.device())?, 1)?;
        evens.push(compose(&at, &odd.narrow(1, 0, rest)?)?);
    }
    let evens = Tensor::cat(&evens, 1)?;
    let mut out = vec![Tensor::stack(&[&evens.narrow(1, 0, n)?.contiguous()?, &odd], 2)?.reshape((b, 2 * n, f))?];
    if t % 2 == 1 {
        out.push(evens.narrow(1, n, 1)?);
    }
    Ok(Tensor::cat(&out, 1)?)
}

/// Token motion x -> sRx + (1-s)p as a 4x4 matrix. omega, point: [..,3]; keep, gate: [..].
/// gate = 0 gives exactly the identity.
pub fn screw(omega: &Tensor, point: &Tensor, keep: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let last = omega.rank() - 1;
    let half = (omega.broadcast_mul(&gate.unsqueeze(last)?)? * 0.5)?;
    let w = (half.sqr()?.sum(last)? + 1.0)?.sqrt()?.recip()?;
    let c = |t: &Tensor, i: usize| -> Result<Tensor> { Ok(t.narrow(last, i, 1)?.squeeze(last)?) };
    let (x, y, z) = ((c(&half, 0)? * &w)?, (c(&half, 1)? * &w)?, (c(&half, 2)? * &w)?);
    let s = (gate * keep.affine(-1.0, 1.0)?)?.affine(-1.0, 1.0)?;
    let t = point.broadcast_mul(&s.affine(-1.0, 1.0)?.unsqueeze(last)?)?;
    let two = |a: Tensor| -> Result<Tensor> { Ok((a * 2.0)?) };
    let diag = |a: &Tensor, b: &Tensor| -> Result<Tensor> { Ok((&s * two((a.sqr()? + b.sqr()?)?)?.affine(-1.0, 1.0)?)?) };
    let off = |a: &Tensor, b: &Tensor, c: &Tensor, d: &Tensor, sign: f64| -> Result<Tensor> {
        Ok((&s * two(((a * b)? + ((c * d)? * sign)?)?)?)?)
    };
    let zero = s.zeros_like()?;
    let one = s.ones_like()?;
    let m = [
        diag(&y, &z)?, off(&x, &y, &z, &w, -1.0)?, off(&x, &z, &y, &w, 1.0)?, c(&t, 0)?,
        off(&x, &y, &z, &w, 1.0)?, diag(&x, &z)?, off(&y, &z, &x, &w, -1.0)?, c(&t, 1)?,
        off(&x, &z, &y, &w, -1.0)?, off(&y, &z, &x, &w, 1.0)?, diag(&x, &y)?, c(&t, 2)?,
        zero.clone(), zero.clone(), zero, one,
    ];
    Ok(Tensor::stack(&m, s.rank())?)
}

/// Inactive spaces apply the identity, so only the active motions need composing: gather them per
/// (sequence, space), scan that shorter list, then carry each result forward in time. Exact.
fn sparse_scan(omega: &Tensor, point: &Tensor, keep: &Tensor, g: &Tensor, act: &[Vec<f32>], b: usize, t: usize) -> Result<Tensor> {
    let (bt, s, cells, _) = omega.dims4()?;
    let dev = omega.device();
    let mut lists = vec![Vec::new(); b * s];
    let mut count = Vec::with_capacity(bt * s);
    for i in 0..bt {
        for j in 0..s {
            let l: &mut Vec<u32> = &mut lists[i / t * s + j];
            if act[i][j] > 0.0 {
                l.push((i * s + j) as u32);
            }
            count.push((i / t * s + j, l.len()));
        }
    }
    let len = lists.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let pad = (bt * s) as u32; // a zero row: gate 0, hence identity
    let src: Vec<u32> = lists.iter().flat_map(|l| l.iter().copied().chain(std::iter::repeat(pad)).take(len)).collect();
    let src = Tensor::from_vec(src, b * s * len, dev)?;
    let pick = |x: &Tensor, w: usize| -> Result<Tensor> {
        let flat = x.contiguous()?.reshape((bt * s, w))?;
        Ok(Tensor::cat(&[&flat, &Tensor::zeros((1, w), DType::F32, dev)?], 0)?.index_select(&src, 0)?)
    };
    let n = b * s * len;
    let m = screw(&pick(omega, cells * 3)?.reshape((n, cells, 3))?, &pick(point, cells * 3)?.reshape((n, cells, 3))?,
        &pick(keep, cells)?, &pick(g, cells)?)?;
    let done = scan(&m.reshape((b * s, len, cells * 16))?)?.reshape((n, cells * 16))?;
    let eye: Vec<f32> = (0..cells * 16).map(|i| if i % 16 % 5 == 0 { 1.0 } else { 0.0 }).collect();
    let back: Vec<u32> = count.iter().map(|&(l, c)| if c == 0 { n as u32 } else { (l * len + c - 1) as u32 }).collect();
    let all = Tensor::cat(&[&done, &Tensor::from_vec(eye, (1, cells * 16), dev)?], 0)?;
    Ok(all.index_select(&Tensor::from_vec(back, bt * s, dev)?, 0)?.reshape((b, t, s * cells * 16))?)
}

impl Layer {
    fn new(c: &Cfg, dev: &Device) -> Result<Self> {
        let (d, s, n, r) = (c.d, c.spaces, c.cells, c.rank);
        let v = |t: Result<Tensor>| -> Result<Var> { Ok(Var::from_tensor(&t?)?) };
        let zeros = |sh: &[usize]| -> Result<Tensor> { Ok(Tensor::zeros(sh, DType::F32, dev)?) };
        let ones = |sh: &[usize]| -> Result<Tensor> { Ok(Tensor::ones(sh, DType::F32, dev)?) };
        // 1-keep spread log-uniformly: from short to very long memory
        let tau: Vec<f32> = (0..s * n)
            .map(|i| {
                let forget = 10f32.powf(-0.3 - 2.4 * (i % n) as f32 / (n.max(2) - 1) as f32);
                ((1.0 - forget) / forget).ln()
            })
            .collect();
        let inv = |x: usize| (x as f64).powf(-0.5);
        Ok(Layer {
            ln1w: v(ones(&[d]))?,
            ln1b: v(zeros(&[d]))?,
            ln2w: v(ones(&[d]))?,
            ln2b: v(zeros(&[d]))?,
            mix: v(zeros(&[d]))?,
            router: v(randn(inv(d), &[d, s], dev))?,
            win: v(randn(inv(d), &[d, s * r], dev))?,
            wscr: v(randn(0.5 * inv(r), &[s, r, n * 7], dev))?,
            wrd: v(randn(inv(n * 7), &[s, n * 7, r], dev))?,
            wout: v(randn(inv(r * s * c.layers), &[s * r, d], dev))?,
            tau: v(Ok(Tensor::from_vec(tau, (s, n), dev)?))?,
            anchor: v(randn(0.6, &[s, n, 3], dev))?,
            upw: v(randn(inv(d), &[d, 4 * d], dev))?,
            upb: v(zeros(&[4 * d]))?,
            downw: v(randn(inv(2 * d * c.layers), &[2 * d, d], dev))?,
            downb: v(zeros(&[d]))?,
        })
    }

    /// h: [B,T,d]. Returns (h, state, router logits [B*T,S]).
    fn forward(&self, c: &Cfg, h: &Tensor, state: Option<&(Tensor, Tensor)>, sparse: bool)
        -> Result<(Tensor, (Tensor, Tensor), Tensor)> {
        let (b, t, d) = h.dims3()?;
        let (s, cells, r, bt) = (c.spaces, c.cells, c.rank, b * t);
        let n = norm(h, &self.ln1w, &self.ln1b)?;
        let first = match state {
            Some((_, p)) => p.unsqueeze(1)?,
            None => Tensor::zeros((b, 1, d), DType::F32, h.device())?,
        };
        let prev = if t > 1 { Tensor::cat(&[&first, &n.narrow(1, 0, t - 1)?], 1)? } else { first };
        let x = (&n + prev.broadcast_mul(&self.mix)?)?.reshape((bt, d))?;

        let logits = x.matmul(&self.router)?;
        let kth = logits.detach().contiguous()?.sort_last_dim(false)?.0.narrow(1, c.k.min(s) - 1, 1)?;
        let mask = logits.detach().broadcast_ge(&kth)?.to_dtype(DType::F32)?;
        let gate = (sigmoid(&logits)? * &mask)?;

        let z = x.matmul(&self.win)?.gelu()?.reshape((bt, s, r))?.transpose(0, 1)?.contiguous()?;
        let raw = z.matmul(&self.wscr)?.transpose(0, 1)?.contiguous()?.reshape((bt, s, cells, 7))?;
        let omega = raw.narrow(3, 0, 3)?.contiguous()?;
        let point = raw.narrow(3, 3, 3)?.contiguous()?;
        let gam = raw.narrow(3, 6, 1)?.squeeze(3)?;
        let g = gate.unsqueeze(2)?.broadcast_as((bt, s, cells))?.contiguous()?;
        let keep = sigmoid(&gam.broadcast_add(&self.tau)?)?;
        let mut composed = if sparse && c.k < s && t > 1 {
            sparse_scan(&omega, &point, &keep, &g, &mask.to_vec2::<f32>()?, b, t)?
        } else {
            scan(&screw(&omega, &point, &keep, &g)?.reshape((b, t, s * cells * 16))?)?
        };
        if let Some((m0, _)) = state {
            composed = compose(&composed, &m0.unsqueeze(1)?.broadcast_as(composed.shape())?)?;
        }

        // Read each state torsor {Ω, V} at its anchor, plus its comoment with the token's screw.
        let st = composed.reshape(vec![bt, s, cells, 4, 4])?;
        let rows = st.narrow(3, 0, 3)?;
        let a = rows.narrow(4, 0, 3)?;
        let v = rows.narrow(4, 3, 1)?.squeeze(4)?;
        let at = self.anchor.reshape(vec![1, s, cells, 1, 3])?;
        let vel = (a.broadcast_mul(&at)?.sum(4)? + &v)?;
        let e = |i: usize, j: usize| -> Result<Tensor> { Ok(a.narrow(3, i, 1)?.narrow(4, j, 1)?.squeeze(4)?) };
        let res = (Tensor::cat(&[(e(2, 1)? - e(1, 2)?)?, (e(0, 2)? - e(2, 0)?)?, (e(1, 0)? - e(0, 1)?)?], 3)? * 0.5)?;
        let omega_g = omega.broadcast_mul(&g.unsqueeze(3)?)?;
        let co = ((omega_g * &v)?.sum_keepdim(3)? + (&res * point.broadcast_mul(&g.unsqueeze(3)?)?)?.sum_keepdim(3)?)?;
        let f = Tensor::cat(&[&vel, &res, &co], 3)?.reshape((bt, s, cells * 7))?.transpose(0, 1)?.contiguous()?;
        let y = f.matmul(&self.wrd)?.gelu()?.transpose(0, 1)?.contiguous()?.reshape((bt, s * r))?;
        let h = (h + y.matmul(&self.wout)?.reshape((b, t, d))?)?;

        // gated mixing in the common space that links all the spaces
        let up = norm(&h, &self.ln2w, &self.ln2b)?.reshape((bt, d))?.matmul(&self.upw)?.broadcast_add(&self.upb)?;
        let ff = (up.narrow(1, 0, 2 * d)? * sigmoid(&up.narrow(1, 2 * d, 2 * d)?)?)?;
        let h = (h + ff.matmul(&self.downw)?.broadcast_add(&self.downb)?.reshape((b, t, d))?)?;

        let next = (composed.narrow(1, t - 1, 1)?.squeeze(1)?.detach(), n.narrow(1, t - 1, 1)?.squeeze(1)?.detach());
        Ok((h, next, logits))
    }
}

impl Model {
    pub fn new(cfg: Cfg, dev: &Device) -> Result<Self> {
        Ok(Model {
            cfg,
            emb: Var::from_tensor(&randn(0.02, &[cfg.vocab, cfg.d], dev)?)?,
            lnw: Var::from_tensor(&Tensor::ones(cfg.d, DType::F32, dev)?)?,
            lnb: Var::from_tensor(&Tensor::zeros(cfg.d, DType::F32, dev)?)?,
            layers: (0..cfg.layers).map(|_| Layer::new(&cfg, dev)).collect::<Result<_>>()?,
            sparse: true,
            dev: dev.clone(),
        })
    }

    pub fn vars(&self) -> Vec<(String, &Var)> {
        let mut v = vec![("emb".into(), &self.emb), ("lnw".into(), &self.lnw), ("lnb".into(), &self.lnb)];
        for (i, l) in self.layers.iter().enumerate() {
            v.extend(l.vars().into_iter().map(|(n, x)| (format!("{i}.{n}"), x)));
        }
        v
    }

    pub fn params(&self) -> usize {
        self.vars().iter().map(|(_, v)| v.elem_count()).sum()
    }

    pub fn duplicate(&self) -> Result<Self> {
        let mut m = Model::new(self.cfg, &self.dev)?;
        let copy = |v: &Var| -> Result<Var> { Ok(Var::from_tensor(&v.as_detached_tensor().copy()?)?) };
        m.emb = copy(&self.emb)?;
        m.lnw = copy(&self.lnw)?;
        m.lnb = copy(&self.lnb)?;
        for (to, from) in m.layers.iter_mut().zip(&self.layers) {
            for ((_, a), (_, b)) in to.vars_mut().into_iter().zip(from.vars()) {
                *a = copy(b)?;
            }
        }
        Ok(m)
    }

    /// Next-token logits [N, vocab] from features [.., d].
    pub fn head(&self, h: &Tensor) -> Result<Tensor> {
        let n = norm(h, &self.lnw, &self.lnb)?.reshape(((), self.cfg.d))?;
        Ok(n.matmul(&self.emb.t()?.contiguous()?)?)
    }

    fn mid(&self) -> usize {
        (self.cfg.layers / 2).max(1)
    }

    /// ids: [B,T] u32. The upper layers are applied `passes` extra times (default cfg.think).
    /// `budget` (generation only): stop after a pass once next-token confidence exceeds it; passes not
    /// run apply the identity, so their state carries over unchanged.
    pub fn forward(&self, ids: &Tensor, state: Option<&State>, passes: Option<usize>, budget: Option<f32>) -> Result<Out> {
        let (b, t) = ids.dims2()?;
        let (l, mid) = (self.cfg.layers, self.mid());
        let mut h = self.emb.index_select(&ids.flatten_all()?, 0)?.reshape((b, t, self.cfg.d))?;
        let passes = passes.unwrap_or(self.cfg.think);
        let slots = l + self.cfg.think.max(passes) * (l - mid);
        let mut next: State = state.cloned().unwrap_or_default();
        next.resize(slots.max(next.len()), None);
        let (mut routes, mut middle, mut exit) = (Vec::new(), None, false);
        let order = (0..l).chain((0..passes).flat_map(move |_| mid..l));
        let total = l + passes * (l - mid);
        for (i, j) in order.enumerate() {
            let prior = state.and_then(|s| s.get(i)).and_then(Option::as_ref);
            let (out, st, logits) = self.layers[j].forward(&self.cfg, &h, prior, self.sparse)?;
            h = out;
            next[i] = Some(st);
            routes.push(logits);
            if i + 1 == mid {
                middle = Some(h.clone());
            }
            if j + 1 == l && i + 1 < total {
                if let (Some(tau), Some(_)) = (budget, state) {
                    let p = softmax(&self.head(&h.narrow(1, t - 1, 1)?)?, 1)?;
                    if p.max(1)?.min(0)?.to_scalar::<f32>()? > tau {
                        exit = true;
                        break;
                    }
                }
            }
        }
        Ok(Out { mid: middle.unwrap_or_else(|| h.clone()), h, state: next, routes, exit })
    }

    /// Negative log-likelihood of each target, [B*T].
    pub fn nll(&self, h: &Tensor, y: &Tensor) -> Result<Tensor> {
        let logp = log_softmax(&self.head(h)?, 1)?;
        Ok(logp.gather(&y.flatten_all()?.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?)
    }

    /// (training objective, main cross-entropy)
    pub fn loss(&self, x: &Tensor, y: &Tensor, passes: usize) -> Result<(Tensor, Tensor)> {
        let out = self.forward(x, None, Some(passes), None)?;
        let ce = self.nll(&out.h, y)?.mean_all()?;
        let exit_ce = self.nll(&out.mid, y)?.mean_all()?;
        // keep the router from collapsing onto a few spaces
        let mut use_ = softmax(&out.routes[0], 1)?.mean(0)?;
        for r in &out.routes[1..] {
            use_ = (use_ + softmax(r, 1)?.mean(0)?)?;
        }
        let use_ = (use_ / out.routes.len() as f64)?;
        let balance = (&use_ * (&use_ * self.cfg.spaces as f64)?.clamp(1e-9, 1e9)?.log()?)?.sum_all()?;
        let total = ((&ce + (exit_ce * 0.2)?)? + (balance * 0.01)?)?;
        Ok((total, ce.detach()))
    }

    /// Remove a space that is not earning its place.
    pub fn prune(&mut self, space: usize) -> Result<()> {
        let r = self.cfg.rank;
        for l in &mut self.layers {
            for (name, v) in l.vars_mut() {
                let Some((dim, unit)) = per_space(name, r) else { continue };
                let t = v.as_detached_tensor();
                let (start, end, all) = (space * unit, (space + 1) * unit, t.dim(dim)?);
                let mut parts = Vec::new();
                if start > 0 {
                    parts.push(t.narrow(dim, 0, start)?);
                }
                if end < all {
                    parts.push(t.narrow(dim, end, all - end)?);
                }
                *v = Var::from_tensor(&Tensor::cat(&parts, dim)?.contiguous()?)?;
            }
        }
        self.cfg.spaces -= 1;
        Ok(())
    }

    /// Add one semantic space whose read-in is aligned with `dirs` [d, rank].
    /// Its write-out starts at zero: it has to earn its contribution.
    pub fn grow(&mut self, dirs: &Tensor) -> Result<()> {
        let (d, n, r) = (self.cfg.d, self.cfg.cells, self.cfg.rank);
        let dev = self.dev.clone();
        for l in &mut self.layers {
            let add = |v: &mut Var, new: Tensor, dim: usize| -> Result<()> {
                *v = Var::from_tensor(&Tensor::cat(&[&v.as_detached_tensor(), &new], dim)?.contiguous()?)?;
                Ok(())
            };
            add(&mut l.router, dirs.narrow(1, 0, 1)?, 1)?;
            add(&mut l.win, dirs.clone(), 1)?;
            add(&mut l.wscr, randn(0.5 * (r as f64).powf(-0.5), &[1, r, n * 7], &dev)?, 0)?;
            add(&mut l.wrd, randn(((n * 7) as f64).powf(-0.5), &[1, n * 7, r], &dev)?, 0)?;
            add(&mut l.wout, Tensor::zeros((r, d), DType::F32, &dev)?, 0)?;
            let tau = l.tau.narrow(0, 0, 1)?.detach().copy()?;
            add(&mut l.tau, tau, 0)?;
            add(&mut l.anchor, randn(0.6, &[1, n, 3], &dev)?, 0)?;
        }
        self.cfg.spaces += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(k: usize) -> Model {
        let cfg = Cfg { vocab: 50, d: 16, spaces: 3, cells: 2, rank: 4, layers: 2, k, think: 1 };
        Model::new(cfg, &Device::Cpu).unwrap()
    }
    fn ids(v: &[u32]) -> Tensor {
        Tensor::new(v, &Device::Cpu).unwrap().reshape((1, v.len())).unwrap()
    }
    fn close(a: &Tensor, b: &Tensor) {
        let d = (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(d < 1e-4, "max difference {d}");
    }

    #[test]
    fn scan_is_sequential_composition() {
        for t in [1, 2, 7, 8] {
            let m = Tensor::randn(0f32, 0.5, (2, t, 32), &Device::Cpu).unwrap();
            let mut acc = m.narrow(1, 0, 1).unwrap();
            let mut all = vec![acc.clone()];
            for i in 1..t {
                acc = compose(&m.narrow(1, i, 1).unwrap(), &acc).unwrap();
                all.push(acc.clone());
            }
            close(&scan(&m).unwrap(), &Tensor::cat(&all, 1).unwrap());
        }
    }

    #[test]
    fn step_by_step_equals_parallel_and_sparse_equals_dense() {
        let mut m = tiny(2);
        let seq = [3, 9, 27, 4, 11, 40, 2];
        m.sparse = false;
        let full = m.forward(&ids(&seq), None, None, None).unwrap().h;
        m.sparse = true;
        close(&full, &m.forward(&ids(&seq), None, None, None).unwrap().h);
        for sparse in [false, true] {
            m.sparse = sparse;
            let mut state: Option<State> = None;
            for (i, &tok) in seq.iter().enumerate() {
                let o = m.forward(&ids(&[tok]), state.as_ref(), None, None).unwrap();
                close(&o.h, &full.narrow(1, i, 1).unwrap());
                state = Some(o.state);
            }
        }
    }

    #[test]
    fn unselected_space_is_identity() {
        let z = Tensor::randn(0f32, 1.0, (4, 3), &Device::Cpu).unwrap();
        let zero = Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap();
        let eye: Vec<f32> = (0..64).map(|i| if i % 16 % 5 == 0 { 1.0 } else { 0.0 }).collect();
        close(&screw(&z, &z, &zero, &zero).unwrap(), &Tensor::from_vec(eye, (4, 16), &Device::Cpu).unwrap());
    }

    #[test]
    fn metal_gradients_match_cpu() {
        let Ok(gpu) = Device::new_metal(0) else { return };
        let cpu = tiny(2);
        let mut m = Model::new(cpu.cfg, &gpu).unwrap();
        let to = |v: &Var| Var::from_tensor(&v.as_detached_tensor().to_device(&gpu).unwrap()).unwrap();
        m.emb = to(&cpu.emb);
        m.lnw = to(&cpu.lnw);
        m.lnb = to(&cpu.lnb);
        for (a, b) in m.layers.iter_mut().zip(&cpu.layers) {
            for ((_, x), (_, y)) in a.vars_mut().into_iter().zip(b.vars()) {
                *x = to(y);
            }
        }
        let seq: Vec<u32> = (0..64).map(|i| (i * 7) % 11).collect();
        let grads = |m: &Model| {
            let x = Tensor::new(seq.as_slice(), &m.dev).unwrap().reshape((2, 32)).unwrap();
            m.loss(&x, &x, 1).unwrap().0.backward().unwrap()
        };
        let (a, b) = (grads(&cpu), grads(&m));
        for ((_, x), (_, y)) in cpu.vars().into_iter().zip(m.vars()) {
            close(a.get(x.as_tensor()).unwrap(), &b.get(y.as_tensor()).unwrap().to_device(&Device::Cpu).unwrap());
        }
    }

    #[test]
    fn growth_starts_silent_and_trains() {
        let mut m = tiny(8);
        let x = ids(&[1, 2, 3, 4]);
        let before = m.forward(&x, None, None, None).unwrap().h;
        m.grow(&Tensor::randn(0f32, 0.2, (16, 4), &Device::Cpu).unwrap()).unwrap();
        close(&before, &m.forward(&x, None, None, None).unwrap().h);
        let g = m.loss(&x, &x, 1).unwrap().0.backward().unwrap();
        for (name, v) in m.vars() {
            assert!(g.get(v.as_tensor()).is_some(), "no gradient for {name}");
        }
    }
}
