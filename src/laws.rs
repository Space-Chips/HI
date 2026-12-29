//! Law discovery from observations, with meta-learning: the search is ordered by the minimum
//! description length, and every validated law makes its operators cheaper and becomes a new
//! reusable operator. So the strategy itself improves with experience.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub enum Expr {
    Var(usize),
    Const(f64),
    Op(usize, Box<Expr>, Box<Expr>), // 0..4 = + - * /, 4.. = library laws
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct Memory {
    pub used: [u32; 4],
    pub library: Vec<Expr>, // two-variable laws discovered earlier
}

pub struct Law {
    pub expr: Expr,
    pub scale: f64,
    pub tried: usize,
}

fn eval(e: &Expr, x: &[f64], lib: &[Expr]) -> f64 {
    match e {
        Expr::Var(i) => x[*i],
        Expr::Const(c) => *c,
        Expr::Op(o, a, b) => {
            let (a, b) = (eval(a, x, lib), eval(b, x, lib));
            match o {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 => a / b,
                _ => eval(&lib[o - 4], &[a, b], lib),
            }
        }
    }
}

pub fn text(e: &Expr) -> String {
    match e {
        Expr::Var(i) => ["a", "b", "c", "d"][*i % 4].into(),
        Expr::Const(c) => format!("{c}"),
        Expr::Op(o, a, b) if *o < 4 => format!("({} {} {})", text(a), ["+", "-", "*", "/"][*o], text(b)),
        Expr::Op(o, a, b) => format!("L{}({}, {})", o - 4, text(a), text(b)),
    }
}

impl Memory {
    pub fn load(path: &Path) -> Memory {
        std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    /// Cheapest law y = k * f(x) that fits `rows` (inputs..., output) exactly.
    pub fn search(&self, rows: &[Vec<f64>]) -> Option<Law> {
        let vars = rows.first()?.len().checked_sub(1)?;
        // cost in half bits from how often each operator appeared in validated laws
        let total: u32 = self.used.iter().sum::<u32>() + 4;
        let mut ops: Vec<(usize, usize)> = (0..4)
            .map(|o| (o, (-((self.used[o] + 1) as f64 / total as f64).log2()).round().clamp(1.0, 4.0) as usize))
            .collect();
        ops.extend((0..self.library.len()).map(|i| (4 + i, 3)));
        let target: Vec<f64> = rows.iter().map(|r| r[vars]).collect();
        let mut bank: Vec<Vec<(Expr, Vec<f64>)>> = vec![Vec::new(); 20];
        let (mut seen, mut tried) = (HashSet::new(), 0);
        for cost in 1..20usize {
            let mut fresh = Vec::new();
            if cost == 2 {
                fresh.extend((0..vars).map(Expr::Var));
            }
            if cost == 4 {
                fresh.extend([1.0, 2.0].map(Expr::Const));
            }
            let mut level: Vec<(Expr, Vec<f64>)> = fresh.into_iter()
                .map(|e| {
                    let v = rows.iter().map(|r| eval(&e, r, &self.library)).collect();
                    (e, v)
                })
                .collect();
            for &(op, price) in &ops {
                let Some(rest) = cost.checked_sub(price) else { continue };
                for left in 1..rest {
                    for (a, va) in &bank[left] {
                        for (b, vb) in &bank[rest - left] {
                            let v: Vec<f64> = va.iter().zip(vb).map(|(&x, &y)| match op {
                                0 => x + y,
                                1 => x - y,
                                2 => x * y,
                                3 => x / y,
                                _ => eval(&self.library[op - 4], &[x, y], &self.library),
                            }).collect();
                            level.push((Expr::Op(op, Box::new(a.clone()), Box::new(b.clone())), v));
                            if level.len() > 200_000 {
                                return None;
                            }
                        }
                    }
                }
            }
            for (e, v) in level {
                tried += 1;
                if tried > 1_500_000 {
                    return None;
                }
                if !v.iter().all(|x| x.is_finite()) || !seen.insert(v.iter().map(|x| (x * 1e6).round() as i64).collect::<Vec<_>>()) {
                    continue;
                }
                let k = target[0] / v[0];
                // constants are limited to simple fractions, otherwise 4 points fit anything
                let simple = k.is_finite() && k != 0.0 && ((k * 6.0).round() - k * 6.0).abs() < 1e-9 && k.abs() <= 12.0;
                if simple && v.iter().zip(&target).all(|(x, y)| (k * x - y).abs() <= 1e-6 * y.abs().max(1.0)) {
                    return Some(Law { expr: e, scale: k, tried });
                }
                bank[cost].push((e, v));
            }
        }
        None
    }

    pub fn predict(&self, law: &Law, x: &[f64]) -> f64 {
        law.scale * eval(&law.expr, x, &self.library)
    }

    /// Learn from a validated law: its operators become cheaper, the law itself becomes reusable.
    pub fn remember(&mut self, law: &Law) {
        fn walk(e: &Expr, used: &mut [u32; 4], vars: &mut HashSet<usize>) {
            match e {
                Expr::Var(i) => drop(vars.insert(*i)),
                Expr::Const(_) => {}
                Expr::Op(o, a, b) => {
                    if *o < 4 {
                        used[*o] += 1;
                    }
                    walk(a, used, vars);
                    walk(b, used, vars);
                }
            }
        }
        let mut vars = HashSet::new();
        walk(&law.expr, &mut self.used, &mut vars);
        let compound = matches!(&law.expr, Expr::Op(_, a, b) if matches!(**a, Expr::Op(..)) || matches!(**b, Expr::Op(..)));
        if compound && vars.len() == 2 && vars.contains(&0) && vars.contains(&1) && self.library.len() < 6
            && !self.library.contains(&law.expr) {
            self.library.push(law.expr.clone());
        }
    }
}

/// `cw law data.csv`: discover on the first rows, validate on the others, remember if it holds.
pub fn run(file: &str, store: &Path, predict: Option<&str>) -> Result<()> {
    let parse = |line: &str| line.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<Vec<_>, _>>().ok();
    let rows: Vec<Vec<f64>> = std::fs::read_to_string(file)?.lines().filter_map(parse).collect();
    anyhow::ensure!(rows.len() >= 4, "need at least 4 numeric rows: inputs...,result");
    let fit = (rows.len() * 2 / 3).max(3);
    let mut memory = Memory::load(store);
    let law = memory.search(&rows[..fit]).context("no law found within the search budget")?;
    println!("law: result = {} * {}   ({} candidates tried)", law.scale, text(&law.expr), law.tried);
    let good = rows[fit..].iter().filter(|r| (memory.predict(&law, r) - r[r.len() - 1]).abs() <= 1e-6 * r[r.len() - 1].abs().max(1.0)).count();
    println!("held-out rows predicted: {good}/{}", rows.len() - fit);
    if let Some(x) = predict.and_then(parse) {
        anyhow::ensure!(x.len() + 1 == rows[0].len(), "wrong number of inputs");
        println!("prediction: {}", memory.predict(&law, &x));
    }
    if good == rows.len() - fit && good > 0 {
        memory.remember(&law);
        std::fs::write(store, serde_json::to_vec(&memory)?)?;
        println!("validated and remembered");
    }
    Ok(())
}

/// Exam on hidden laws: success from 4 examples, extrapolation far outside them, and whether
/// experience makes discovery cheaper.
pub fn exam() {
    let laws: [(&str, fn(f64, f64) -> f64); 8] = [
        ("a*b", |a, b| a * b), ("a/b", |a, b| a / b), ("a*a*b", |a, b| a * a * b), ("a*b*b/2", |a, b| a * b * b / 2.0),
        ("a/(b*b)", |a, b| a / (b * b)), ("a*a/b", |a, b| a * a / b), ("a*b+a", |a, b| a * b + a), ("a*a*b*b", |a, b| a * a * b * b),
    ];
    let mut experienced = Memory::default();
    let (mut found, mut extrapolated, mut cold, mut warm) = (0, 0, 0, 0);
    for (name, f) in laws {
        let rows: Vec<Vec<f64>> = [(2.0, 3.0), (4.0, 3.0), (5.0, 2.0), (7.0, 4.0)].iter().map(|&(a, b)| vec![a, b, f(a, b)]).collect();
        let (fresh, used) = (Memory::default().search(&rows), experienced.search(&rows));
        let Some(law) = used else {
            println!("  {name:10} not found");
            continue;
        };
        found += 1;
        let ok = [(31.0, 17.0), (0.5, 9.0), (120.0, 0.25)].iter()
            .all(|&(a, b)| (experienced.predict(&law, &[a, b]) - f(a, b)).abs() <= 1e-6 * f(a, b).abs().max(1.0));
        extrapolated += ok as u32;
        if let Some(fresh) = fresh {
            cold += fresh.tried;
            warm += law.tried;
        }
        println!("  {name:10} -> {} * {}  ({} tried){}", law.scale, text(&law.expr), law.tried, if ok { "" } else { "  WRONG outside the examples" });
        if ok {
            experienced.remember(&law);
        }
    }
    println!("learning from 4 examples : {found}/8 found");
    println!("generalisation           : {extrapolated}/8 correct far outside the examples");
    println!("self-improvement         : {cold} candidates without experience, {warm} with");
}
