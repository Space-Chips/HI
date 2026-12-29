mod agent;
mod cognitive;
mod data;
mod knowledge;
mod laws;
mod model;
mod tools;
mod train;

use anyhow::{Context, Result};
use candle_core::Device;
use std::collections::HashMap;
use std::path::Path;

const HELP: &str = "cw data     [--limit N] [--vocab 16000]
cw train    [--steps 30000] [--batch 16] [--ctx 256] [--lr 0.001] [--grow-every 3000] [--trial-steps 300]
            [--max-spaces 16] [--beta 1] [--eval-every 500] [--small 1]
cw gen      \"prompt\" [--budget 0.9] [--n 120]
cw analogy  \"A\" \"B\" \"C\"      apply the transformation A->B to C
cw hypo     \"A\" \"B\"          compose / transfer two ideas, rank by J(H)
cw inspect  \"text\"           which spaces each token moves
cw bench                    dense vs selective vs adaptive
cw know                     build the typed memory, derive and test hypotheses
cw learn    file.txt        remember facts instantly
cw what     concept up|down consequences of an intervention
cw ask      \"question\"      retrieve, think, verify
cw study    name file.txt   learn a new field without forgetting [--steps 600]
cw teach    name pairs.tsv  learn a transformation from A<tab>B lines
cw apply    name \"text\"
cw law      table.csv       discover a law (rows: inputs...,result) [--predict 3,7]
cw exam                     learning, generalisation, self-improvement, relational tests
common: [--data data] [--out runs/cw] [--cpu 1]";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let (mut flags, mut pos) = (HashMap::new(), Vec::new());
    while let Some(a) = args.next() {
        match a.strip_prefix("--") {
            Some(k) => drop(flags.insert(k.to_string(), args.next().with_context(|| format!("--{k} needs a value"))?)),
            None => pos.push(a),
        }
    }
    fn get<T: std::str::FromStr>(f: &HashMap<String, String>, k: &str, default: T) -> Result<T> {
        match f.get(k) {
            Some(v) => v.parse().ok().with_context(|| format!("bad --{k} {v}")),
            None => Ok(default),
        }
    }
    let data = get(&flags, "data", "data".to_string())?;
    let out = get(&flags, "out", "runs/cw".to_string())?;
    let arg = |i: usize| pos.get(i).map(String::as_str).context(HELP);
    // Cognitive commands never require a neural checkpoint or a GPU.
    match cmd.as_str() {
        "ask" | "gen" | "inspect" => {
            let state = cognitive::State::load(&data)?;
            let (answer, trace) = state.answer(arg(0)?);
            if cmd == "inspect" { println!("{}", serde_json::to_string_pretty(&trace)?); }
            else { println!("{answer}"); }
            return Ok(());
        }
        "learn" | "study" | "init" => {
            let (text, source) = match cmd.as_str() {
                "init" => (include_str!("../resources/starter.txt").to_string(), "bundled starter".to_string()),
                "study" => (std::fs::read_to_string(arg(1)?)?, arg(0)?.to_string()),
                _ => (std::fs::read_to_string(arg(0)?)?, arg(0)?.to_string()),
            };
            let mut state = cognitive::State::load(&data)?;
            let (claims, laws, skipped) = state.learn(&text, &source);
            state.save(&data)?;
            println!("{claims} claims, {laws} laws, {skipped} unrecognized sentences");
            return Ok(());
        }
        "retract" => {
            let mut state = cognitive::State::load(&data)?;
            state.retract(arg(0)?.parse()?)?;
            state.save(&data)?;
            println!("Claim retracted.");
            return Ok(());
        }
        "retract-source" => {
            let mut state = cognitive::State::load(&data)?;
            state.retract_source(arg(0)?);
            state.save(&data)?;
            println!("Source retracted.");
            return Ok(());
        }
        "hypotheses" | "atlas" => {
            let state = cognitive::State::load(&data)?;
            if cmd == "hypotheses" { println!("{}", serde_json::to_string_pretty(&state.hypotheses())?); }
            else { println!("{}", serde_json::to_string_pretty(&state)?); }
            return Ok(());
        }
        "practice" => {
            let mut state = cognitive::State::load(&data)?;
            let exercises = std::fs::read_to_string(arg(0)?)?;
            let (mut correct, mut total) = (0, 0);
            for line in exercises.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
                let Some((question, expected)) = line.split_once('\t') else {
                    anyhow::bail!("practice rows must contain question, tab, expected phrase");
                };
                anyhow::ensure!(!expected.trim().is_empty(), "empty expected phrase");
                let (answer, trace) = state.answer(question);
                let matched = answer.to_lowercase().contains(&expected.trim().to_lowercase());
                let strategy = if trace.inference.is_some() { "law" }
                    else if question.to_lowercase().starts_with("why ") { "cause" }
                    else if question.to_lowercase().starts_with("what is ") { "definition" } else { "relation" };
                state.feedback(strategy, matched)?;
                println!("{} | {} | {}", if matched { "match" } else { "miss" }, question, answer);
                correct += matched as usize;
                total += 1;
            }
            state.save(&data)?;
            println!("{correct}/{total} expected phrases matched");
            return Ok(());
        }
        "feedback" => {
            let success = match arg(1)? { "good" => true, "bad" => false, _ => anyhow::bail!("use good or bad") };
            let mut state = cognitive::State::load(&data)?;
            state.feedback(arg(0)?, success)?;
            state.save(&data)?;
            println!("Feedback recorded.");
            return Ok(());
        }
        _ => (),
    }
    let cmd = cmd.strip_prefix("neural-").unwrap_or(&cmd).to_string();
    let dev = if flags.contains_key("cpu") { Device::Cpu } else { Device::metal_if_available(0)? };
    dev.set_seed(0).ok();
    let n = get(&flags, "n", 120)?;

    match cmd.as_str() {
        "data" => data::run(Path::new(&data), get(&flags, "limit", usize::MAX)?, get(&flags, "vocab", 16000)?),
        "train" => train::run(
            &train::Args {
                data,
                out,
                steps: get(&flags, "steps", 30000)?,
                batch: get(&flags, "batch", 8)?,
                ctx: get(&flags, "ctx", 256)?,
                lr: get(&flags, "lr", 1e-3)?,
                grow_every: get(&flags, "grow-every", 3000)?,
                trial_steps: get(&flags, "trial-steps", 300)?,
                max_spaces: get(&flags, "max-spaces", 16)?,
                beta: get(&flags, "beta", 1.0)?,
                eval_every: get(&flags, "eval-every", 500)?,
                think: get(&flags, "think", 1)?,
                small: flags.contains_key("small"),
            },
            &dev,
        ),
        "know" => agent::know(&data, &tokenizers::Tokenizer::from_file(Path::new(&data).join("tokenizer.json")).map_err(anyhow::Error::msg)?),
        "law" => laws::run(arg(0)?, &Path::new(&data).join("laws.json"), flags.get("predict").map(String::as_str)),
        "exam" => {
            laws::exam();
            let (model, _) = train::load(Path::new(&out), &dev)?;
            let tok = tokenizers::Tokenizer::from_file(Path::new(&data).join("tokenizer.json")).map_err(anyhow::Error::msg)?;
            agent::probe(&tools::Lab { model, tok, data })
        }
        "learn" => agent::learn(&data, arg(0)?),
        "what" => agent::what(&data, arg(0)?, arg(1)? == "up"),
        "study" => agent::study(&data, &out, arg(0)?, arg(1)?, get(&flags, "steps", 600)?, &dev),
        "gen" | "analogy" | "hypo" | "inspect" | "bench" | "ask" | "teach" | "apply" => {
            let (model, _) = train::load(Path::new(&out), &dev)?;
            let tok = tokenizers::Tokenizer::from_file(Path::new(&data).join("tokenizer.json"))
                .map_err(anyhow::Error::msg)?;
            let mut lab = tools::Lab { model, tok, data };
            let budget = flags.get("budget").map(|v| v.parse()).transpose()?;
            match cmd.as_str() {
                "gen" => lab.gen(arg(0)?, n, budget),
                "ask" => agent::ask(&lab, arg(0)?, n),
                "analogy" => lab.analogy(arg(0)?, arg(1)?, arg(2)?, n),
                "hypo" => lab.hypotheses(arg(0)?, arg(1)?),
                "inspect" => lab.inspect(arg(0)?),
                "teach" => agent::teach(&lab, &out, arg(0)?, arg(1)?),
                "apply" => agent::apply(&lab, &out, arg(0)?, arg(1)?, n),
                _ => lab.bench(budget.unwrap_or(0.9)),
            }
        }
        _ => {
            println!("{HELP}");
            Ok(())
        }
    }
}
