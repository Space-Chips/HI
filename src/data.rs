//! Download the math/physics corpus, train our own tokenizer on it, write token files.
use anyhow::{Context, Result};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use std::collections::HashSet;
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::models::bpe::{BpeTrainer, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::models::TrainerWrapper;
use tokenizers::{AddedToken, Tokenizer};

#[derive(Clone, Copy)]
enum Kind {
    Textbooks,
    Openstax,
    Camel,
    Numina,
}

const SOURCES: [(&str, Kind); 5] = [
    ("open-phi/textbooks", Kind::Textbooks), // license not stated
    ("crumb/openstax-text", Kind::Openstax), // CC-BY-4.0, real textbooks
    ("camel-ai/physics", Kind::Camel),       // CC-BY-NC-4.0
    ("camel-ai/math", Kind::Camel),          // CC-BY-NC-4.0
    ("AI-MO/NuminaMath-CoT", Kind::Numina),  // Apache-2.0, one shard of five
];

fn wanted(kind: Kind, f: &str) -> bool {
    let low = f.to_lowercase();
    match kind {
        Kind::Textbooks => f.ends_with(".parquet"),
        Kind::Openstax => {
            f.starts_with("data/") && f.ends_with(".txt")
                && ["physics", "algebra", "calculus", "statistics", "astronomy", "trigonometry", "math"]
                    .iter().any(|w| low.contains(w))
        }
        Kind::Camel => f.ends_with(".zip"),
        Kind::Numina => f.contains("train-00000") && f.ends_with(".parquet"),
    }
}

fn download(repo: &str, file: &str, dir: &Path) -> Result<PathBuf> {
    let path = dir.join(repo.replace('/', "__")).join(Path::new(file).file_name().context("file name")?);
    if !path.exists() {
        fs::create_dir_all(path.parent().unwrap())?;
        println!("downloading {repo}/{file}");
        let url = format!("https://huggingface.co/datasets/{repo}/resolve/main/{file}");
        let part = path.with_extension("part");
        std::io::copy(&mut ureq::get(&url).call()?.into_body().into_reader(), &mut File::create(&part)?)?;
        fs::rename(part, &path)?;
    }
    Ok(path)
}

fn rows(path: &Path, columns: &[&str], limit: usize, mut each: impl FnMut(Vec<String>)) -> Result<()> {
    let reader = SerializedFileReader::new(File::open(path)?)?;
    for row in reader.get_row_iter(None)?.take(limit) {
        let row = row?;
        let vals: Vec<String> = columns
            .iter()
            .filter_map(|c| {
                row.get_column_iter().find(|(n, _)| n.as_str() == *c).and_then(|(_, f)| match f {
                    Field::Str(s) => Some(s.clone()),
                    _ => None,
                })
            })
            .collect();
        if vals.len() == columns.len() {
            each(vals);
        }
    }
    Ok(())
}

fn docs(path: &Path, kind: Kind, limit: usize, push: &mut impl FnMut(String)) -> Result<()> {
    let qa = |p: &str, s: &str| format!("Problem: {p}\n\nSolution: {s}");
    match kind {
        Kind::Textbooks => rows(path, &["markdown"], limit, |v| {
            // this column is often a JSON-quoted string
            let s = &v[0];
            push(if s.starts_with('"') { serde_json::from_str(s).unwrap_or_else(|_| s.clone()) } else { s.clone() })
        })?,
        Kind::Openstax => push(String::from_utf8_lossy(&fs::read(path)?).into_owned()),
        Kind::Camel => {
            let mut zip = zip::ZipArchive::new(File::open(path)?)?; // read in memory, never extracted
            let mut n = 0;
            for i in 0..zip.len() {
                let mut f = zip.by_index(i)?;
                if n >= limit || !f.name()?.ends_with(".json") {
                    continue;
                }
                let mut s = String::new();
                f.read_to_string(&mut s)?;
                let j: serde_json::Value = serde_json::from_str(&s)?;
                if let (Some(p), Some(a)) = (j["message_1"].as_str(), j["message_2"].as_str()) {
                    push(qa(p, a));
                    n += 1;
                }
            }
        }
        Kind::Numina => rows(path, &["problem", "solution"], limit, |v| push(qa(&v[0], &v[1])))?,
    }
    Ok(())
}

pub fn run(out: &Path, limit: usize, vocab: usize) -> Result<()> {
    let mut corpus: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for (repo, kind) in SOURCES {
        let url = format!("https://huggingface.co/api/datasets/{repo}/tree/main?recursive=1");
        let tree: Vec<serde_json::Value> = serde_json::from_reader(ureq::get(&url).call()?.into_body().into_reader())?;
        let files: Vec<&str> = tree.iter().filter_map(|e| e["path"].as_str()).filter(|f| wanted(kind, f)).collect();
        let (mut chars, mut count) = (0usize, 0);
        for f in files.iter().take(if matches!(kind, Kind::Openstax) { limit } else { usize::MAX }) {
            let path = download(repo, f, &out.join("raw"))?;
            docs(&path, kind, limit, &mut |text: String| {
                let mut h = DefaultHasher::new();
                text.hash(&mut h);
                if text.len() > 100 && seen.insert(h.finish()) {
                    chars += text.len();
                    count += 1;
                    corpus.push(text);
                }
            })?;
        }
        println!("{repo}: {count} docs, {:.0} MB of text", chars as f64 / 1e6);
    }

    // deterministic shuffle so sources are mixed
    corpus.sort_by_cached_key(|t| {
        let mut h = DefaultHasher::new();
        (t, 1u8).hash(&mut h);
        h.finish()
    });

    let mut tok = Tokenizer::new(BPE::default());
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tok.with_decoder(Some(ByteLevel::default()));
    let mut trainer: TrainerWrapper = BpeTrainer::builder()
        .vocab_size(vocab)
        .special_tokens(vec![AddedToken::from("<eod>", true)])
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .show_progress(false)
        .build()
        .into();
    let mut size = 0;
    let sample = corpus.iter().take_while(|t| {
        size += t.len();
        size < 60_000_000 // plenty for BPE
    });
    println!("training tokenizer (1-2 min)...");
    tok.train(&mut trainer, sample.flat_map(|s| chunks(s))).map_err(anyhow::Error::msg)?;
    println!("tokenizer ready");
    tok.save(out.join("tokenizer.json"), false).map_err(anyhow::Error::msg)?;
    let eod = tok.token_to_id("<eod>").context("eod")? as u16;

    let held = (corpus.len() / 100).max(1); // split by whole document
    let splits = [("val", &corpus[..held]), ("test", &corpus[held..2 * held]), ("train", &corpus[2 * held..])];
    for (name, part) in splits {
        let mut w = BufWriter::new(File::create(out.join(format!("{name}.tmp")))?);
        let (mut total, t0, mut last) = (0usize, Instant::now(), Instant::now());
        let pieces: Vec<(&str, bool)> = part.iter().flat_map(|doc| {
            let mut c = chunks(doc).peekable();
            std::iter::from_fn(move || c.next().map(|s| (s, c.peek().is_none())))
        }).collect();
        for (i, batch) in pieces.chunks(4096).enumerate() {
            let enc = tok.encode_batch_fast(batch.iter().map(|p| p.0).collect::<Vec<_>>(), false)
                .map_err(anyhow::Error::msg)?;
            for (e, &(_, end)) in enc.iter().zip(batch) {
                for id in e.get_ids().iter().map(|&i| i as u16).chain(end.then_some(eod)) {
                    w.write_all(&id.to_le_bytes())?;
                    total += 1;
                }
            }
            let done = (i * 4096 + batch.len()) as f64 / pieces.len() as f64;
            if last.elapsed().as_secs() >= 10 {
                println!("encode {name} {:.0}% eta {:.0}s", 100.0 * done, t0.elapsed().as_secs_f64() * (1.0 - done) / done);
                last = Instant::now();
            }
        }
        w.flush()?;
        fs::rename(out.join(format!("{name}.tmp")), out.join(format!("{name}.bin")))?;
        println!("{name}: {} docs, {:.1} M tokens", part.len(), total as f64 / 1e6);
    }
    Ok(())
}

/// Cut at whitespace into pieces of ~2 KB: the tokenizer regex is very slow on book-length strings.
fn chunks(s: &str) -> impl Iterator<Item = &str> {
    let mut start = 0;
    s.match_indices(char::is_whitespace)
        .map(|(i, w)| (i + w.len(), w == "\n"))
        .chain([(s.len(), true)])
        .filter_map(move |(end, newline)| {
            let len = end - start;
            if len == 0 || !(end == s.len() || len >= 4000 || (len >= 2000 && newline)) {
                return None;
            }
            let piece = &s[start..end];
            start = end;
            Some(piece)
        })
}
