//! Paired comparison of two `tsuki collect` rollout files on the same task set.
//!
//! Each task contributes one paired difference of its mean@G pass rate (and mean reward), so the
//! between-task variance that dominates a 16–32 task benchmark cancels out. Reports the paired
//! bootstrap 95% CI over tasks and an exact two-sided sign test.

use crate::linalg::Rng;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub struct CompareArgs {
    pub a_jsonl: PathBuf,
    pub b_jsonl: PathBuf,
    pub boot: usize,
    pub seed: u64,
}

struct TaskStat {
    n: usize,
    pass: f64,
    reward: f64,
}

fn load(path: &Path) -> Result<BTreeMap<String, TaskStat>, Box<dyn std::error::Error>> {
    let mut out = BTreeMap::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)?;
        let Some(id) = v.get("task_id").and_then(|x| x.as_str()) else { continue };
        let Some(samples) = v.get("samples").and_then(|x| x.as_array()) else { continue };
        if samples.is_empty() {
            continue;
        }
        let n = samples.len();
        let pass = samples
            .iter()
            .filter(|s| s.get("passed").and_then(|p| p.as_bool()).unwrap_or(false))
            .count() as f64
            / n as f64;
        let reward = samples
            .iter()
            .map(|s| s.get("reward").and_then(|r| r.as_f64()).unwrap_or(0.0))
            .sum::<f64>()
            / n as f64;
        out.insert(id.to_string(), TaskStat { n, pass, reward });
    }
    Ok(out)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Paired bootstrap over tasks: returns (2.5%, 97.5%) of the mean difference.
fn boot_ci(d: &[f64], boot: usize, rng: &mut Rng) -> (f64, f64) {
    let n = d.len();
    let mut means = Vec::with_capacity(boot);
    for _ in 0..boot {
        let mut s = 0.0;
        for _ in 0..n {
            s += d[(rng.next_u64() % n as u64) as usize];
        }
        means.push(s / n as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| means[((p * (boot - 1) as f64).round() as usize).min(boot - 1)];
    (q(0.025), q(0.975))
}

/// Exact two-sided sign test p-value for `wins` vs `losses` (ties dropped).
fn sign_test(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    if n == 0 {
        return 1.0;
    }
    let k = wins.min(losses);
    let mut c = 1.0f64;
    let mut tail = 0.0f64;
    for i in 0..=k {
        if i > 0 {
            c = c * (n - i + 1) as f64 / i as f64;
        }
        tail += c;
    }
    (2.0 * tail / 2f64.powi(n as i32)).min(1.0)
}

pub fn run_compare(args: &CompareArgs) -> Result<(), Box<dyn std::error::Error>> {
    let a = load(&args.a_jsonl)?;
    let b = load(&args.b_jsonl)?;
    let ids: Vec<&String> = a.keys().filter(|k| b.contains_key(*k)).collect();
    if ids.is_empty() {
        return Err("no task_id is present in both files".into());
    }
    let only_a = a.len() - ids.len();
    let only_b = b.len() - ids.len();

    let d_pass: Vec<f64> = ids.iter().map(|k| b[*k].pass - a[*k].pass).collect();
    let d_rew: Vec<f64> = ids.iter().map(|k| b[*k].reward - a[*k].reward).collect();
    let a_pass = mean(&ids.iter().map(|k| a[*k].pass).collect::<Vec<_>>());
    let b_pass = mean(&ids.iter().map(|k| b[*k].pass).collect::<Vec<_>>());
    let a_rew = mean(&ids.iter().map(|k| a[*k].reward).collect::<Vec<_>>());
    let b_rew = mean(&ids.iter().map(|k| b[*k].reward).collect::<Vec<_>>());
    let g_a = ids.iter().map(|k| a[*k].n).min().unwrap_or(0);
    let g_b = ids.iter().map(|k| b[*k].n).min().unwrap_or(0);

    let mut rng = Rng::new(args.seed);
    let (pl, ph) = boot_ci(&d_pass, args.boot, &mut rng);
    let (rl, rh) = boot_ci(&d_rew, args.boot, &mut rng);
    let wins = d_pass.iter().filter(|&&d| d > 1e-9).count();
    let losses = d_pass.iter().filter(|&&d| d < -1e-9).count();
    let verdict = |lo: f64, hi: f64| {
        if lo > 0.0 {
            "B better (CI excludes 0)"
        } else if hi < 0.0 {
            "B worse (CI excludes 0)"
        } else {
            "not distinguishable"
        }
    };

    println!("=== tsuki compare (paired over {} shared tasks; B - A) ===", ids.len());
    println!("  A: {} (>= {} samples/task)", args.a_jsonl.display(), g_a);
    println!("  B: {} (>= {} samples/task)", args.b_jsonl.display(), g_b);
    if only_a + only_b > 0 {
        println!("  (ignored {only_a} tasks only in A, {only_b} only in B)");
    }
    println!(
        "  pass rate : A={:.4}  B={:.4}  diff={:+.4}  95% CI [{:+.4}, {:+.4}]  -> {}",
        a_pass,
        b_pass,
        mean(&d_pass),
        pl,
        ph,
        verdict(pl, ph)
    );
    println!(
        "  reward    : A={:.4}  B={:.4}  diff={:+.4}  95% CI [{:+.4}, {:+.4}]  -> {}",
        a_rew,
        b_rew,
        mean(&d_rew),
        rl,
        rh,
        verdict(rl, rh)
    );
    println!(
        "  per-task pass rate: B wins {wins}, loses {losses}, ties {} | exact sign test p={:.4}",
        ids.len() - wins - losses,
        sign_test(wins, losses)
    );
    Ok(())
}
