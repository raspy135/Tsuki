mod chat_template;
mod collect;
mod distiller;
mod dream;
mod http_client;
mod linalg;
mod overlay;
mod probe_loop;
mod pullback;
mod verifiers;

use collect::{run_collect, run_eval, CollectArgs, EvalArgs};
use distiller::{run_distill, DistillArgs};
use dream::{run_dream, DreamArgs};
use probe_loop::{run_probe_loop, ProbeLoopArgs};
use std::path::PathBuf;

fn usage() {
    eprintln!(
        "tsuki — Pure-Rust Backprop-Free Dreaming RL Engine for Inkling-2-Mini (Zero Python)\n\n\
         Subcommands:\n  \
           tsuki distill [OPTIONS]   Distill waking_logs/**.jsonl into compact verifiable tasks\n  \
           tsuki collect [OPTIONS]   Collect & RLVR-score G rollouts/task from SmallTide/OpenAI\n  \
           tsuki eval    [OPTIONS]   Deterministic temp=0 evaluation (+ Canary anchor export)\n  \
           tsuki dream   [OPTIONS]   Backprop-free RD-NS-ROLL + Fixed Method X -> overlay.safetensors\n  \
           tsuki sleep   [OPTIONS]   Full overnight pipeline: distill -> collect -> dream\n\n\
         Run `tsuki <subcommand> --help` for subcommand-specific options."
    );
}

fn next_arg(raw: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    raw.get(*i).cloned().unwrap_or_else(|| {
        eprintln!("Missing value for {flag}");
        std::process::exit(1);
    })
}

fn cmd_distill(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = DistillArgs::default();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki distill — Stream waking_logs newest-first & prune huge tool schemas\n\n\
                     Options:\n  \
                       --log-dir <DIR>         Waking logs directory (default: data/waking_logs)\n  \
                       --out <JSONL>           Output tasks JSONL (default: tasks/distilled_waking.jsonl)\n  \
                       --user <ID>             Filter to user folder (repeatable)\n  \
                       --max-tasks <N>         Max distilled tasks (default: 24)\n  \
                       --max-chars <N>         Max trimmed prompt chars (default: 6000)\n  \
                       --max-tools <N>         Prune tool schemas to N relevant tools (default: 8)\n  \
                       --no-expected-tool      Do not infer expected_tool from error recoveries"
                );
                return Ok(());
            }
            "--log-dir" => args.waking_log_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--out" => args.out_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--user" => args.users.push(next_arg(raw, &mut i, k)),
            "--max-tasks" => args.max_tasks = next_arg(raw, &mut i, k).parse()?,
            "--max-chars" => args.max_chars = next_arg(raw, &mut i, k).parse()?,
            "--max-tools" => args.max_tools = next_arg(raw, &mut i, k).parse()?,
            "--no-expected-tool" => args.infer_expected_tool = false,
            other => return Err(format!("Unknown distill option: {other}").into()),
        }
        i += 1;
    }
    run_distill(&args)?;
    Ok(())
}

fn cmd_collect(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = CollectArgs::default();
    let mut custom_tasks = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki collect — Concurrent OpenAI rollout collector + pure-Rust RLVR verifiers\n\n\
                     Options:\n  \
                       --base-url <URL>        Server base URL (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Model name (default: inkling-2-mini)\n  \
                       --api-key <KEY>         Optional Bearer API key\n  \
                       --tasks <JSONL>         Tasks JSONL file (repeatable)\n  \
                       --out <JSONL>           Output rollouts JSONL\n  \
                       --group-size, -G <N>    Rollouts per task (default: 4)\n  \
                       --concurrency <N>       Parallel worker threads (default: 2)\n  \
                       --max-tokens <N>        Max completion tokens (default: 2048)\n  \
                       --temperature <F>       Sampling temperature (default: 0.7)\n  \
                       --top-p <F>             Top-p nucleus sampling (default: 0.95)\n  \
                       --timeout <SECS>        HTTP timeout seconds (default: 240)\n  \
                       --seed <N>              Base RNG seed (default: 1000)\n  \
                       --limit <N>             Cap number of tasks (0 = all)"
                );
                return Ok(());
            }
            "--base-url" => args.base_url = next_arg(raw, &mut i, k),
            "--model" => args.model = next_arg(raw, &mut i, k),
            "--api-key" => args.api_key = Some(next_arg(raw, &mut i, k)),
            "--tasks" => custom_tasks.push(PathBuf::from(next_arg(raw, &mut i, k))),
            "--out" => args.out_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--group-size" | "-G" => args.group_size = next_arg(raw, &mut i, k).parse()?,
            "--concurrency" => args.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--max-tokens" => args.max_tokens = next_arg(raw, &mut i, k).parse()?,
            "--temperature" => args.temperature = next_arg(raw, &mut i, k).parse()?,
            "--top-p" => args.top_p = next_arg(raw, &mut i, k).parse()?,
            "--timeout" => args.timeout_secs = next_arg(raw, &mut i, k).parse()?,
            "--seed" => args.base_seed = next_arg(raw, &mut i, k).parse()?,
            "--limit" => args.limit = next_arg(raw, &mut i, k).parse()?,
            other => return Err(format!("Unknown collect option: {other}").into()),
        }
        i += 1;
    }
    if !custom_tasks.is_empty() {
        args.tasks_files = custom_tasks;
    }
    run_collect(&args)
}

fn cmd_eval(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = EvalArgs::default();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki eval — Deterministic (temp=0, G=1) evaluation & Canary anchor export\n\n\
                     Options:\n  \
                       --base-url <URL>        Server base URL (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Model name (default: inkling-2-mini)\n  \
                       --api-key <KEY>         Optional Bearer API key\n  \
                       --tasks <JSONL>         Main suite JSONL\n  \
                       --gate-tasks <JSONL>    Optional blind eval_gate JSONL\n  \
                       --no-gate               Skip blind eval_gate suite\n  \
                       --out <JSON>            Save structured eval JSON\n  \
                       --concurrency <N>       Parallel worker threads (default: 2)\n  \
                       --max-tokens <N>        Max completion tokens (default: 2048)\n  \
                       --limit <N>             Cap number of tasks per suite (0 = all)"
                );
                return Ok(());
            }
            "--base-url" => args.base_url = next_arg(raw, &mut i, k),
            "--model" => args.model = next_arg(raw, &mut i, k),
            "--api-key" => args.api_key = Some(next_arg(raw, &mut i, k)),
            "--tasks" => args.tasks_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--gate-tasks" => args.gate_jsonl = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--no-gate" => args.gate_jsonl = None,
            "--out" => args.out_json = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--concurrency" => args.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--max-tokens" => args.max_tokens = next_arg(raw, &mut i, k).parse()?,
            "--timeout" => args.timeout_secs = next_arg(raw, &mut i, k).parse()?,
            "--limit" => args.limit = next_arg(raw, &mut i, k).parse()?,
            other => return Err(format!("Unknown eval option: {other}").into()),
        }
        i += 1;
    }
    run_eval(&args)
}

fn default_dream_args() -> DreamArgs {
    DreamArgs {
        model_dir: PathBuf::from(r"c:\Users\raspb\git\smalltide\models\Inkling-2-Mini-Unbound-noloop-v2-cand"),
        rollouts_jsonl: PathBuf::from(r"c:\Users\raspb\git\smalltide\experiments\ns_roll\night1_rollouts_g8.jsonl"),
        base_eval_json: PathBuf::from(r"c:\Users\raspb\git\smalltide\experiments\ns_roll\base_inkling_eval.json"),
        night1_tasks_jsonl: PathBuf::from(r"C:\Users\raspb\git\tsuki\tasks\night1_hard_coding_tool.jsonl"),
        out_overlay: PathBuf::from(r"C:\Users\raspb\git\tsuki\overlays\tsuki_rust_full48_night1\overlay.safetensors"),
        init_overlay: None,
        rank: 16,
        r0: 64,
        r0_loop: 128,
        max_can_kl: 0.0007,
        entropy_alpha: 0.5,
        max_seq_len: 2560,
        dense_fp8: false,
        coda_only: false,
        ab_bf16_vs_f32: false,
        critic_diag: false,
        critic_kappa: 0.0,
        nvfp4_slots: None,
        mxfp8_slots: None,
    }
}

fn cmd_dream(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = default_dream_args();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki dream — Backprop-free RD-NS-ROLL + Fixed Method X -> SmallTide BF16 overlay\n\n\
                     Options:\n  \
                       --model-dir <DIR>       Inkling-2-Mini checkpoint dir\n  \
                       --rollouts <JSONL>      Collected rollout groups JSONL\n  \
                       --base-eval <JSON>      Base eval JSON (for held-out-clean Canary anchors)\n  \
                       --tasks <JSONL>         Task definitions JSONL matching base-eval\n  \
                       --out-overlay <PATH>    Output SmallTide overlay.safetensors\n  \
                       --rank <N>              LoRA/Woodbury rank (default: 16)\n  \
                       --r0 <N>                Canary Null-Space rank (default: 64)\n  \
                       --max-can-kl <F>        Hard Canary k3-KL ceiling (default: 0.0007)\n  \
                       --entropy-alpha <F>     Soft fork weight `1 + alpha*H_t` (default: 0.5)\n  \
                       --max-seq-len <N>       Max tokens per trajectory (default: 2560)\n  \
                       --nvfp4-slots <N>       Override NVFP4 VRAM expert slots\n  \
                       --mxfp8-slots <N>       Override MXFP8 VRAM expert slots"
                );
                return Ok(());
            }
            "--model-dir" => args.model_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--rollouts" => args.rollouts_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--base-eval" => args.base_eval_json = PathBuf::from(next_arg(raw, &mut i, k)),
            "--tasks" => args.night1_tasks_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--out-overlay" => args.out_overlay = PathBuf::from(next_arg(raw, &mut i, k)),
            "--init-overlay" => args.init_overlay = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--rank" => args.rank = next_arg(raw, &mut i, k).parse()?,
            "--r0" => args.r0 = next_arg(raw, &mut i, k).parse()?,
            "--r0-loop" => args.r0_loop = next_arg(raw, &mut i, k).parse()?,
            "--coda-only" => args.coda_only = true,
            "--ab-bf16-vs-f32" => args.ab_bf16_vs_f32 = true,
            "--critic-diag" => args.critic_diag = true,
            "--critic-kappa" => args.critic_kappa = next_arg(raw, &mut i, k).parse()?,
            "--max-can-kl" => args.max_can_kl = next_arg(raw, &mut i, k).parse()?,
            "--entropy-alpha" => args.entropy_alpha = next_arg(raw, &mut i, k).parse()?,
            "--max-seq-len" => args.max_seq_len = next_arg(raw, &mut i, k).parse()?,
            "--nvfp4-slots" => args.nvfp4_slots = Some(next_arg(raw, &mut i, k).parse()?),
            "--mxfp8-slots" => args.mxfp8_slots = Some(next_arg(raw, &mut i, k).parse()?),
            other => return Err(format!("Unknown dream option: {other}").into()),
        }
        i += 1;
    }
    run_dream(&args)
}

fn cmd_sleep(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut distill_args = DistillArgs::default();
    let mut collect_args = CollectArgs::default();
    let mut dream_args = default_dream_args();
    let mut seed_tasks: Vec<PathBuf> = vec![PathBuf::from(
        r"C:\Users\raspb\git\tsuki\tasks\night1_hard_coding_tool.jsonl",
    )];
    let mut use_distill = true;
    let mut dry_run = false;

    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki sleep — Pure-Rust End-to-End Overnight Cycle (distill -> collect -> dream)\n\n\
                     Options:\n  \
                       --base-url <URL>        Live inference server URL (default: http://127.0.0.1:8001)\n  \
                       --model-dir <DIR>       Inkling-2-Mini checkpoint dir\n  \
                       --log-dir <DIR>         Waking logs dir (default: data/waking_logs)\n  \
                       --max-dreams <N>        Max distilled waking tasks (default: 16)\n  \
                       --seed-tasks <JSONL>    Seed RLVR tasks JSONL (repeatable)\n  \
                       --no-distill            Skip waking_logs distillation (use seed tasks only)\n  \
                       --group-size, -G <N>    Rollouts per task (default: 4)\n  \
                       --concurrency <N>       Parallel rollout threads (default: 2)\n  \
                       --out-overlay <PATH>    Output overlay.safetensors\n  \
                       --dry-run               Distill only and print plan without running GPU"
                );
                return Ok(());
            }
            "--base-url" => collect_args.base_url = next_arg(raw, &mut i, k),
            "--model-dir" => dream_args.model_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--log-dir" => distill_args.waking_log_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--max-dreams" => distill_args.max_tasks = next_arg(raw, &mut i, k).parse()?,
            "--seed-tasks" => seed_tasks.push(PathBuf::from(next_arg(raw, &mut i, k))),
            "--no-distill" => use_distill = false,
            "--group-size" | "-G" => collect_args.group_size = next_arg(raw, &mut i, k).parse()?,
            "--concurrency" => collect_args.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--out-overlay" => dream_args.out_overlay = PathBuf::from(next_arg(raw, &mut i, k)),
            "--dry-run" => dry_run = true,
            other => return Err(format!("Unknown sleep option: {other}").into()),
        }
        i += 1;
    }

    let mut task_files = Vec::new();
    if use_distill {
        let n = run_distill(&distill_args)?;
        if n > 0 {
            task_files.push(distill_args.out_jsonl.clone());
        }
    }
    task_files.extend(seed_tasks);
    collect_args.tasks_files = task_files;
    dream_args.rollouts_jsonl = collect_args.out_jsonl.clone();

    if dry_run {
        println!(
            "[tsuki-sleep] dry-run complete | task_files={:?} | G={} | out_overlay={}",
            collect_args.tasks_files,
            collect_args.group_size,
            dream_args.out_overlay.display()
        );
        return Ok(());
    }

    run_collect(&collect_args)?;
    run_dream(&dream_args)?;
    Ok(())
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" {
        usage();
        return;
    }
    let res = match raw[0].as_str() {
        "distill" => cmd_distill(&raw[1..]),
        "collect" => cmd_collect(&raw[1..]),
        "eval" => cmd_eval(&raw[1..]),
        "dream" => cmd_dream(&raw[1..]),
        "probe-loop" => {
            let mut a = ProbeLoopArgs::default();
            let mut i = 1;
            while i < raw.len() {
                match raw[i].as_str() {
                    "--eps" => a.eps = next_arg(&raw, &mut i, "--eps").parse().unwrap(),
                    "--no-router" => a.no_router = true,
                    "--layers" => {
                        a.probe_layers = next_arg(&raw, &mut i, "--layers")
                            .split(',')
                            .map(|s| s.trim().parse().unwrap())
                            .collect();
                    }
                    _ => {}
                }
                i += 1;
            }
            run_probe_loop(&a)
        }
        "sleep" => cmd_sleep(&raw[1..]),
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            usage();
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("[tsuki] ERROR: {e}");
        std::process::exit(1);
    }
}
