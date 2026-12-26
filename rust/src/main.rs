#![allow(dead_code)]
//! FullThrottle: find and fix the setup traps that hide a small local LLM's capacity.

mod answer;
mod client;
mod dataset;
mod doctor;
mod extend;
mod llamacpp;
mod mcp;
mod ollama;
mod presets;
mod proxy;
mod smart;
mod strategies;

use clap::{Parser, Subcommand};
use extend::Mode;

#[derive(Parser)]
#[command(name = "fullthrottle", version, about = "Push small local LLMs to their full capacity")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run as an MCP server on stdio (for Claude Code, Claude Desktop and other MCP clients)
    Mcp,
    /// Check your setup for the traps that hide a model's capacity
    Doctor {
        /// Python that runs mlx_lm.server (default: $FULLTHROTTLE_PYTHON, $VIRTUAL_ENV, ./.venv, python3)
        #[arg(long)]
        python: Option<String>,
        /// mlx, lmstudio, ollama, llamacpp or a base URL (default: auto-detect)
        #[arg(long)]
        server: Option<String>,
        /// Model id (default: the server's first model)
        #[arg(long)]
        model: Option<String>,
        /// Also run N hard MATH questions to test the output budget (slow)
        #[arg(long, default_value_t = 0)]
        probe: usize,
        /// Token limit to probe
        #[arg(long, default_value_t = 4096)]
        max_tokens: u64,
        #[arg(long, default_value = "qwen-nothink", value_parser = presets::NAMES)]
        preset: String,
        #[arg(long)]
        json: bool,
        /// Print an anonymous result card for the community results form
        #[arg(long)]
        share: bool,
    },
    /// Print (or run) a memory-safe mlx_lm.server command for this Mac
    Serve {
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Python that has mlx-lm installed (default: $FULLTHROTTLE_PYTHON, $VIRTUAL_ENV, ./.venv, python3)
        #[arg(long)]
        python: Option<String>,
        /// Start the server instead of printing the command
        #[arg(long)]
        run: bool,
        /// Prompt cache size (default 0: avoids an mlx-lm 0.32 crash when the proxy continues replies)
        #[arg(long)]
        prompt_cache: Option<u32>,
        /// Experimental: small draft model for speculative decoding (not for Qwen3.5)
        #[arg(long)]
        draft_model: Option<String>,
        /// Draft tokens per step (with --draft-model)
        #[arg(long)]
        num_draft_tokens: Option<u32>,
    },
    /// OpenAI-compatible proxy with smart thinking: point any local agent here
    Proxy {
        /// Model server behind the proxy: mlx, lmstudio, ollama, llamacpp or a base URL
        #[arg(long, default_value = "mlx")]
        upstream: String,
        #[arg(long, default_value_t = 8090)]
        port: u16,
        /// escalate = answer fast without thinking, give more room only if cut off;
        /// model = the model rates each question first; always / never = always / never think
        #[arg(long, default_value = "escalate", value_parser = ["escalate", "model", "always", "never"])]
        router: String,
        /// escalate router: on a cut-off, extend the same reply, or think from scratch
        #[arg(long, default_value = "extend", value_parser = ["extend", "think"])]
        escalate: String,
        /// escalate router: token budget for the fast first attempt
        #[arg(long, default_value_t = 1024)]
        fast_budget: u64,
        /// escalate router: total budget for an extended reply
        #[arg(long, default_value_t = 8192)]
        max_total: u64,
        /// Thinking tokens between answer probes
        #[arg(long, default_value_t = 512)]
        chunk: u64,
        /// Hard cap on thinking tokens per request
        #[arg(long, default_value_t = 4096)]
        max_think: u64,
        /// Default answer length (requests can set max_tokens)
        #[arg(long, default_value_t = 2048)]
        max_answer: u64,
        /// Experimental: stop thinking when this many answer probes agree; 0 = off (default:
        /// on Qwen3.5 4B the agreeing probes were wrong in 30 of 30 stops)
        #[arg(long, default_value_t = 0)]
        stable: usize,
        /// Return stored answers for identical repeated requests
        #[arg(long)]
        cache: bool,
        /// Context window to request from Ollama (prompt + reply; Ollama's default is 4096)
        #[arg(long, default_value_t = ollama::DEFAULT_NUM_CTX)]
        num_ctx: u64,
    },
    /// Answer one question with a strategy
    Ask {
        question: String,
        #[arg(long)]
        model: Option<String>,
        /// mlx, lmstudio, ollama, llamacpp or a base URL
        #[arg(long, default_value = "mlx")]
        server: String,
        #[arg(long, default_value = "qwen-nothink", value_parser = presets::NAMES)]
        preset: String,
        /// baseline, sc, extend or ft
        #[arg(long, default_value = "extend", value_parser = ["baseline", "sc", "extend", "ft"])]
        strategy: String,
        /// Print the model's whole reply instead of the number in it (baseline and extend only)
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value_t = 5)]
        n: usize,
        #[arg(long, default_value_t = 8192)]
        max_tokens: u64,
        #[arg(long, default_value_t = 2048)]
        chunk: u64,
        #[arg(long, default_value_t = 8192)]
        max_total: u64,
        #[arg(long, default_value_t = 1024)]
        fast: u64,
        #[arg(long, default_value = "user", value_parser = ["user", "prefill"])]
        continue_mode: String,
    },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Doctor { python, server, model, probe, max_tokens, preset, json, share } => {
            let checks = doctor::run(doctor::DoctorArgs {
                python: python.as_deref(), server: server.as_deref(), model: model.as_deref(), probe, max_tokens,
                sampling: presets::get(&preset).unwrap(), json, share, timeout: 1800 })?;
            if checks.iter().any(|c| c.status == doctor::Status::Fail) {
                std::process::exit(1);
            }
        }
        Cmd::Mcp => mcp::run()?,
        Cmd::Serve { model, port, python, run, prompt_cache, draft_model, num_draft_tokens } => {
            let python = doctor::find_python(python.as_deref(), &doctor::sh);
            let info = doctor::system_info(&doctor::sh, &python);
            let opts = doctor::ServeOpts { prompt_cache, draft_model, num_draft_tokens };
            let (cmd, notes) = doctor::serve_command(&model, info.ram_gb, port, &python, &opts);
            for n in &notes {
                println!("· {n}");
            }
            println!("{}", cmd.join(" "));
            if run && info.mlx_lm.is_none() {
                eprintln!("error: {python} has no mlx-lm installed, so the server would not start.\n\
                           Pass --python <path to a Python with mlx-lm>, or set FULLTHROTTLE_PYTHON.");
                std::process::exit(2);
            }
            if run {
                let status = std::process::Command::new(&cmd[0]).args(&cmd[1..]).status()?;
                std::process::exit(status.code().unwrap_or(1));
            }
        }
        Cmd::Proxy { upstream, port, router, escalate, fast_budget, max_total, chunk, max_think, max_answer,
                     stable, cache, num_ctx } => {
            let router = match router.as_str() {
                "always" => smart::Router::Always,
                "never" => smart::Router::Never,
                "model" => smart::Router::Model,
                _ => smart::Router::Escalate,
            };
            let escalation = if escalate == "think" { smart::Escalation::Think } else { smart::Escalation::Extend };
            proxy::run(proxy::ProxyConfig {
                upstream: doctor::resolve_server(&upstream), port, cache, timeout: 1800, num_ctx,
                smart: smart::SmartConfig { router, escalation, fast_budget, max_total, chunk, max_think,
                                            max_answer, stable, ..Default::default() },
            })?;
        }
        Cmd::Ask { question, model, server, preset, strategy, raw, n, max_tokens, chunk, max_total, fast, continue_mode } => {
            if raw && !matches!(strategy.as_str(), "baseline" | "extend") {
                anyhow::bail!("--raw works with --strategy baseline or extend; {strategy} votes on extracted numbers");
            }
            let base = doctor::resolve_server(&server);
            let model = match model {
                Some(m) => m,
                None => client::list_models(&base, 3).and_then(|v| v.into_iter().next())
                    .ok_or_else(|| anyhow::anyhow!("no server/model at {base}; pass --model or start a server"))?,
            };
            let c = ollama::connect(&base, &model, 1800, ollama::Backend::detect(&base), ollama::DEFAULT_NUM_CTX);
            let p = strategies::Params { max_tokens, n, chunk, max_total, fast,
                mode: if continue_mode == "prefill" { Mode::Prefill } else { Mode::User },
                ..Default::default() };
            if raw {
                let (text, cut_off) = strategies::raw(c.as_ref(), &question, &presets::get(&preset).unwrap(), &p,
                                                      strategy == "extend")?;
                println!("{text}");
                if cut_off {
                    eprintln!("note: the reply was cut off; raise --max-total (extend) or --max-tokens (baseline)");
                }
                return Ok(());
            }
            let f = strategies::by_name(&strategy).unwrap();
            let o = f(c.as_ref(), &question, &presets::get(&preset).unwrap(), &p)?;
            let votes: Vec<String> = o.samples.iter().map(|s| s.answer.clone().unwrap_or("-".into())).collect();
            println!("Answer: {}   (samples: [{}], {} tokens, {:.1}s)",
                     o.answer.as_deref().unwrap_or("none"), votes.join(", "), o.tokens, o.seconds);
        }
    }
    Ok(())
}
