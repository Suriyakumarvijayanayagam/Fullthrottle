//! FullThrottle Doctor: find the setup traps that hide a local model's capacity.
//! Every check comes from a problem measured on a MacBook Air M1 (8 GB).

use crate::client::{Chat, list_models};
use crate::llamacpp;
use crate::ollama::{self, Backend};
use crate::dataset::{INT_SYSTEM, Item};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status { Ok, Warn, Fail, Info }

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: String,
    pub status: Status,
    pub detail: String,
    pub fix: String,
}

fn check(name: &str, status: Status, detail: impl Into<String>, fix: impl Into<String>) -> Check {
    Check { name: name.into(), status, detail: detail.into(), fix: fix.into() }
}

pub const SERVERS: [(&str, &str); 4] = [
    ("mlx", "http://127.0.0.1:8080/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("llamacpp", llamacpp::BASE),
];

pub fn resolve_server(s: &str) -> String {
    if s == "llamacpp" {
        return llamacpp::default_base(&|u: &str| llamacpp::is_llamacpp(u) || llamacpp::loading(u)).to_string();
    }
    SERVERS.iter().find(|(k, _)| *k == s).map(|(_, u)| u.to_string()).unwrap_or_else(|| s.to_string())
}

// ------------------------------------------------------------------ system

pub fn sh(cmd: &[&str]) -> Option<String> {
    let out = Command::new(cmd[0]).args(&cmd[1..]).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct SystemInfo {
    pub os: String,
    pub arch: String,
    pub mac: bool,
    pub chip: Option<String>,
    pub ram_gb: Option<u64>,
    pub wired_limit_mb: Option<u64>,
    pub on_battery: Option<bool>,
    pub free_disk_gb: Option<u64>,
    pub python_path: String,
    pub python: Option<String>,
    pub mlx_lm: Option<String>,
}

/// The Python that runs (or would run) mlx_lm.server. Order: --python, $FULLTHROTTLE_PYTHON,
/// $VIRTUAL_ENV, ./.venv; among those that exist, the first with mlx-lm installed wins,
/// else the first that exists; python3 on PATH is the last resort.
pub fn find_python(explicit: Option<&str>, run: &dyn Fn(&[&str]) -> Option<String>) -> String {
    if let Some(p) = explicit {
        return p.to_string();
    }
    let mut cands: Vec<String> = vec![];
    if let Ok(p) = std::env::var("FULLTHROTTLE_PYTHON") { cands.push(p); }
    if let Ok(v) = std::env::var("VIRTUAL_ENV") { cands.push(format!("{v}/bin/python")); }
    cands.push(".venv/bin/python".into());
    let existing: Vec<String> = cands.into_iter().filter(|p| std::path::Path::new(p).exists()).collect();
    existing.iter().find(|p| mlx_version(p, run).is_some()).cloned()
        .or_else(|| existing.first().cloned())
        .unwrap_or_else(|| "python3".into())
}

fn mlx_version(python: &str, run: &dyn Fn(&[&str]) -> Option<String>) -> Option<String> {
    run(&[python, "-c", "import importlib.metadata as m; print(m.version('mlx-lm'))"])
}

pub fn version_tuple(v: &str) -> (u64, u64, u64) {
    let mut p = v.split('.').map(|x| {
        x.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0)
    });
    (p.next().unwrap_or(0), p.next().unwrap_or(0), p.next().unwrap_or(0))
}

pub fn system_info(run: &dyn Fn(&[&str]) -> Option<String>, python: &str) -> SystemInfo {
    let os = std::env::consts::OS.to_string();
    // same name Python and macOS use for Apple Silicon
    let arch = match std::env::consts::ARCH { "aarch64" => "arm64".to_string(), a => a.to_string() };
    let mac = os == "macos";
    let mut i = SystemInfo { os, arch, mac, ..Default::default() };
    if mac {
        i.ram_gb = run(&["sysctl", "-n", "hw.memsize"]).and_then(|s| s.parse::<u64>().ok())
            .map(|b| (b as f64 / (1u64 << 30) as f64).round() as u64);
        i.chip = run(&["sysctl", "-n", "machdep.cpu.brand_string"]);
        i.wired_limit_mb = run(&["sysctl", "-n", "iogpu.wired_limit_mb"]).and_then(|s| s.parse().ok());
        i.on_battery = run(&["pmset", "-g", "batt"]).map(|s| s.contains("Battery Power"));
    } else if let Ok(m) = std::fs::read_to_string("/proc/meminfo") {
        i.ram_gb = m.lines().next().and_then(|l| l.split_whitespace().nth(1))
            .and_then(|kb| kb.parse::<u64>().ok()).map(|kb| (kb as f64 / (1u64 << 20) as f64).round() as u64);
    }
    // df -k / : second line, 4th column = available KB
    i.free_disk_gb = run(&["df", "-k", "/"]).and_then(|s| {
        s.lines().nth(1)?.split_whitespace().nth(3)?.parse::<u64>().ok()
    }).map(|kb| kb / (1 << 20));
    i.python_path = python.to_string();
    i.python = run(&[python, "-c", "import platform; print(platform.python_version())"]);
    i.mlx_lm = mlx_version(python, run);
    i
}

pub fn system_checks(i: &SystemInfo) -> Vec<Check> {
    use Status::{Fail, Info, Warn};
    let mut c = vec![];
    let apple = i.mac && i.arch == "arm64";
    c.push(check("Machine", Info, format!("{} ({}), {} GB RAM, {} GB free disk",
        i.chip.clone().unwrap_or_else(|| i.os.clone()), i.arch,
        i.ram_gb.map_or("?".into(), |r| r.to_string()),
        i.free_disk_gb.map_or("?".into(), |r| r.to_string())), ""));
    if i.mac && !apple {
        c.push(check("Apple Silicon", Warn, "Intel Mac: MLX does not run here.",
                     "Use llama.cpp or Ollama; expect CPU-only speeds."));
    }
    let py = &i.python_path;
    match &i.python {
        // a warning, not a failure: an old Python only matters if MLX runs through it
        // (an old mlx-lm in it is reported as a failure below)
        Some(v) if version_tuple(v) < (3, 10, 0) => c.push(check("Python", Warn,
            format!("{py} is Python {v}"),
            "If you run MLX through this Python, use 3.12 instead (e.g. `uv venv -p 3.12`): on 3.9, \
             pip only finds mlx-lm 0.29.1, which cannot load Qwen3.5. Point FullThrottle at the right \
             one with --python or FULLTHROTTLE_PYTHON.")),
        Some(v) => c.push(check("Python", Status::Ok, format!("{py} is Python {v}"), "")),
        None => c.push(check("Python", Info, format!("{py} not found"),
            "Needed only to run mlx_lm.server; pass --python <path> if it lives elsewhere.")),
    }
    if apple {
        match &i.mlx_lm {
            None => c.push(check("mlx-lm", Info, format!("not installed for {py}"),
                "Fine if your server runs elsewhere; else `pip install -U mlx-lm` in a Python 3.12 env.")),
            Some(v) if version_tuple(v) < (0, 30, 0) => c.push(check("mlx-lm", Fail,
                format!("mlx-lm {v}: too old for newer models (0.29.1 cannot load Qwen3.5)"),
                "`pip install -U mlx-lm` (we measured with 0.32.2).")),
            Some(v) => c.push(check("mlx-lm", Status::Ok, format!("mlx-lm {v}"), "")),
        }
    }
    if let Some(r) = i.ram_gb {
        if r <= 8 {
            c.push(check("Memory", Warn,
                format!("{r} GB: stick to ~3 GB models (a 4B at 4-bit); bigger ones swap or crash"),
                "Use a 4-bit model of 4B or smaller, close heavy apps, and start the server with \
                 `fullthrottle serve` (memory-safe settings)."));
        } else if r <= 16 {
            c.push(check("Memory", Info, format!("{r} GB: a 4-bit 9B model (~6 GB) fits; keep context moderate"), ""));
        } else {
            c.push(check("Memory", Status::Ok, format!("{r} GB"), ""));
        }
    }
    if let (Some(wl), Some(_)) = (i.wired_limit_mb, i.ram_gb) {
        let txt = if wl == 0 { "macOS default (about 2/3 to 3/4 of RAM)".to_string() } else { format!("{wl} MB") };
        c.push(check("GPU memory limit", Info, format!("iogpu.wired_limit_mb = {txt}"), ""));
    }
    if i.on_battery == Some(true) {
        c.push(check("Power", Warn, "running on battery",
                     "Long runs: plug in, and use `caffeinate -i` so the Mac does not sleep."));
    }
    if let Some(d) = i.free_disk_gb.filter(|&d| d < 30) {
        c.push(check("Disk", Warn, format!("{d} GB free"), "Keep 30 GB+ free so macOS has room for swap."));
    }
    c
}

/// Ollama counts prompt + reply against num_ctx, 4,096 by default: too small for long reasoning.
pub fn ollama_context_check(base: &str) -> Check {
    let fix = "Set OLLAMA_CONTEXT_LENGTH=8192 (or more) for the Ollama server and restart it, or put \
               `fullthrottle proxy` in front, which asks for num_ctx=8192 on every request.";
    let ps: Option<Value> = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(3)).build()
        .get(&format!("{}/api/ps", ollama::root_of(base))).call().ok().and_then(|r| r.into_json().ok());
    let ctx = ps.as_ref().and_then(|v| v["models"].as_array())
        .and_then(|m| m.iter().filter_map(|x| x["context_length"].as_u64()).min());
    match ctx {
        Some(c) if c < 8192 => check("Ollama context", Status::Warn,
            format!("loaded model uses a {c}-token context (prompt + reply); long reasoning will be cut off"), fix),
        Some(c) => check("Ollama context", Status::Ok, format!("loaded model uses a {c}-token context"), ""),
        None => check("Ollama context", Status::Warn,
            "Ollama's default context is 4,096 tokens (prompt + reply) unless configured; \
             couldn't read the loaded model's setting", fix),
    }
}

/// llama-server reports the context each request gets, with --parallel already accounted for.
pub fn llamacpp_context_check(base: &str, model: &str) -> Check {
    let fix = "Restart llama-server with `-c 8192 -np 1` (or a bigger -c). With more than one slot (`-np N`), \
               -c may be split between them.";
    match llamacpp::props(base, model).and_then(|v| v["default_generation_settings"]["n_ctx"].as_u64()).filter(|&c| c > 0) {
        Some(c) if c < 8192 => check("llama.cpp context", Status::Warn,
            format!("llama-server gives each request a {c}-token context (prompt + reply); long reasoning will be cut off"), fix),
        Some(c) => check("llama.cpp context", Status::Ok, format!("llama-server gives each request a {c}-token context"), ""),
        None => check("llama.cpp context", Status::Warn, "couldn't read llama-server's context size", fix),
    }
}

// ------------------------------------------------------------------ server

/// The address of a llama-server that is up but still loading its model, if there is one.
pub fn loading(server: Option<&str>) -> Option<String> {
    let bases: Vec<String> = match server {
        Some(s) => vec![resolve_server(s)],
        None => SERVERS.iter().map(|(_, u)| u.to_string()).collect(),
    };
    bases.into_iter().find(|u| llamacpp::loading(u))
}

pub fn discover(server: Option<&str>) -> Option<(String, String, Vec<String>)> {
    let cands: Vec<(String, String)> = match server {
        Some(s) => vec![("custom".into(), resolve_server(s))],
        None => SERVERS.iter().map(|(k, u)| (k.to_string(), u.to_string())).collect(),
    };
    cands.into_iter().find_map(|(k, u)| list_models(&u, 2).map(|ids| (k, u, ids)))
}

fn ask_17x23(m: &dyn Chat, extra: Map<String, Value>, max: u64) -> anyhow::Result<crate::client::Completion> {
    let msgs = [json!({"role": "user", "content": "What is 17 * 23? Reply with only the number."})];
    let mut s = extra;
    s.insert("temperature".into(), json!(0.0));
    m.chat(&msgs, max, &s)
}

fn no_think() -> Map<String, Value> {
    json!({"chat_template_kwargs": {"enable_thinking": false}}).as_object().cloned().unwrap()
}

pub fn thinking_check(m: &dyn Chat, ollama: bool) -> Vec<Check> {
    use Status::{Fail, Info, Warn};
    let (off, plain) = match (ask_17x23(m, no_think(), 2048), ask_17x23(m, Map::new(), 2048)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return vec![check("Thinking switch", Warn, format!("could not test: {e}"), "")],
    };
    let mut c = vec![];
    let longest = if off.completion_tokens >= plain.completion_tokens { &off } else { &plain };
    if longest.completion_tokens >= 100 {
        c.push(check("Speed", Info, format!("{:.1} tokens/s", longest.tokens_per_second()), ""));
    }
    if off.raw.contains("<think>") || off.completion_tokens > 300 {
        c.push(check("Thinking switch", Fail,
            format!("with enable_thinking=false the model still used {} tokens for a one-number answer",
                    off.completion_tokens),
            "Your server ignores the switch. Ollama: send `\"think\": false`. LM Studio: turn reasoning \
             off in the model settings. llama-server: restart it with `--reasoning off` and without `--no-jinja` \
             (older builds: `--jinja --reasoning-budget 0`). Or use a non-thinking model."));
    } else if plain.completion_tokens > 200.max(4 * off.completion_tokens) {
        c.push(check("Thinking switch", Warn,
            format!("this model thinks by default: {} tokens without the switch, {} with it",
                    plain.completion_tokens, off.completion_tokens),
            format!("When you want fast answers, make sure your app sends {}: {:.0}x fewer tokens on this question.",
                    if ollama { "`\"think\": false` to Ollama's API (in `ollama run`, type `/set nothink`)" }
                    else { "`chat_template_kwargs: {\"enable_thinking\": false}` (preset `qwen-nothink` does)" },
                    plain.completion_tokens as f64 / off.completion_tokens.max(1) as f64)));
    } else {
        c.push(check("Thinking switch", Status::Ok,
            format!("no hidden thinking ({} tokens for a one-number answer)", plain.completion_tokens), ""));
    }
    c
}

pub fn sampling_check(m: &dyn Chat) -> Check {
    let mut s = no_think();
    for (k, v) in [("top_k", json!(20)), ("min_p", json!(0.0)), ("presence_penalty", json!(1.5))] {
        s.insert(k.into(), v);
    }
    match ask_17x23(m, s, 16) {
        Ok(_) => check("Sampling fields", Status::Ok, "server accepts top_k, min_p, presence_penalty", ""),
        Err(e) if e.to_string().starts_with("HTTP") => check("Sampling fields", Status::Warn,
            format!("server rejected model-card sampling fields ({e})"),
            "Remove unsupported fields, or the model runs on generic settings."),
        Err(e) => check("Sampling fields", Status::Warn, format!("could not test: {e}"), ""),
    }
}

pub fn budget_probe(m: &dyn Chat, items: &[Item], max_tokens: u64, sampling: &Map<String, Value>)
    -> anyhow::Result<(Vec<Check>, Value)> {
    use Status::{Fail, Info, Warn};
    let (mut cut, mut tokens, mut secs) = (0usize, 0u64, 0.0f64);
    let mut rows = vec![];
    for (i, it) in items.iter().enumerate() {
        let msgs = [json!({"role": "system", "content": INT_SYSTEM}), json!({"role": "user", "content": it.question})];
        let c = m.chat(&msgs, max_tokens, sampling)?;
        let was_cut = c.finish_reason == "length";
        cut += was_cut as usize;
        tokens += c.completion_tokens;
        secs += c.seconds;
        rows.push(json!({"id": it.id, "tokens": c.completion_tokens, "cut_off": was_cut}));
        eprintln!("  probe {}/{}: {} tokens{}, {:.0}s", i + 1, items.len(), c.completion_tokens,
                  if was_cut { " (cut off)" } else { "" }, c.seconds);
    }
    let tps = if secs > 0.0 { tokens as f64 / secs } else { 0.0 };
    let mut checks = vec![if cut > 0 {
        check("Output budget", Fail,
            format!("{cut} of {} hard questions were cut off at {max_tokens} tokens", items.len()),
            "Raise max_tokens (we measured 71.4% -> 87.5% on hard MATH going from 4,096 to 8,192). \
             Easy questions stop early on their own, so this costs them nothing.")
    } else {
        check("Output budget", Status::Ok, format!("none of {} hard questions hit the {max_tokens}-token limit", items.len()), "")
    }];
    if tps > 0.0 {
        let mins = 8192.0 / tps / 60.0;
        checks.push(check("Client timeout", if mins > 10.0 { Warn } else { Info },
            format!("at {tps:.1} tokens/s, an 8,192-token reply takes about {mins:.0} min"),
            format!("Set your client/request timeout above {:.0} min, or long answers fail with a \
                     timeout instead of finishing.", mins * 1.5)));
    }
    Ok((checks, json!({"questions": items.len(), "cut_off": cut, "max_tokens": max_tokens,
                       "tokens_per_second": (tps * 10.0).round() / 10.0, "rows": rows})))
}

// ------------------------------------------------------------------ serve

#[derive(Debug, Clone, Default)]
pub struct ServeOpts {
    /// mlx_lm.server --prompt-cache-size; None = 0 (see serve_command)
    pub prompt_cache: Option<u32>,
    /// Experimental: a small draft model for speculative decoding
    pub draft_model: Option<String>,
    pub num_draft_tokens: Option<u32>,
}

/// The mlx_lm.server command for this machine, plus one note per setting explaining it.
pub fn serve_command(model: &str, ram_gb: Option<u64>, port: u16, python: &str, o: &ServeOpts)
    -> (Vec<String>, Vec<String>) {
    let mut cmd: Vec<String> = [python, "-m", "mlx_lm.server", "--model", model, "--port", &port.to_string()]
        .iter().map(|s| s.to_string()).collect();
    let mut notes = vec![];
    let cache = o.prompt_cache.unwrap_or(0);
    cmd.extend(["--prompt-cache-size".to_string(), cache.to_string()]);
    notes.push(if cache == 0 {
        "--prompt-cache-size 0: mlx-lm 0.32 raises 'Sequence has an empty prompt' and stops generating when \
         a reply is continued from a fully cached prompt, which the proxy does for cut-off replies. Pass \
         --prompt-cache N to turn the cache back on if you don't use the proxy.".to_string()
    } else {
        format!("--prompt-cache-size {cache}: faster repeated prompts, but continuing cut-off replies through \
                 the proxy can crash mlx-lm 0.32 ('empty prompt').")
    });
    if ram_gb.is_none_or(|r| r <= 8) {
        cmd.extend(["--prefill-step-size", "512"].map(String::from));
        notes.push("--prefill-step-size 512: 8 GB (or unknown) RAM. Smaller prefill steps fixed a Metal \
                    'Insufficient Memory' crash on an M1 Air 8 GB.".into());
    }
    if let Some(d) = &o.draft_model {
        if model.to_lowercase().contains("qwen3.5") {
            notes.push(format!("--draft-model {d} skipped: speculative decoding isn't supported for Qwen3.5 in \
                                mlx-lm 0.32 (its recurrent layers can't roll back rejected drafts)."));
        } else {
            cmd.extend(["--draft-model".to_string(), d.clone()]);
            if let Some(k) = o.num_draft_tokens {
                cmd.extend(["--num-draft-tokens".to_string(), k.to_string()]);
            }
            notes.push(format!("--draft-model {d} (experimental): speculative decoding. Measured on Qwen3 4B with a \
                                0.6B draft: 1.43x faster on average with 4 draft tokens, same answers."));
        }
    }
    (cmd, notes)
}

// ------------------------------------------------------------------ report

pub fn report(checks: &[Check]) -> String {
    let mut out = String::new();
    for c in checks {
        let icon = match c.status { Status::Ok => "✓", Status::Warn => "!", Status::Fail => "✗", Status::Info => "·" };
        out += &format!(" {icon} {:<17} {}\n", c.name, c.detail);
        if !c.fix.is_empty() && matches!(c.status, Status::Warn | Status::Fail) {
            out += &format!("   {:<17} fix: {}\n", "", c.fix);
        }
    }
    let fails = checks.iter().filter(|c| c.status == Status::Fail).count();
    let warns = checks.iter().filter(|c| c.status == Status::Warn).count();
    out += &if fails + warns > 0 { format!("\n {fails} problem(s), {warns} warning(s).") }
           else { "\n No problems found.".into() };
    out
}

pub const RESULTS_FORM: &str =
    "https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues/new?template=doctor-result.yml";

/// A Markdown result card for the community results form. Paths under the home folder are
/// shortened to ~ so no user name leaves the machine.
pub fn share_card(info: &SystemInfo, checks: &[Check], probe: &Value) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    let clean = |s: &str| if home.len() > 1 { s.replace(&home, "~") } else { s.to_string() };
    let mut out = format!("### FullThrottle Doctor result\n\n- FullThrottle {}\n- {} ({}), {} GB RAM, {}\n\n",
        env!("CARGO_PKG_VERSION"), info.chip.clone().unwrap_or_else(|| "unknown CPU".into()), info.arch,
        info.ram_gb.map_or("?".into(), |r| r.to_string()), info.os);
    out += "| Check | Status | Detail |\n| --- | --- | --- |\n";
    for c in checks.iter().filter(|c| c.name != "Machine") {
        let st = match c.status { Status::Ok => "ok", Status::Warn => "warn", Status::Fail => "fail", Status::Info => "info" };
        out += &format!("| {} | {st} | {} |\n", c.name, clean(&c.detail).replace('|', "/"));
    }
    if probe.is_object() {
        out += &format!("\nBudget probe: {} of {} hard questions cut off at {} tokens, {} tokens/s\n",
            probe["cut_off"], probe["questions"], probe["max_tokens"], probe["tokens_per_second"]);
    }
    out
}

pub struct DoctorArgs<'a> {
    pub python: Option<&'a str>,
    pub server: Option<&'a str>,
    pub model: Option<&'a str>,
    pub probe: usize,
    pub max_tokens: u64,
    pub sampling: Map<String, Value>,
    pub json: bool,
    pub share: bool,
    pub timeout: u64,
}

/// Run every check without printing (used by the CLI and the MCP server).
pub fn collect(a: &DoctorArgs) -> anyhow::Result<(SystemInfo, Vec<Check>, Value)> {
    use Status::{Fail, Warn};
    let info = system_info(&sh, &find_python(a.python, &sh));
    let mut checks = system_checks(&info);
    let mut probe_stats = Value::Null;
    match discover(a.server) {
        None => checks.push(match loading(a.server) {
            Some(u) => check("Server", Fail, format!("llama-server at {u} is still loading its model"),
                "Wait until it has loaded, then run the doctor again."),
            None => check("Server", Fail, match a.server {
                Some(s) => format!("no OpenAI-compatible server at {}", resolve_server(s)),
                None => "no OpenAI-compatible server found on ports 8080, 1234, 11434 or 9931".into() },
                "Start one, e.g. `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`, or pass --server <url>."),
        }),
        Some((kind, base, ids)) => {
            let model = a.model.map(String::from).or_else(|| ids.first().cloned());
            let backend = Backend::detect(&base);
            let is_oll = backend == Backend::Ollama;
            let kind = backend.name(kind);
            checks.push(check("Server", Status::Ok, format!("{kind} at {base}{}",
                model.as_ref().map_or(String::new(), |m| format!(", model {m}"))), ""));
            match model {
                None => checks.push(check("Model", Warn, "server lists no models", "Pass --model <id>.")),
                Some(m) => {
                    let client = ollama::connect(&base, &m, a.timeout, backend, ollama::DEFAULT_NUM_CTX);
                    let client = client.as_ref();
                    checks.extend(thinking_check(client, is_oll));
                    checks.push(sampling_check(client));
                    if is_oll {
                        // after the test requests above, so the model is loaded and /api/ps shows its context
                        checks.push(ollama_context_check(&base));
                    } else if backend == Backend::LlamaCpp {
                        checks.push(llamacpp_context_check(&base, &m));
                    }
                    if a.probe > 0 {
                        let hard: Vec<Item> = crate::dataset::load_math500_int()?
                            .into_iter().filter(|i| i.level == 5).take(a.probe).collect();
                        eprintln!("Budget probe: {} level-5 MATH questions at max_tokens={} (a few minutes each)...",
                                  hard.len(), a.max_tokens);
                        let (pc, stats) = budget_probe(client, &hard, a.max_tokens, &a.sampling)?;
                        checks.extend(pc);
                        probe_stats = stats;
                    }
                }
            }
        }
    }
    Ok((info, checks, probe_stats))
}

pub fn run(a: DoctorArgs) -> anyhow::Result<Vec<Check>> {
    let (info, checks, probe_stats) = collect(&a)?;
    if a.share {
        println!("{}", share_card(&info, &checks, &probe_stats));
        println!("Paste the card above into: {RESULTS_FORM}");
    } else if a.json {
        println!("{}", serde_json::to_string_pretty(&json!({"system": info, "checks": checks, "probe": probe_stats}))?);
    } else {
        println!("\nFullThrottle Doctor\n\n{}", report(&checks));
        if a.probe == 0 {
            println!("\n Tip: add --probe 3 to test whether hard questions get cut off at your token limit.");
        }
    }
    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategies::tests::Script;

    fn status(c: &[Check], name: &str) -> Status { c.iter().find(|x| x.name == name).unwrap().status }

    #[test]
    fn thinking_default_on_warns() {
        let m = Script::new(&[("391", 3, "stop"), ("<think>long</think>391", 1160, "stop")]);
        assert_eq!(status(&thinking_check(&m, false), "Thinking switch"), Status::Warn);
    }

    #[test]
    fn thinking_switch_ignored_fails() {
        let m = Script::new(&[("<think>x</think>391", 900, "stop"), ("<think>x</think>391", 900, "stop")]);
        assert_eq!(status(&thinking_check(&m, false), "Thinking switch"), Status::Fail);
    }

    #[test]
    fn thinking_ok() {
        let m = Script::new(&[("391", 3, "stop"), ("391", 3, "stop")]);
        assert_eq!(status(&thinking_check(&m, false), "Thinking switch"), Status::Ok);
    }

    #[test]
    fn probe_counts_cut_offs() {
        let m = Script::new(&[("...", 4096, "length"), ("Answer: 3", 900, "stop")]);
        let items = vec![Item { question: "q".into(), answer: "3".into(), id: "a".into(), level: 5 }; 2];
        let (c, stats) = budget_probe(&m, &items, 4096, &Map::new()).unwrap();
        assert_eq!(status(&c, "Output budget"), Status::Fail);
        assert_eq!(stats["cut_off"], 1);
    }

    #[test]
    fn eight_gb_mac_with_old_python() {
        let fake = |cmd: &[&str]| -> Option<String> {
            Some(match cmd.join(" ").as_str() {
                "sysctl -n hw.memsize" => (8u64 << 30).to_string(),
                "sysctl -n machdep.cpu.brand_string" => "Apple M1".into(),
                "sysctl -n iogpu.wired_limit_mb" => "0".into(),
                "pmset -g batt" => "Now drawing from 'Battery Power'".into(),
                "df -k /" => "Filesystem 1K-blocks Used Available\n/dev/disk3 1 1 20971520".into(),
                s if s.contains("platform") => "3.9.6".into(),
                s if s.contains("mlx-lm") => "0.29.1".into(),
                _ => return None,
            })
        };
        let mut i = system_info(&fake, "python3");
        i.mac = true;
        i.arch = "arm64".into();
        if !cfg!(target_os = "macos") { // system_info only runs sysctl on macOS; fill in as a Mac would
            i.ram_gb = Some(8); i.chip = Some("Apple M1".into()); i.on_battery = Some(true); i.wired_limit_mb = Some(0);
        }
        let c = system_checks(&i);
        assert_eq!(status(&c, "Python"), Status::Warn);
        assert_eq!(status(&c, "mlx-lm"), Status::Fail);
        assert_eq!(status(&c, "Memory"), Status::Warn);
        assert_eq!(status(&c, "Power"), Status::Warn);
        assert_eq!(status(&c, "Disk"), Status::Warn);
    }

    #[test]
    fn explicit_python_wins_and_missing_one_is_info() {
        let none = |_: &[&str]| -> Option<String> { None };
        assert_eq!(find_python(Some("/x/bin/python"), &none), "/x/bin/python");
        let i = system_info(&none, "/nonexistent/python");
        assert_eq!(status(&system_checks(&i), "Python"), Status::Info);
    }

    fn flag(cmd: &[String], name: &str) -> Option<String> {
        cmd.iter().position(|c| c == name).and_then(|i| cmd.get(i + 1).cloned())
    }

    #[test]
    fn serve_is_crash_proof_by_default() {
        let (c, _) = serve_command("m", Some(8), 8080, "python3", &ServeOpts::default());
        assert_eq!(flag(&c, "--prompt-cache-size").as_deref(), Some("0"));
        assert_eq!(flag(&c, "--prefill-step-size").as_deref(), Some("512"));
        let (c, _) = serve_command("m", Some(32), 8080, "python3", &ServeOpts { prompt_cache: Some(4), ..Default::default() });
        assert_eq!(flag(&c, "--prompt-cache-size").as_deref(), Some("4"));
        assert_eq!(flag(&c, "--prefill-step-size"), None);
    }

    #[test]
    fn draft_model_is_passed_except_for_qwen35() {
        let o = ServeOpts { draft_model: Some("mlx-community/Qwen3-0.6B-4bit".into()), num_draft_tokens: Some(4), ..Default::default() };
        let (c, _) = serve_command("mlx-community/Qwen3-4B-4bit", Some(8), 8080, "python3", &o);
        assert_eq!(flag(&c, "--draft-model").as_deref(), Some("mlx-community/Qwen3-0.6B-4bit"));
        assert_eq!(flag(&c, "--num-draft-tokens").as_deref(), Some("4"));
        let (c, notes) = serve_command("mlx-community/Qwen3.5-4B-4bit", Some(8), 8080, "python3", &o);
        assert_eq!(flag(&c, "--draft-model"), None);
        assert!(notes.iter().any(|n| n.contains("isn't supported for Qwen3.5")));
    }

    #[test]
    fn share_card_hides_the_home_folder() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/someone".into());
        let info = SystemInfo { os: "macos".into(), arch: "arm64".into(), chip: Some("Apple M1".into()),
                                ram_gb: Some(8), ..Default::default() };
        let checks = vec![check("Python", Status::Ok, format!("{home}/projects/x/.venv/bin/python is Python 3.12"), "")];
        let card = share_card(&info, &checks, &json!({"cut_off": 1, "questions": 3, "max_tokens": 4096, "tokens_per_second": 19.8}));
        assert!(card.contains("~/projects/x/.venv/bin/python") && !card.contains(&format!("{home}/projects")));
        assert!(card.contains("Apple M1 (arm64), 8 GB RAM"));
        assert!(card.contains("1 of 3 hard questions cut off at 4096 tokens"));
    }

    #[test]
    fn versions() {
        assert!(version_tuple("0.32.2") > version_tuple("0.29.1"));
        assert_eq!(version_tuple("1.0rc1"), (1, 0, 0));
    }
}
