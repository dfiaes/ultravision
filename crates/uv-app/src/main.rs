//! UltraVision desktop application entry point and M0 Spike reporter.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

fn parse_spike_report_path(args: &[String]) -> Option<PathBuf> {
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--spike-report" {
            return args.get(i + 1).map(PathBuf::from);
        }
        if let Some(rest) = arg.strip_prefix("--spike-report=") {
            return Some(PathBuf::from(rest));
        }
        i += 1;
    }
    None
}

fn main() {
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(true)
        .try_init();

    let args: Vec<String> = env::args().collect();
    if let Some(out_path) = parse_spike_report_path(&args) {
        match uv_app::run_all_spikes() {
            Ok(report) => {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                    && let Err(err) = fs::create_dir_all(parent)
                {
                    eprintln!("failed to create parent directory for spike report: {err}");
                    process::exit(2);
                }
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => {
                        if let Err(err) = fs::write(&out_path, &json) {
                            eprintln!(
                                "failed to write spike report to {}: {err}",
                                out_path.display()
                            );
                            process::exit(2);
                        }
                        println!("{json}");
                        if !report.all_passed {
                            process::exit(1);
                        }
                    }
                    Err(err) => {
                        eprintln!("failed to serialize spike report: {err}");
                        process::exit(2);
                    }
                }
            }
            Err(err) => {
                eprintln!("spike execution failed: {err}");
                process::exit(2);
            }
        }
        return;
    }

    use uv_core::ShellIntegration;
    use uv_platform::WindowsShellIntegration;

    let shell = WindowsShellIntegration::new();
    let _instance_guard = match shell.single_instance("ultravision-desktop") {
        Ok(guard) => guard,
        Err(err) => {
            eprintln!(
                "UltraVision já está em execução. Feche a outra instância antes de abrir uma nova. ({err})"
            );
            process::exit(1);
        }
    };

    if let Err(err) = uv_app::ui::run_desktop_app() {
        eprintln!("falha ao iniciar interface gráfica UltraVision: {err}");
        process::exit(1);
    }
}
