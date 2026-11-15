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

fn init_logging() -> Option<tracing_appender::non_blocking::WorkerGuard> {
    use tracing_subscriber::prelude::*;

    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let log_dir = uv_app::service::default_app_data_dir().join("logs");
    let file_appender = std::fs::create_dir_all(&log_dir).ok().and_then(|()| {
        tracing_appender::rolling::Builder::new()
            .rotation(tracing_appender::rolling::Rotation::DAILY)
            .filename_prefix("ultravision")
            .filename_suffix("log")
            .max_log_files(14)
            .build(&log_dir)
            .ok()
    });

    match file_appender {
        Some(appender) => {
            let (writer, guard) = tracing_appender::non_blocking(appender);
            let _ = tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer().with_writer(std::io::stdout))
                .with(
                    tracing_subscriber::fmt::layer()
                        .with_writer(writer)
                        .with_ansi(false),
                )
                .try_init();
            Some(guard)
        }
        None => {
            let _ = tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer().with_writer(std::io::stdout))
                .try_init();
            None
        }
    }
}

fn main() {
    let _log_guard = init_logging();

    std::panic::set_hook(Box::new(|info| {
        let backtrace = std::backtrace::Backtrace::force_capture();
        tracing::error!(panic = %info, backtrace = %backtrace, "unhandled panic");
        eprintln!("UltraVision panic: {info}\n{backtrace}");
    }));

    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        "UltraVision starting"
    );
    let gpu = uv_ml::detect_nvidia_cuda_hardware();
    tracing::info!(
        gpu_present = gpu.nvidia_gpu_present,
        gpu = ?gpu.gpu_name,
        vram_mb = ?gpu.vram_mb,
        driver = ?gpu.driver_version,
        provider = ?uv_ml::loaded_ort_flavor(),
        "hardware context"
    );

    let args: Vec<String> = env::args().collect();
    if args.iter().any(|arg| arg == "--log-check") {
        let log_dir = uv_app::service::default_app_data_dir().join("logs");
        tracing::info!(path = %log_dir.display(), "log check");
        println!("logs: {}", log_dir.display());
        return;
    }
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
