//! Standalone Mapperatorinator super timing CLI.
//!
//! Usage:
//! - `mapperatorinator --version`
//! - `mapperatorinator --weights <model.gguf> --audio <wav-or-dash> [--device gpu|cpu] [--progress]`

use std::ffi::OsString;
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mapperatorinator_burn::{Device, Mono, Timer, TimingPoint, graphics_card, read_wav};
use serde::Serialize;

/// Usage summary printed for `--help` and argument errors.
const USAGE: &str = "usage: mapperatorinator --weights <model.gguf> --audio <wav-or-dash> [--device gpu|cpu] [--progress]";

/// Exit status returned when `--device gpu` is requested and no hardware GPU is available.
const NO_GPU_EXIT: u8 = 2;

/// Parsed command-line action.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    /// Print the binary name and version and exit without touching the GPU.
    Version,
    /// Print usage help and exit.
    Help,
    /// Run Mapperatorinator's super timing model.
    Run {
        /// Path to the pruned GGUF weights file.
        weights: PathBuf,
        /// Path to the song audio file.
        audio: PathBuf,
        /// Target inference device (`gpu` by default).
        device: Device,
        /// Whether to emit progress JSON lines on stdout before the final points.
        progress: bool,
    },
}

/// Progress counts emitted while decoding windows.
#[derive(Serialize)]
struct ProgressCounts {
    /// Windows decoded so far.
    done: usize,
    /// Total windows to decode.
    total: usize,
}

/// One progress JSON line.
#[derive(Serialize)]
struct ProgressLine {
    /// Current progress counts.
    progress: ProgressCounts,
}

/// Marker line emitted when no hardware GPU is available.
#[derive(Serialize)]
struct NoGpuLine {
    /// Always `true`.
    no_gpu: bool,
}

/// Final JSON line carrying the fused osu! timing points.
#[derive(Serialize)]
struct PointsLine<'a> {
    /// Uninherited timing points produced by super timing.
    points: &'a [TimingPoint],
}

/// Parse command-line arguments (excluding `argv[0]`).
fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut iter = args.into_iter();
    let mut weights = None;
    let mut audio = None;
    let mut device = Device::Gpu;
    let mut progress = false;
    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--version" | "-V") => return Ok(Command::Version),
            Some("--help" | "-h") => return Ok(Command::Help),
            Some("--progress") => progress = true,
            Some("--weights") => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value after --weights".to_owned())?;
                weights = Some(PathBuf::from(value));
            }
            Some("--audio") => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value after --audio".to_owned())?;
                audio = Some(PathBuf::from(value));
            }
            Some("--device") => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value after --device".to_owned())?;
                device = match value.to_str() {
                    Some("gpu") => Device::Gpu,
                    Some("cpu") => Device::Cpu,
                    _ => {
                        return Err(format!(
                            "unknown device '{}': expected gpu or cpu\n{USAGE}",
                            value.to_string_lossy()
                        ));
                    }
                };
            }
            _ => {
                return Err(format!(
                    "unexpected argument: {}\n{USAGE}",
                    arg.to_string_lossy()
                ));
            }
        }
    }
    let Some(weights) = weights else {
        return Err(format!("missing --weights\n{USAGE}"));
    };
    let Some(audio) = audio else {
        return Err(format!("missing --audio\n{USAGE}"));
    };
    Ok(Command::Run {
        weights,
        audio,
        device,
        progress,
    })
}

/// Write a single serialized JSON line and flush it immediately.
fn write_line(out: &mut impl Write, payload: &impl Serialize) -> io::Result<()> {
    serde_json::to_writer(&mut *out, payload).map_err(io::Error::other)?;
    writeln!(out)?;
    out.flush()
}

/// Write a progress line to `out` and flush it immediately.
fn write_progress(out: &mut impl Write, done: usize, total: usize) -> io::Result<()> {
    write_line(
        out,
        &ProgressLine {
            progress: ProgressCounts { done, total },
        },
    )
}

/// Write the no-GPU marker line to `out` and flush it.
fn write_no_gpu(out: &mut impl Write) -> io::Result<()> {
    write_line(out, &NoGpuLine { no_gpu: true })
}

/// Write the final timing points JSON line to `out` and flush it.
fn write_points(out: &mut impl Write, points: &[TimingPoint]) -> io::Result<()> {
    write_line(out, &PointsLine { points })
}

/// Outcome of running Mapperatorinator from the command line.
enum RunOutcome {
    /// Timing points were written to stdout.
    Done,
    /// GPU inference was requested without a usable hardware GPU.
    NoGpu,
}

/// Load WAV audio from `audio` (or stdin when `audio` is `-`).
fn load_audio(audio: &Path) -> Result<Mono, String> {
    if audio == Path::new("-") {
        read_wav(BufReader::new(io::stdin().lock())).map_err(|why| format!("{why:#}"))
    } else {
        let file =
            std::fs::File::open(audio).map_err(|why| format!("{}: {why}", audio.display()))?;
        read_wav(BufReader::new(file)).map_err(|why| format!("{}: {why:#}", audio.display()))
    }
}

/// Check GPU availability if needed, load `weights`, decode `audio`, and emit NDJSON output.
fn run_timer(
    weights: &Path,
    audio: &Path,
    device: Device,
    progress: bool,
    out: &mut impl Write,
) -> Result<RunOutcome, String> {
    if device == Device::Gpu && !graphics_card() {
        write_no_gpu(out).map_err(|why| why.to_string())?;
        return Ok(RunOutcome::NoGpu);
    }
    let mono = load_audio(audio)?;
    let model = std::fs::read(weights).map_err(|why| format!("{}: {why}", weights.display()))?;
    let timer =
        Timer::load(&model, device).map_err(|why| format!("{}: {why:#}", weights.display()))?;
    let points = timer
        .run(&mono, |done, total| {
            !progress || write_progress(out, done, total).is_ok()
        })
        .map_err(|why| format!("{why:#}"))?;
    write_points(out, &points).map_err(|why| why.to_string())?;
    Ok(RunOutcome::Done)
}

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let result = match parse_args(std::env::args_os().skip(1)) {
        Ok(Command::Version) => writeln!(stdout, "mapperatorinator {}", env!("CARGO_PKG_VERSION"))
            .map(|()| RunOutcome::Done)
            .map_err(|why| why.to_string()),
        Ok(Command::Help) => writeln!(stdout, "{USAGE}")
            .map(|()| RunOutcome::Done)
            .map_err(|why| why.to_string()),
        Ok(Command::Run {
            weights,
            audio,
            device,
            progress,
        }) => run_timer(&weights, &audio, device, progress, &mut stdout),
        Err(why) => Err(why),
    };
    match result {
        Ok(RunOutcome::Done) => ExitCode::SUCCESS,
        Ok(RunOutcome::NoGpu) => {
            drop(writeln!(
                stderr,
                "no graphics card found; pass --device cpu to run on the CPU"
            ));
            ExitCode::from(NO_GPU_EXIT)
        }
        Err(why) => {
            drop(writeln!(stderr, "{why}"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_version_and_help_flags() {
        assert_eq!(parse_args(args(&["--version"])), Ok(Command::Version));
        assert_eq!(parse_args(args(&["-V"])), Ok(Command::Version));
        assert_eq!(parse_args(args(&["--help"])), Ok(Command::Help));
        assert_eq!(parse_args(args(&["-h"])), Ok(Command::Help));
    }

    #[test]
    fn parses_run_defaults_and_options() {
        assert_eq!(
            parse_args(args(&["--weights", "m.gguf", "--audio", "song.ogg"])),
            Ok(Command::Run {
                weights: PathBuf::from("m.gguf"),
                audio: PathBuf::from("song.ogg"),
                device: Device::Gpu,
                progress: false,
            })
        );
        assert_eq!(
            parse_args(args(&[
                "--audio",
                "song.ogg",
                "--device",
                "cpu",
                "--progress",
                "--weights",
                "m.gguf",
            ])),
            Ok(Command::Run {
                weights: PathBuf::from("m.gguf"),
                audio: PathBuf::from("song.ogg"),
                device: Device::Cpu,
                progress: true,
            })
        );
    }

    #[test]
    fn rejects_invalid_device_and_missing_arguments() {
        parse_args(args(&[])).unwrap_err();
        parse_args(args(&[
            "--weights",
            "m.gguf",
            "--audio",
            "song.ogg",
            "--device",
            "tpu",
        ]))
        .unwrap_err();
        parse_args(args(&["--weights", "m.gguf"])).unwrap_err();
        parse_args(args(&["--audio", "song.ogg"])).unwrap_err();
        parse_args(args(&["--device"])).unwrap_err();
    }

    #[test]
    fn writes_ndjson_progress_no_gpu_and_points_lines() {
        let mut buf = Vec::new();
        write_progress(&mut buf, 16, 128).unwrap();
        write_no_gpu(&mut buf).unwrap();
        write_points(
            &mut buf,
            &[TimingPoint {
                offset_us: 1_250_000,
                ms_per_beat: 500.0,
                meter: 4,
            }],
        )
        .unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            lines,
            vec![
                serde_json::json!({ "progress": { "done": 16, "total": 128 } }),
                serde_json::json!({ "no_gpu": true }),
                serde_json::json!({
                    "points": [{ "offset_us": 1_250_000, "ms_per_beat": 500.0, "meter": 4 }]
                }),
            ]
        );
    }
}
