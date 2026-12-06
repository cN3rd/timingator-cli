//! Mapperatorinator V32 super timing generator in Rust using burn.
//!
//! Ported from OliBomby/Mapperatorinator (MIT). Runs the V32 model over 16.4 s audio windows
//! across multiple randomly shifted passes, fuses predicted beat, measure, and timing-point events
//! into a single beat grid, and converts the grid into osu! timing points.
//!
//! [`Timer`] executes on GPU (`wgpu`) or CPU (`flex`) while keeping burn types private to this
//! crate.

mod audio;
mod generate;
mod gguf;
mod model;
mod signal;
mod super_timing;
mod timing;
mod tokenizer;
mod wav;

use std::num::NonZeroU32;

use anyhow::{Context, Result};
use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use burn::tensor::DeviceKind;
use burn::tensor::wgpu::wgpu::DeviceType;

use crate::audio::{WINDOW_MS, truncated_ms};
use crate::generate::{Conditions, Window};
use crate::model::Model;
use crate::super_timing::fuse;
use crate::timing::TimingBuilder;
use crate::tokenizer::{Event, Tokenizer};
#[expect(
    clippy::pub_use,
    clippy::useless_attribute,
    reason = "re-export public sample rate, timing point, and WAV helpers at crate root"
)]
pub use crate::{
    audio::SAMPLE_RATE,
    timing::TimingPoint,
    wav::{Mono, read_wav},
};

/// Super timing execution parameters.
#[derive(Clone, Debug)]
pub(crate) struct Options {
    /// Number of shifted passes over the song (`timer_iterations`).
    pub iterations: usize,
    /// Minimum histogram share for a beat length to set local BPM (`timer_bpm_threshold`).
    pub bpm_threshold: f64,
    /// Maximum deviation in milliseconds before inserting a new timing point (`timing_leniency`).
    pub leniency: f64,
    /// Decoder batch size in windows.
    pub batch: usize,
    /// Encoder batch size in windows.
    pub encoder_batch: usize,
    /// PRNG seed for pass offsets.
    pub seed: u64,
    /// Explicit pass offsets in milliseconds (overrides `seed` when set).
    pub offsets: Option<Vec<i64>>,
    /// Beatmap conditioning metadata included in each prompt.
    pub conditions: Conditions,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            iterations: 20,
            bpm_threshold: 0.1,
            leniency: 20.0,
            batch: 16,
            encoder_batch: 4,
            seed: 0,
            offsets: None,
            conditions: Conditions::default(),
        }
    }
}

/// `SplitMix64`, to draw pass offsets from a seed without a dependency.
struct Rng(u64);

impl Rng {
    /// The next 64 random bits.
    const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `low..high`.
    const fn range(&mut self, low: i64, high: i64) -> i64 {
        let span = high.saturating_sub(low).cast_unsigned();
        low.saturating_add(self.next().rem_euclid(span).cast_signed())
    }
}

/// The pass offsets for `options`: its own, or `iterations` drawn uniformly from
/// `-(window // 2)..window // 2` milliseconds, as upstream's `np.random.randint`.
pub(crate) fn offsets(options: &Options) -> Vec<i64> {
    options.offsets.clone().unwrap_or_else(|| {
        let half = truncated_ms((WINDOW_MS / 2.0).floor());
        let mut rng = Rng(options.seed);
        std::iter::repeat_with(|| rng.range(half.saturating_neg(), half))
            .take(options.iterations)
            .collect()
    })
}

/// Times the song `samples`, normalized mono at 16 kHz. A false `progress` return cancels
/// before the next batch; an in-flight model invocation cannot be interrupted.
#[expect(
    clippy::indexing_slicing,
    reason = "pass and window indices enumerate the segments; begin_remove is at most the length"
)]
pub(crate) fn run(
    model: &Model,
    tokenizer: &Tokenizer,
    samples: &[f32],
    options: &Options,
    progress: impl FnMut(usize, usize) -> bool,
) -> Result<Vec<TimingPoint>> {
    let offsets = offsets(options);
    let per_ms = i64::try_from(SAMPLE_RATE.div_euclid(1000))?;
    let segments: Vec<audio::Segments> = offsets
        .iter()
        .map(|&offset| {
            // A negative pad or removal is none.
            let begin_pad = usize::try_from(offset.saturating_mul(per_ms)).unwrap_or(0);
            let begin_remove = usize::try_from(offset.saturating_neg().saturating_mul(per_ms))
                .unwrap_or(0)
                .min(samples.len());
            audio::segment(&samples[begin_remove..], begin_pad)
        })
        .collect();
    let jobs: Vec<(usize, usize)> = segments
        .iter()
        .enumerate()
        .flat_map(|(p, s)| (0..s.windows.len()).map(move |w| (p, w)))
        .collect();

    let tokens = decode_batches(&jobs, options.batch, progress, |chunk| {
        let windows: Vec<Window<'_>> = chunk
            .iter()
            .map(|&(p, w)| Window {
                samples: &segments[p].windows[w],
                frame_time: segments[p].frame_times[w],
                song_length: segments[p].song_length,
            })
            .collect();
        generate::decode(
            model,
            tokenizer,
            &options.conditions,
            &windows,
            options.batch,
            options.encoder_batch,
        )
    })?;

    let mut pass_events: Vec<(i64, Vec<Event>)> =
        offsets.iter().map(|&o| (o, Vec::new())).collect();
    for (&(p, w), t) in jobs.iter().zip(tokens) {
        if let Some(t) = &t {
            pass_events[p]
                .1
                .extend(generate::events(tokenizer, t, segments[p].frame_times[w]));
        }
    }

    let num_ms = samples.len().saturating_mul(1000).div_euclid(SAMPLE_RATE);
    let grid = fuse(num_ms, &pass_events, options.bpm_threshold)?;
    Ok(TimingBuilder {
        leniency: options.leniency,
    }
    .generate_timing(&grid))
}

/// Inference backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// GPU via `wgpu`.
    Gpu,
    /// CPU via `flex`.
    Cpu,
}

/// Loaded V32 timing model and tokenizer.
pub struct Timer {
    /// Model weights on `device`.
    model: Model,
    /// Active inference backend.
    device: Device,
    /// Checkpoint tokenizer read from GGUF metadata.
    tokenizer: Tokenizer,
}

impl std::fmt::Debug for Timer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Timer")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl Timer {
    /// Load the V32 model and tokenizer from GGUF bytes onto `device`.
    ///
    /// # Errors
    ///
    /// Returns an error if `gguf` is invalid or missing tokenizer metadata.
    pub fn load(gguf: &[u8], device: Device) -> Result<Self> {
        let tokenizer = gguf::Gguf::parse(gguf)?
            .metadata
            .get("timingator.tokenizer")
            .and_then(|value| value.as_str().map(str::to_owned))
            .context("no timingator.tokenizer")?;
        let tokenizer = Tokenizer::from_json(&tokenizer)?;
        let backend = match device {
            Device::Gpu => {
                enable_kernel_cache();
                burn::tensor::Device::wgpu(DeviceKind::DefaultDevice)
            }
            Device::Cpu => burn::tensor::Device::flex(),
        };
        let model = Model::load(gguf, &backend)?;
        Ok(Self {
            model,
            device,
            tokenizer,
        })
    }

    /// Generate osu! timing points for `audio`, resampling to [`SAMPLE_RATE`] and peak-normalizing
    /// internally. `progress` receives `(done, total)` windows and returns `false` to cancel
    /// between batches.
    ///
    /// # Errors
    ///
    /// Returns an error if resampling fails, inference fails, or `progress` cancels execution.
    pub fn run(
        &self,
        audio: &Mono,
        progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Vec<TimingPoint>> {
        run(
            &self.model,
            &self.tokenizer,
            &heard(audio)?,
            &Options::default(),
            progress,
        )
    }
}

/// Resample `audio` to [`SAMPLE_RATE`] and peak-normalize non-silent audio to `1.0`.
fn heard(audio: &Mono) -> Result<Vec<f32>> {
    let rate = u32::try_from(SAMPLE_RATE).context("model sample rate out of range")?;
    let rate =
        NonZeroU32::new(rate).with_context(|| format!("invalid model sample rate: {rate}"))?;
    let mut samples = audio.resampled(rate)?.into_samples();
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    if peak > 0.0 {
        for sample in &mut samples {
            *sample /= peak;
        }
    }
    Ok(samples)
}

/// Enable `CubeCL`'s persistent compiled-kernel cache so Vulkan SPIR-V shaders are not recompiled
/// on every process start. No-op if the application configured `CubeCL` first.
fn enable_kernel_cache() {
    let mut config = CubeClRuntimeConfig::default();
    config.compilation.cache = true;
    let _: bool = CubeClRuntimeConfig::try_set(config.override_from_env());
}

/// Returns `true` if `wgpu` finds a hardware GPU (excluding software/CPU adapters). Initializes
/// the `wgpu` device on first call.
#[must_use]
pub fn graphics_card() -> bool {
    enable_kernel_cache();
    burn::tensor::Device::wgpu_options()
        .init_with_setup()
        .is_ok_and(|(_, setup)| setup.adapter.get_info().device_type != DeviceType::Cpu)
}

/// Decode batches until completion or cancellation between chunks.
fn decode_batches(
    jobs: &[(usize, usize)],
    batch: usize,
    mut progress: impl FnMut(usize, usize) -> bool,
    mut decode: impl FnMut(&[(usize, usize)]) -> Result<Vec<Option<Vec<u32>>>>,
) -> Result<Vec<Option<Vec<u32>>>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    anyhow::ensure!(progress(0, jobs.len()), "timing search cancelled");
    let mut tokens = Vec::with_capacity(jobs.len());
    for chunk in jobs.chunks(batch.max(1)) {
        tokens.extend(decode(chunk)?);
        anyhow::ensure!(
            progress(tokens.len(), jobs.len()),
            "timing search cancelled"
        );
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_gguf() {
        Timer::load(b"not a gguf file", Device::Cpu).unwrap_err();
        Timer::load(&[], Device::Cpu).unwrap_err();
    }

    #[test]
    fn heard_resamples_and_normalizes() {
        let rate = u32::try_from(SAMPLE_RATE).unwrap();
        let at = |hz: u32, samples: Vec<f32>| Mono::new(NonZeroU32::new(hz).unwrap(), samples);

        let loud = heard(&at(rate, vec![0.0, 0.25, -0.5, 0.125])).unwrap();
        let peak = loud.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        assert!((peak - 1.0).abs() < 1e-6, "expected unit peak: {peak}");

        // Silence has zero peak and must stay finite zero rather than dividing by zero.
        let quiet = heard(&at(rate, vec![0.0; 64])).unwrap();
        assert!(quiet.iter().all(|s| s.abs() < 1e-6 && s.is_finite()));

        let resampled = heard(&at(rate * 2, vec![0.0; 4096])).unwrap();
        assert!(
            resampled.len() < 4096,
            "expected halved sample count, got {}",
            resampled.len()
        );
    }

    #[test]
    fn offsets_deterministic_and_bounded() {
        let o = Options {
            seed: 7,
            ..Options::default()
        };
        assert_eq!(offsets(&o), offsets(&o));
        assert_eq!(offsets(&o).len(), 20);
        assert!(offsets(&o).iter().all(|&x| (-8188..8188).contains(&x)));
        let given = Options {
            offsets: Some(vec![5, -3]),
            ..Options::default()
        };
        assert_eq!(offsets(&given), vec![5, -3]);
    }

    #[test]
    fn cancel_stops_before_next_batch() {
        let mut decoded = 0;
        let result = decode_batches(
            &[(0, 0), (0, 1), (0, 2)],
            1,
            |done, _all| done == 0,
            |chunk| {
                decoded += 1;
                Ok(vec![Some(vec![7]); chunk.len()])
            },
        );
        result.unwrap_err();
        assert_eq!(decoded, 1);
    }

    #[test]
    fn cancel_before_first_batch_skips_decode() {
        let mut decoded = 0;
        let result = decode_batches(
            &[(0, 0)],
            1,
            |_, _| false,
            |_| {
                decoded += 1;
                Ok(vec![None])
            },
        );
        result.unwrap_err();
        assert_eq!(decoded, 0);
    }

    #[test]
    fn empty_jobs_skip_progress_and_decode() {
        let result = decode_batches(
            &[],
            1,
            |_, _| panic!("no progress without windows"),
            |_| panic!("no inference without windows"),
        );
        assert!(result.unwrap().is_empty());
    }
}
