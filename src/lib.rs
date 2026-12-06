//! Song timing from audio: Mapperatorinator's super timing generator in Rust, running the V32
//! model in burn.
//!
//! A port of the timing part of OliBomby/Mapperatorinator (MIT). The model hears 16.4 seconds
//! of audio at a time and writes beat, measure and timing point events for it. Super timing
//! makes many passes over the song, each with the audio shifted by a random offset so the
//! windows split it in different places, and fuses the events into one beat grid, which becomes
//! osu! timing points.
//!
//! [`Timer`] runs it on the graphics card or the CPU behind an API that names no burn type, so
//! nothing past this crate depends on burn.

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

#[expect(
    clippy::pub_use,
    clippy::useless_attribute,
    reason = "the facade hands on the port's sample rate, timing points, and WAV audio helpers"
)]
pub use crate::audio::SAMPLE_RATE;
use crate::audio::{WINDOW_MS, truncated_ms};
use crate::generate::{Conditions, Window};
use crate::model::Model;
use crate::super_timing::fuse;
use crate::timing::TimingBuilder;
#[expect(
    clippy::pub_use,
    clippy::useless_attribute,
    reason = "the facade hands on the port's sample rate, timing points, and WAV audio helpers"
)]
pub use crate::timing::TimingPoint;
use crate::tokenizer::{Event, Tokenizer};
#[expect(
    clippy::pub_use,
    clippy::useless_attribute,
    reason = "the facade hands on the port's sample rate, timing points, and WAV audio helpers"
)]
pub use crate::wav::{Mono, read_wav};

/// How super timing runs.
#[derive(Clone, Debug)]
pub(crate) struct Options {
    /// Passes over the song; upstream's `timer_iterations`.
    pub iterations: usize,
    /// How clearly one beat length must lead near a peak to set its tempo; higher values give
    /// fewer tempo changes. Upstream's `timer_bpm_threshold`.
    pub bpm_threshold: f64,
    /// Milliseconds a beat may be off the grid before a new timing point; `timing_leniency`.
    pub leniency: f64,
    /// Windows decoded at once.
    pub batch: usize,
    /// Windows encoded at once.
    pub encoder_batch: usize,
    /// Seed of the pass offsets.
    pub seed: u64,
    /// The pass offsets in milliseconds, instead of drawing them from `seed`.
    pub offsets: Option<Vec<i64>>,
    /// What the prompt tells the model about the beatmap.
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

/// Where the model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// The graphics card, through wgpu.
    Gpu,
    /// The CPU, through flex.
    Cpu,
}

/// Mapperatorinator's timing model and its tokenizer, ready to time songs.
pub struct Timer {
    /// The model, on `device`.
    model: Model,
    /// Where the model runs.
    device: Device,
    /// The tokenizer the model's GGUF file holds.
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
    /// The model and tokenizer in `gguf`, the model's file, loaded on `device`.
    ///
    /// # Errors
    ///
    /// When `gguf` is not the model's file.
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

    /// The timing points of `audio`, brought to the rate the model hears and divided by its peak
    /// here. `progress` reports decoded windows and returns false to cancel between batches.
    ///
    /// # Errors
    ///
    /// When the audio will not resample to the model's rate, the model fails, or the callback
    /// cancels the search.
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

/// `audio` as the model hears it: mono at [`SAMPLE_RATE`], divided by its peak so the loudest
/// sample sits at one. Silence is left alone, having no peak to divide by.
fn heard(audio: &Mono) -> Result<Vec<f32>> {
    let rate = u32::try_from(SAMPLE_RATE).context("the model's sample rate does not fit")?;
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

/// Whether wgpu finds a graphics card, rather than none or a software renderer that would be
/// slower than the CPU backend. Asking sets the device up, so ask once.
#[must_use]
pub fn graphics_card() -> bool {
    enable_kernel_cache();
    burn::tensor::Device::wgpu_options()
        .init_with_setup()
        .is_ok_and(|(_, setup)| setup.adapter.get_info().device_type != DeviceType::Cpu)
}

/// Decode batches until the host stops the search, never beginning another batch after cancel.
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
    fn bytes_that_are_not_the_model_s_file_are_refused() {
        Timer::load(b"not a gguf file", Device::Cpu).unwrap_err();
        Timer::load(&[], Device::Cpu).unwrap_err();
    }

    #[test]
    fn audio_the_model_hears_is_at_its_rate_and_divided_by_its_peak() {
        let rate = u32::try_from(SAMPLE_RATE).unwrap();
        let at = |hz: u32, samples: Vec<f32>| Mono::new(NonZeroU32::new(hz).unwrap(), samples);

        let loud = heard(&at(rate, vec![0.0, 0.25, -0.5, 0.125])).unwrap();
        let peak = loud.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        assert!(
            (peak - 1.0).abs() < 1e-6,
            "loudest sample sits at one: {peak}"
        );

        // Silence has no peak to divide by, so it must come back as silence rather than NaN.
        let quiet = heard(&at(rate, vec![0.0; 64])).unwrap();
        assert!(quiet.iter().all(|s| s.abs() < 1e-6), "silence stays silent");
        assert!(quiet.iter().all(|s| s.is_finite()), "no sample is NaN");

        // Audio at another rate is brought to the model's, so the caller never has to.
        let resampled = heard(&at(rate * 2, vec![0.0; 4096])).unwrap();
        assert!(
            resampled.len() < 4096,
            "halving the rate halves the samples: {}",
            resampled.len()
        );
    }

    #[test]
    fn offsets_repeat_for_a_seed_and_stay_within_half_a_window() {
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
    fn cancellation_stops_before_another_window_batch() {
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
    fn cancellation_before_first_window_does_no_inference() {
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
    fn no_windows_do_not_report_an_undefined_progress_fraction() {
        let result = decode_batches(
            &[],
            1,
            |_, _| panic!("no progress without windows"),
            |_| panic!("no inference without windows"),
        );
        assert!(result.unwrap().is_empty());
    }
}
