//! Timing events for windows of audio: each window's prompt, greedy decoding of a batch of
//! windows at once, and the events between the timing context's start and end tokens.
//!
//! Ported from OliBomby/Mapperatorinator (MIT), `osuT5/osuT5/inference/processor.py`
//! (`get_class_vector`, `get_prompt`, `generate_parallel`, `_decode`) and `logit_processors.py`
//! (`MonotonicTimeShiftLogitsProcessor`). Super timing decodes greedily, so the temperature and
//! top-k it also passes cannot change a token and are left out. Upstream's batched path decodes
//! each window on through the map context after the timing context ends; decoding is causal, so
//! stopping at the timing context's end token yields the same timing tokens, much sooner.

use anyhow::{Result, bail, ensure};
use burn::prelude::*;
use burn::tensor::TensorData;

use crate::audio::WINDOW;
use crate::model::Model;
use crate::tokenizer::{EOS, Event, SOS, TIME_SHIFT, Tokenizer, event_time};

/// Milliseconds a time shift token steps by.
pub(crate) const MS_PER_STEP: i64 = 10;

/// Decode steps queued on the device before one host readback checks whether every row finished.
// ponytail: fixed readback stride to cut GPU sync stalls 8x; at most 7 extra steps run past the
// last row's timing end token (ignored by `Row::push`). Tune or drop to 1 on CPU if needed.
const SYNC_STRIDE: usize = 8;

/// What the prompt tells the model about the beatmap the timing is for. Unknown values go in as
/// the tokenizer's unknown tokens, as upstream's CLI leaves them.
#[derive(Clone, Debug)]
pub(crate) struct Conditions {
    /// The osu! game mode: 0 standard, 1 taiko, 2 catch, 3 mania.
    pub(crate) gamemode: i32,
    /// Whether the beatmap is hitsounded.
    pub(crate) hitsounded: bool,
    /// The beatmap's circle size.
    pub(crate) circle_size: f64,
    /// The beatmap's base slider velocity.
    pub(crate) slider_multiplier: f64,
    /// Keys of a mania beatmap.
    pub(crate) keycount: i32,
}

impl Default for Conditions {
    /// Upstream's `compile_default_args`.
    fn default() -> Self {
        Self {
            gamemode: 0,
            hitsounded: true,
            circle_size: 4.0,
            slider_multiplier: 1.4,
            keycount: 4,
        }
    }
}

/// One window to decode.
pub(crate) struct Window<'a> {
    /// The window's samples.
    pub(crate) samples: &'a [f32],
    /// Where the window starts, in milliseconds.
    pub(crate) frame_time: i64,
    /// The song's length in milliseconds.
    pub(crate) song_length: f64,
}

/// The prompt of a window: conditioning tokens, the last scroll speed and the song position,
/// then the sequence start and the timing context's start.
pub(crate) fn prompt(
    t: &Tokenizer,
    c: &Conditions,
    frame_time: i64,
    song_length: f64,
) -> Result<Vec<u32>> {
    let mut p = vec![
        t.encode("gamemode", c.gamemode)?,
        t.diff_unk()?,
        t.mapper_unk()?,
        t.year_unk()?,
        t.encode("hitsounded", i32::from(c.hitsounded))?,
        t.encode_song_length(song_length)?,
    ];
    if matches!(c.gamemode, 0 | 2) {
        p.push(t.encode_global_sv(c.slider_multiplier)?);
        p.push(t.encode_cs(c.circle_size)?);
    }
    if c.gamemode == 3 {
        p.push(t.encode("keycount", c.keycount)?);
        p.push(t.hold_note_ratio_unk()?);
    }
    if matches!(c.gamemode, 1 | 3) {
        p.push(t.scroll_speed_ratio_unk()?);
    }
    p.push(t.descriptor_unk()?);
    p.push(t.encode("scroll_speed", 100)?);
    p.push(t.encode_song_position(ms_float(frame_time), song_length)?);
    p.push(SOS);
    p.push(t.context_sos("timing")?);
    Ok(p)
}

/// Monotonic greedy token picker on the model's device: masks time-shift tokens before each row's
/// last time shift since its last start token, picks the largest logit (first on ties), and
/// updates every row's floor without syncing to the host.
struct Sampler {
    /// `[1, vocab]`: token indices `0..vocab`.
    token_ids: Tensor<2, Int>,
    /// `[1, vocab]`: true for token indices `>= shifts.0`.
    shift_ge: Tensor<2, Bool>,
    /// `[1, num_sos]`: sequence and context start tokens that reset the monotonic floor.
    sos_tokens: Tensor<2, Int>,
    /// `[batch, 1]`: smallest shift token currently allowed per row (`shifts.0` when unset).
    floor: Tensor<2, Int>,
    /// First time-shift token and one past the last.
    shifts: (i64, i64),
}

impl Sampler {
    /// Sets up monotonic greedy decoding for `batch` rows over `vocab_size` logits on `device`.
    fn new(
        batch: usize,
        vocab_size: usize,
        shifts: (u32, u32),
        sos_tokens: &[u32],
        device: &Device,
    ) -> Result<Self> {
        let vocab_end = i64::try_from(vocab_size)?;
        let shifts = (i64::from(shifts.0), i64::from(shifts.1));
        let token_ids = Tensor::<1, Int>::arange(0..vocab_end, device).unsqueeze_dim::<2>(0);
        let shift_ge = token_ids.clone().greater_equal_elem(shifts.0);
        let sos: Vec<i64> = sos_tokens.iter().map(|&id| i64::from(id)).collect();
        let sos_tokens =
            Tensor::<2, Int>::from_data(TensorData::new(sos, [1, sos_tokens.len()]), device);
        let floor = Tensor::<2, Int>::full([batch, 1], shifts.0, device);
        Ok(Self {
            token_ids,
            shift_ge,
            sos_tokens,
            floor,
            shifts,
        })
    }

    /// Picks the next `[batch, 1]` token per row from `[batch, vocab]` `logits` and updates the
    /// per-row monotonic floor.
    fn pick(&mut self, logits: Tensor<2>) -> Tensor<2, Int> {
        let forbidden = self
            .token_ids
            .clone()
            .lower(self.floor.clone())
            .bool_and(self.shift_ge.clone());
        let next = logits.mask_fill(forbidden, f32::NEG_INFINITY).argmax(1);
        let is_shift = next
            .clone()
            .greater_equal_elem(self.shifts.0)
            .bool_and(next.clone().lower_elem(self.shifts.1));
        let is_sos = next.clone().equal(self.sos_tokens.clone()).any_dim(1);
        self.floor = self
            .floor
            .clone()
            .mask_fill(is_sos, self.shifts.0)
            .mask_where(is_shift, next.clone());
        next
    }
}

/// One batch row owns the fate of its token stream.
enum Row {
    /// Still collecting tokens written since this row's prompt.
    Running(Vec<u32>),
    /// Timing context closed; the tokens can be published.
    Complete(Vec<u32>),
    /// Sequence ended without a completed timing context.
    Aborted,
}

impl Row {
    /// Start a fresh row.
    const fn new() -> Self {
        Self::Running(Vec::new())
    }

    /// Whether this row has closed its timing context or aborted.
    const fn is_finished(&self) -> bool {
        !matches!(self, Self::Running(_))
    }

    /// Take one selected token, closing the row on its timing end or sequence end.
    fn push(&mut self, token: u32, timing_eos: u32) {
        let Self::Running(tokens) = self else {
            return;
        };
        tokens.push(token);
        if token == timing_eos {
            *self = Self::Complete(std::mem::take(tokens));
        } else if token == EOS {
            *self = Self::Aborted;
        }
    }

    /// Publish only a completed timing context, not a partial or aborted row.
    fn into_tokens(self) -> Option<Vec<u32>> {
        match self {
            Self::Complete(tokens) => Some(tokens),
            Self::Running(_) | Self::Aborted => None,
        }
    }
}

/// Minimum decoder batch size on GPU backends.
// ponytail: burn 0.23.0-pre.3's cubek-matmul FewRows (M <= 8) PlaneShuffleMatmulKernel hangs on
// wgpu/Vulkan (NVIDIA Xid 109) for M in 3..=8 and adds per-size autotune stalls; padding GPU
// batches avoids FewRows and reuses one set of tuned kernels. Drop once upstream fixes it.
const MIN_GPU_DECODE_BATCH: usize = 16;

/// Effective decoder batch size: unchanged on CPU, padded on GPU to avoid `FewRows` and tail
/// autotuning.
fn decode_batch_size(real_batch: usize, target_batch: usize, is_cpu: bool) -> usize {
    if is_cpu {
        real_batch
    } else {
        real_batch.max(target_batch.max(MIN_GPU_DECODE_BATCH))
    }
}

/// The tokens each window's decoding wrote after its prompt, through the timing context's end
/// token, or `None` when it stopped without one.
#[expect(
    clippy::indexing_slicing,
    reason = "a nonempty batch has one prompt per window"
)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "a prompt is a few dozen tokens"
)]
pub(crate) fn decode(
    model: &Model,
    t: &Tokenizer,
    c: &Conditions,
    windows: &[Window<'_>],
    target_batch: usize,
    encoder_batch: usize,
) -> Result<Vec<Option<Vec<u32>>>> {
    if windows.is_empty() {
        return Ok(Vec::new());
    }
    let real_batch = windows.len();
    let device = model.device();
    let is_cpu = *device == Device::flex();
    let batch = decode_batch_size(real_batch, target_batch, is_cpu);
    let timing_eos = t.context_eos("timing")?;
    let shifts = t.range(TIME_SHIFT)?;

    let enc_chunk_target = encoder_batch.max(1);
    let mut encoded = Vec::new();
    for chunk in windows.chunks(enc_chunk_target) {
        let real_chunk = chunk.len();
        let pad_chunk = if is_cpu || real_chunk >= enc_chunk_target {
            real_chunk
        } else {
            enc_chunk_target
        };
        let mut samples: Vec<f32> = Vec::with_capacity(pad_chunk * WINDOW);
        for w in chunk {
            samples.extend_from_slice(w.samples);
        }
        for _ in real_chunk..pad_chunk {
            samples.extend_from_slice(chunk[0].samples);
        }
        let samples = Tensor::<2>::from_data(TensorData::new(samples, [pad_chunk, WINDOW]), device);
        let out = model.encode(samples);
        encoded.push(if pad_chunk > real_chunk {
            out.narrow(0, 0, real_chunk)
        } else {
            out
        });
    }
    let mut encoded = Tensor::cat(encoded, 0);

    let mut prompts = windows
        .iter()
        .map(|w| prompt(t, c, w.frame_time, w.song_length))
        .collect::<Result<Vec<_>>>()?;
    let len = prompts[0].len();
    if prompts.iter().any(|p| p.len() != len) {
        bail!("prompts of one batch differ in length");
    }
    if batch > real_batch {
        let pad = batch - real_batch;
        let extra = encoded.clone().narrow(0, 0, 1).repeat_dim(0, pad);
        encoded = Tensor::cat(vec![encoded, extra], 0);
        prompts.resize(batch, prompts[0].clone());
    }
    let flat: Vec<u32> = prompts.concat();
    let max_new = model.max_target_positions.saturating_sub(len);
    let capacity = (len + 256).next_multiple_of(32);

    let (mut logits, mut cache) = model.prefill(encoded, &flat, batch, capacity);
    let mut sampler = Sampler::new(batch, model.vocab_size, shifts, &t.sos_tokens(), device)?;
    let mut rows: Vec<Row> = std::iter::repeat_with(Row::new).take(batch).collect();
    let mut pending: Vec<Tensor<2, Int>> = Vec::with_capacity(SYNC_STRIDE);

    for step in 0..max_new {
        let next = sampler.pick(logits);
        pending.push(next.clone());
        let is_last = step + 1 == max_new;
        if pending.len() == SYNC_STRIDE || is_last {
            let steps = pending.len();
            let batch_tokens: Vec<u32> = Tensor::cat(std::mem::take(&mut pending), 1)
                .try_into_vec_as::<u32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let expected = batch
                .checked_mul(steps)
                .ok_or_else(|| anyhow::anyhow!("decoder batch shape overflow"))?;
            ensure!(
                batch_tokens.len() == expected,
                "decoder tokens do not match the batch shape"
            );
            for (row, row_tokens) in rows.iter_mut().zip(batch_tokens.chunks_exact(steps)) {
                for &token in row_tokens {
                    row.push(token, timing_eos);
                }
            }
            if rows.iter().take(real_batch).all(Row::is_finished) || is_last {
                break;
            }
        }
        logits = model.step(&mut cache, next);
    }
    rows.truncate(real_batch);
    Ok(rows.into_iter().map(Row::into_tokens).collect())
}

/// The events of a window's timing tokens, time shifts made absolute: a step's time plus half a
/// step, as upstream de-biases the truncation of times to steps.
pub(crate) fn events(t: &Tokenizer, tokens: &[u32], frame_time: i64) -> Vec<Event> {
    let mut events = Vec::new();
    for &token in tokens {
        if token == EOS {
            break;
        }
        let Some(mut event) = t.decode(token) else {
            continue;
        };
        if event.kind == TIME_SHIFT {
            let half_step = if event.value >= 0 {
                MS_PER_STEP.div_euclid(2)
            } else {
                0
            };
            let time = frame_time
                .saturating_add(i64::from(event.value).saturating_mul(MS_PER_STEP))
                .saturating_add(half_step);
            event.value = event_time(time);
        }
        events.push(event);
    }
    events
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "window start times in milliseconds are far below 2^52, where f64 is exact"
)]
/// A time in milliseconds as a float.
const fn ms_float(ms: i64) -> f64 {
    ms as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick_one(sampler: &mut Sampler, logits: &[&[f32]], device: &Device) -> Vec<u32> {
        let flat: Vec<f32> = logits.iter().flat_map(|row| row.iter().copied()).collect();
        let tensor = Tensor::<2>::from_data(
            TensorData::new(flat, [logits.len(), logits[0].len()]),
            device,
        );
        sampler.pick(tensor).try_into_vec_as::<u32>().unwrap()
    }

    #[test]
    fn a_time_shift_before_the_last_is_never_picked_and_sos_resets_the_floor() {
        let device = Device::flex();
        // Tokens 2..6 are time shifts; token 1 is SOS and token 0 is another non-shift token.
        let mut sampler = Sampler::new(2, 6, (2, 6), &[SOS], &device).unwrap();
        // Row 0 picks shift 4; row 1 picks non-shift 0 (floor stays unset).
        assert_eq!(
            pick_one(
                &mut sampler,
                &[
                    &[0.0, 0.0, 0.0, 0.0, 9.0, 0.0],
                    &[9.0, 0.0, 1.0, 0.0, 0.0, 0.0]
                ],
                &device,
            ),
            vec![4, 0]
        );
        // Row 0 forbids shifts 2 and 3, so it picks 4; row 1 still allows shift 2.
        assert_eq!(
            pick_one(
                &mut sampler,
                &[
                    &[0.0, 0.0, 9.0, 8.0, 1.0, 0.0],
                    &[0.0, 0.0, 9.0, 8.0, 1.0, 0.0]
                ],
                &device,
            ),
            vec![4, 2]
        );
        // SOS resets row 0's floor so shift 2 is allowed again on the next step.
        assert_eq!(
            pick_one(
                &mut sampler,
                &[
                    &[0.0, 9.0, 0.0, 0.0, 0.0, 0.0],
                    &[0.0, 0.0, 0.0, 9.0, 0.0, 0.0]
                ],
                &device,
            ),
            vec![SOS, 3]
        );
        assert_eq!(
            pick_one(
                &mut sampler,
                &[
                    &[0.0, 0.0, 9.0, 0.0, 1.0, 0.0],
                    &[0.0, 0.0, 9.0, 1.0, 0.0, 0.0]
                ],
                &device,
            ),
            vec![2, 3]
        );
    }

    #[test]
    fn gpu_decode_batch_size_pads_small_batches_and_cpu_does_not() {
        for real in 1..=16 {
            assert_eq!(decode_batch_size(real, 16, true), real);
            assert_eq!(decode_batch_size(real, 16, false), MIN_GPU_DECODE_BATCH);
        }
        assert_eq!(decode_batch_size(3, 4, false), MIN_GPU_DECODE_BATCH);
        assert_eq!(decode_batch_size(20, 16, false), 20);
        assert_eq!(decode_batch_size(8, 32, false), 32);
    }

    #[test]
    fn padded_sampler_rows_do_not_affect_real_rows() {
        let device = Device::flex();
        let real_batch = 2;
        let padded_batch = 4;
        let mut sampler = Sampler::new(padded_batch, 6, (2, 6), &[SOS], &device).unwrap();
        let step1 = pick_one(
            &mut sampler,
            &[
                &[0.0, 0.0, 0.0, 0.0, 9.0, 0.0],
                &[0.0, 0.0, 9.0, 0.0, 0.0, 0.0],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 9.0],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 9.0],
            ],
            &device,
        );
        assert_eq!(&step1[..real_batch], &[4, 2]);
        let step2 = pick_one(
            &mut sampler,
            &[
                &[0.0, 0.0, 9.0, 8.0, 1.0, 0.0],
                &[0.0, 0.0, 0.0, 9.0, 1.0, 0.0],
                &[0.0, 0.0, 9.0, 0.0, 0.0, 1.0],
                &[0.0, 0.0, 9.0, 0.0, 0.0, 1.0],
            ],
            &device,
        );
        assert_eq!(&step2[..real_batch], &[4, 3]);
    }

    #[test]
    fn ties_go_to_the_first_token() {
        let device = Device::flex();
        let mut sampler = Sampler::new(1, 3, (0, 0), &[SOS], &device).unwrap();
        assert_eq!(
            pick_one(&mut sampler, &[&[1.0, 3.0, 3.0]], &device),
            vec![1]
        );
    }

    #[test]
    fn timing_eos_completes_the_row_and_later_tokens_are_ignored() {
        let mut row = Row::new();
        row.push(12, 21);
        row.push(21, 21);
        assert!(row.is_finished());
        row.push(EOS, 21);
        assert_eq!(row.into_tokens(), Some(vec![12, 21]));
        let mut priority = Row::new();
        priority.push(EOS, EOS);
        assert_eq!(priority.into_tokens(), Some(vec![EOS]));
    }

    #[test]
    fn eos_discards_partial_output() {
        let mut row = Row::new();
        row.push(13, 21);
        row.push(EOS, 21);
        assert!(row.is_finished());
        row.push(21, 21);
        assert_eq!(row.into_tokens(), None);
        assert_eq!(Row::new().into_tokens(), None);
    }

    #[test]
    fn times_are_absolute_and_centred_on_their_step() {
        let t = Tokenizer::from_json(
            r#"{"offset": 9, "context_sos": {"timing": 3}, "context_eos": {"timing": 4},
            "event_ranges": [{"type": "t", "min_value": 0, "max_value": 1637}, {"type": "beat", "min_value": 0, "max_value": 0}],
            "input_event_ranges": [], "num_diff_classes": 24, "num_mapper_classes": 7605, "num_descriptor_classes": 146, "num_cs_classes": 21}"#,
        )
        .unwrap();
        let tokens = [9 + 12, 1647, 3, 9 + 50, 1647, EOS, 9 + 60];
        assert_eq!(
            events(&t, &tokens, 1000),
            vec![
                Event::new("t", 1125),
                Event::new("beat", 0),
                Event::new("t", 1505),
                Event::new("beat", 0)
            ]
        );
    }
}
