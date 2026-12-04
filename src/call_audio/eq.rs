//! A small tone control for the microphone: a high-pass to cut rumble, then three peaking
//! bands (low / mid / high). The native counterpart of what the browser's WebRTC capture gets
//! for free, so a call can be shaped the same way the voice chat in a browser is.
//!
//! Runs at the engine's 16 kHz mono rate, after the echo canceller and the AGC/gate, before
//! the samples are packed into a frame. The control is a set of module-level atomics
//! ([`CONTROL`]) rather than a value plumbed through the audio threads: the app places one call
//! at a time, so one shared control is honest, and atomics keep the hot path lock-free.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

/// Sample rate the engine runs at.
const FS: f32 = 16_000.0;
/// Centre frequency (Hz) and Q of the three peaking bands.
const LOW_HZ: f32 = 250.0;
const MID_HZ: f32 = 1_000.0;
const HIGH_HZ: f32 = 4_000.0;
const BAND_Q: f32 = 1.0;
/// High-pass corner (Hz): below this, rumble and handling noise are removed.
const HP_HZ: f32 = 90.0;
const HP_Q: f32 = 0.707;

/// The presets, as per-band gain in dB, in the UI's order: flat, voice, bass, clarity, noise.
pub const PRESETS: [&str; 5] = ["flat", "voice", "bass", "clarity", "noise"];
/// Per-band gains (dB) for each preset, in [`PRESETS`] order. Public so the UI can mark the
/// preset whose curve the faders currently match.
pub const PRESET_GAINS: [[f32; 3]; 5] = [
    [0.0, 0.0, 0.0],   // flat
    [-2.0, 3.0, 2.0],  // voice
    [4.0, 0.0, -1.0],  // bass
    [-1.0, 0.0, 4.0],  // clarity
    [-3.0, 2.0, 2.0],  // noise
];

/// Shared, lock-free control the UI writes and the audio thread reads. Gains are stored as
/// deci-dB (tenths of a dB) so they are whole numbers; `i32::MIN` marks "custom / no preset".
pub struct EqControl {
    low: AtomicI32,
    mid: AtomicI32,
    high: AtomicI32,
    bypass: AtomicBool,
    highpass: AtomicBool,
}

impl EqControl {
    /// A flat, enabled, high-pass-off control. Usable in a `static` because every field is const.
    pub const fn new() -> Self {
        Self {
            low: AtomicI32::new(0),
            mid: AtomicI32::new(0),
            high: AtomicI32::new(0),
            bypass: AtomicBool::new(false),
            highpass: AtomicBool::new(false),
        }
    }

    /// Selects a preset by index into [`PRESETS`], setting the three band gains. Out-of-range is
    /// ignored so a stale UI index cannot blank the EQ.
    pub fn set_preset(&self, index: usize) {
        if let Some(g) = PRESET_GAINS.get(index) {
            self.set_gains(g[0], g[1], g[2]);
        }
    }

    /// Sets the three band gains directly (used when a fader moves to a custom curve).
    pub fn set_gains(&self, low_db: f32, mid_db: f32, high_db: f32) {
        self.low.store((low_db * 10.0) as i32, Ordering::Relaxed);
        self.mid.store((mid_db * 10.0) as i32, Ordering::Relaxed);
        self.high.store((high_db * 10.0) as i32, Ordering::Relaxed);
    }

    pub fn set_bypass(&self, on: bool) {
        self.bypass.store(on, Ordering::Relaxed);
    }
    pub fn set_highpass(&self, on: bool) {
        self.highpass.store(on, Ordering::Relaxed);
    }
    pub fn bypass(&self) -> bool {
        self.bypass.load(Ordering::Relaxed)
    }
    pub fn highpass(&self) -> bool {
        self.highpass.load(Ordering::Relaxed)
    }
    pub fn gains_db(&self) -> [f32; 3] {
        [
            self.low.load(Ordering::Relaxed) as f32 / 10.0,
            self.mid.load(Ordering::Relaxed) as f32 / 10.0,
            self.high.load(Ordering::Relaxed) as f32 / 10.0,
        ]
    }
}

/// The one process-wide control. One call at a time, so this is the live EQ state.
pub static CONTROL: EqControl = EqControl::new();

/// A second-order (biquad) section, Direct Form I, coefficients normalised by `a0`.
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    fn new() -> Self {
        // Bypass (identity) until configured.
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }

    /// Sets a peaking-EQ section (RBJ cookbook) for `gain_db` at `hz`.
    fn set_peaking(&mut self, hz: f32, gain_db: f32, q: f32) {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * hz / FS;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * c;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * c;
        let a2 = 1.0 - alpha / a;
        self.set(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    /// Sets a high-pass section (RBJ cookbook) at `hz`.
    fn set_highpass(&mut self, hz: f32, q: f32) {
        let w0 = 2.0 * std::f32::consts::PI * hz / FS;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let b0 = (1.0 + c) / 2.0;
        let b1 = -(1.0 + c);
        let b2 = (1.0 + c) / 2.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * c;
        let a2 = 1.0 - alpha;
        self.set(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    fn set(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The live EQ: a high-pass plus three peaking bands, reconfigured only when the control changes.
pub struct Eq {
    hp: Biquad,
    low: Biquad,
    mid: Biquad,
    high: Biquad,
    /// Last applied control, as (low, mid, high deci-dB, highpass) — `None` forces a first setup.
    applied: Option<(i32, i32, i32, bool)>,
}

impl Eq {
    pub fn new() -> Self {
        Self {
            hp: Biquad::new(),
            low: Biquad::new(),
            mid: Biquad::new(),
            high: Biquad::new(),
            applied: None,
        }
    }

    /// Applies the EQ to one frame in place, reading the shared [`CONTROL`].
    pub fn process(&mut self, frame: &mut [f32], control: &EqControl) {
        if control.bypass() {
            return;
        }
        let gains = control.gains_db();
        let hp = control.highpass();
        let key = (
            control.low.load(Ordering::Relaxed),
            control.mid.load(Ordering::Relaxed),
            control.high.load(Ordering::Relaxed),
            hp,
        );
        if self.applied != Some(key) {
            self.low.set_peaking(LOW_HZ, gains[0], BAND_Q);
            self.mid.set_peaking(MID_HZ, gains[1], BAND_Q);
            self.high.set_peaking(HIGH_HZ, gains[2], BAND_Q);
            self.hp.set_highpass(HP_HZ, HP_Q);
            self.applied = Some(key);
        }
        for sample in frame.iter_mut() {
            let mut y = *sample;
            if hp {
                y = self.hp.process(y);
            }
            y = self.low.process(y);
            y = self.mid.process(y);
            y = self.high.process(y);
            // The high-pass and bands can overshoot; keep the engine's i16 conversion in range.
            *sample = y.clamp(-1.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_preset_leaves_a_frame_unchanged() {
        let control = EqControl::new();
        control.set_preset(0); // flat, high-pass off for this check
        control.set_highpass(false);
        let mut eq = Eq::new();
        let input: Vec<f32> = (0..960).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        let mut frame = input.clone();
        eq.process(&mut frame, &control);
        // A flat EQ is (near) identity; allow float tolerance.
        for (a, b) in frame.iter().zip(input.iter()) {
            assert!((a - b).abs() < 1e-4, "flat changed a sample: {a} vs {b}");
        }
    }

    #[test]
    fn bass_preset_raises_a_low_tone() {
        let control = EqControl::new();
        control.set_preset(2); // bass
        control.set_highpass(false);
        let mut eq = Eq::new();
        // 150 Hz tone, well inside the low band.
        let input: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 150.0 * std::f32::consts::TAU / FS).sin() * 0.2)
            .collect();
        let mut frame = input.clone();
        eq.process(&mut frame, &control);
        let peak = |v: &[f32]| v.iter().fold(0.0f32, |p, s| p.max(s.abs()));
        assert!(peak(&frame) > peak(&input), "bass did not raise the low tone");
    }

    #[test]
    fn highpass_attenuates_a_low_tone() {
        let control = EqControl::new();
        control.set_preset(0); // flat bands
        control.set_highpass(true);
        let mut eq = Eq::new();
        // 60 Hz tone, below the 90 Hz corner.
        let input: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 60.0 * std::f32::consts::TAU / FS).sin() * 0.3)
            .collect();
        let mut frame = input.clone();
        eq.process(&mut frame, &control);
        let peak = |v: &[f32]| v.iter().fold(0.0f32, |p, s| p.max(s.abs()));
        assert!(peak(&frame) < peak(&input), "high-pass did not cut the low tone");
    }

    #[test]
    fn bypass_leaves_the_frame_untouched() {
        let control = EqControl::new();
        control.set_preset(2);
        control.set_bypass(true);
        let mut eq = Eq::new();
        let input: Vec<f32> = (0..960).map(|i| (i as f32 * 0.2).sin() * 0.4).collect();
        let mut frame = input.clone();
        eq.process(&mut frame, &control);
        assert_eq!(frame, input, "bypass altered the frame");
    }

    #[test]
    fn output_never_exceeds_full_scale() {
        let control = EqControl::new();
        control.set_preset(2); // bass +4 dB low
        control.set_highpass(true);
        let mut eq = Eq::new();
        let input: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 250.0 * std::f32::consts::TAU / FS).sin() * 0.9)
            .collect();
        let mut frame = input;
        eq.process(&mut frame, &control);
        assert!(frame.iter().all(|s| s.abs() <= 1.0), "EQ exceeded full scale");
    }
}