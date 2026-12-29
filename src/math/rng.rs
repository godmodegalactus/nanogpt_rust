//! Deterministic pure-Rust PRNG (`Xoshiro256++` seeded via `SplitMix64`).
//!
//! Provides uniform, normal (Box-Muller), bounded integer, and multinomial sampling
//! with reproducible parallel seed derivation.

/// Stateless 64-bit SplitMix64 mixing function (ideal for seeding and per-chunk counters).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derives an independent deterministic seed from `(base_seed, stream_idx)` for parallel kernels.
#[inline]
pub fn derive_seed(base_seed: u64, stream_idx: u64) -> u64 {
    splitmix64(base_seed ^ splitmix64(stream_idx.wrapping_add(0xD1B5_4A32_D192_ED03)))
}

/// Deterministic PRNG based on `Xoshiro256++`.
#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f32>,
}

impl Rng {
    /// Seeds the generator from a single `u64` using `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut z = seed;
        let mut state = [0u64; 4];
        for s in &mut state {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *s = x ^ (x >> 31);
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Generates the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)` with 24 bits of mantissa precision.
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }

    /// Unbiased uniform integer in `[0, upper)`. Panics if `upper == 0`.
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "gen_range_usize upper bound must be > 0");
        let n = upper as u64;
        if n == 1 {
            return 0;
        }
        // Rejection sampling to avoid modulo bias
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % n) as usize;
            }
        }
    }

    /// Samples from $\mathcal{N}(\text{mean}, \text{std}^2)$ via Box-Muller transform.
    #[inline]
    pub fn next_normal_f32(&mut self, mean: f32, std: f32) -> f32 {
        if let Some(z) = self.spare_normal.take() {
            return mean + std * z;
        }
        let u1 = self.next_f32_unit().max(1e-7);
        let u2 = self.next_f32_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare_normal = Some(z1);
        mean + std * z0
    }

    /// Draws a categorical index from a normalized probability distribution `probs`.
    pub fn sample_multinomial(&mut self, probs: &[f32]) -> usize {
        assert!(!probs.is_empty(), "Cannot sample from empty distribution");
        let r = self.next_f32_unit();
        let mut cdf = 0.0f32;
        let mut last_nonzero = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = i;
            }
            cdf += p;
            if r < cdf {
                return i;
            }
        }
        last_nonzero
    }
}
