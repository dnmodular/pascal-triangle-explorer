//! The number-theory engine behind the Riemann features (ZETA WAVE, the RH fences,
//! GRH RESIDUE), shared by the live view, the exports and the tests.
//!
//! One segmented sieve, grown on demand up to [`COMPUTE_CAP`], gives the primes, the
//! Möbius function, the divisor sums and the Robin records in a single pass per
//! segment. On top of it: π, θ, ψ, ψ₀, M (Mertens), σ, φ, li, the first 100 zeta
//! zeros and Riemann's explicit formula for ψ.
//!
//! The bounds the fences compare against are the classical ones that hold **under the
//! Riemann hypothesis** (Schoenfeld 1976, Robin 1984); all three are also known to
//! hold numerically far past this range (π − li and Robin to well beyond 10¹⁰,
//! |M(n)| < √n to 10¹⁶), so a reading over 100% here is a bug, not mathematics.
//! The Mertens bound is *not* a consequence of RH (Odlyzko and te Riele disproved
//! |M(n)| < √n in 1985; RH only gives M(n) = O(n^(1/2+ε))).

use std::sync::{Mutex, MutexGuard, OnceLock};

/// Largest n the tables reach (primes, μ, M, σ records).
pub const COMPUTE_CAP: u32 = 10_000_000;
/// Rows of the sieve built per step: the tables grow a segment at a time, as far as
/// the largest n asked for so far.
const SEGMENT: u32 = 1 << 18;
/// M(n) is kept at every multiple of this; in between it is summed from μ.
const MERTENS_STRIDE: u32 = 1024;
/// Euler–Mascheroni γ.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// Robin's constant e^γ.
pub const E_GAMMA: f64 = 1.781_072_417_990_198;
/// Schoenfeld's fence |π(n) − li(n)| < √n·ln n/(8π) holds from here on (under RH).
pub const SCHOENFELD_FROM: u32 = 2657;
/// Robin's inequality σ(n) < e^γ·n·ln ln n holds past this n (⟺ RH).
pub const ROBIN_FROM: u32 = 5040;

/// The imaginary parts γ of the first 100 nontrivial zeros ½ + iγ of ζ(s), from mpmath
/// (`zetazero`, 25 digits, each checked to be a zero of the Riemann–Siegel Z function).
pub const ZETA_ZEROS: [f64; 100] = [
    14.1347251417347, 21.0220396387716, 25.0108575801457, 30.4248761258595, 32.9350615877392,
    37.5861781588257, 40.9187190121475, 43.327073280915, 48.0051508811672, 49.7738324776723,
    52.9703214777145, 56.4462476970634, 59.3470440026024, 60.8317785246098, 65.1125440480816,
    67.0798105294942, 69.546401711174, 72.0671576744819, 75.7046906990839, 77.1448400688748,
    79.3373750202494, 82.910380854086, 84.7354929805171, 87.4252746131252, 88.8091112076345,
    92.4918992705585, 94.6513440405199, 95.8706342282453, 98.8311942181937, 101.317851005731,
    103.725538040478, 105.446623052326, 107.168611184276, 111.02953554317, 111.874659176993,
    114.320220915453, 116.226680320858, 118.790782865976, 121.370125002421, 122.946829293553,
    124.256818554346, 127.516683879596, 129.578704199956, 131.087688530933, 133.497737202998,
    134.756509753374, 138.116042054533, 139.736208952121, 141.123707404021, 143.111845807621,
    146.000982486766, 147.42276534256, 150.053520420785, 150.925257612241, 153.024693811199,
    156.112909294238, 157.597591817594, 158.849988171421, 161.188964137596, 163.030709687182,
    165.5370691879, 167.184439978175, 169.094515415569, 169.911976479412, 173.411536519592,
    174.754191523366, 176.44143429771, 178.3774077761, 179.916484020257, 182.207078484366,
    184.874467848387, 185.598783677707, 187.228922583502, 189.416158656017, 192.026656360714,
    193.079726603846, 195.265396679529, 196.876481840958, 198.015309676252, 201.264751943704,
    202.493594514141, 204.189671803105, 205.394697202163, 207.906258887806, 209.576509716856,
    211.690862595365, 213.347919359713, 214.547044783491, 216.169538508264, 219.067596349021,
    220.714918839314, 221.430705554693, 224.007000254604, 224.983324669582, 227.421444279679,
    229.337413305525, 231.250188700499, 231.98723525318, 233.693404178908, 236.524229665816,
];

/// The sieve's tables, covering 1..=limit.
pub struct Engine {
    limit: u32,
    /// The primes ≤ √COMPUTE_CAP, which sieve every segment.
    base: Vec<u32>,
    primes: Vec<u32>,
    /// theta[i] = ln p₀ + … + ln pᵢ.
    theta: Vec<f64>,
    /// μ(n), index n (index 0 unused).
    mu: Vec<i8>,
    /// M(c·MERTENS_STRIDE).
    mertens_cp: Vec<i32>,
    mertens_run: i32,
    /// The n > ROBIN_FROM whose σ(n)/(n·ln ln n) beats every earlier one past ROBIN_FROM,
    /// with that ratio.
    robin_records: Vec<(u32, f64)>,
}

impl Engine {
    fn new() -> Engine {
        let r = (COMPUTE_CAP as f64).sqrt() as usize + 2;
        let mut comp = vec![false; r + 1];
        let mut base = Vec::new();
        for i in 2..=r {
            if !comp[i] {
                base.push(i as u32);
                let mut j = i * i;
                while j <= r {
                    comp[j] = true;
                    j += i;
                }
            }
        }
        Engine { limit: 0, base, primes: Vec::new(), theta: Vec::new(), mu: vec![0], mertens_cp: vec![0], mertens_run: 0, robin_records: Vec::new() }
    }

    /// How far the tables reach.
    pub fn limit(&self) -> u32 {
        self.limit
    }

    /// Grow the tables to cover n (a segment at a time, at most COMPUTE_CAP). False when
    /// n is past the cap.
    pub fn ensure(&mut self, n: u32) -> bool {
        while self.limit < n.min(COMPUTE_CAP) {
            self.extend();
        }
        n <= COMPUTE_CAP
    }

    /// One more segment: μ and σ by the base primes, the leftover factor (above √hi)
    /// being one more prime.
    fn extend(&mut self) {
        let lo = self.limit + 1;
        let hi = (self.limit + SEGMENT).min(COMPUTE_CAP);
        let len = (hi - lo + 1) as usize;
        let mut rem: Vec<u32> = (lo..=hi).collect();
        let mut mu = vec![1i8; len];
        let mut sigma = vec![1u64; len];
        for &p in &self.base {
            if (p as u64) * (p as u64) > hi as u64 {
                break;
            }
            let first = lo.div_ceil(p) * p;
            let mut n = first;
            while n <= hi {
                let i = (n - lo) as usize;
                let (mut e, mut pk) = (0u32, 1u64);
                while rem[i].is_multiple_of(p) {
                    rem[i] /= p;
                    e += 1;
                    pk *= p as u64;
                }
                mu[i] = if e >= 2 { 0 } else { -mu[i] };
                sigma[i] *= (pk * p as u64 - 1) / (p as u64 - 1);
                n += p;
            }
        }
        for i in 0..len {
            let n = lo + i as u32;
            if rem[i] > 1 {
                mu[i] = -mu[i];
                sigma[i] *= rem[i] as u64 + 1;
            }
            if n == 1 {
                mu[i] = 1;
            }
            // (σ(n) = n + 1 exactly for a prime)
            if n > 1 && sigma[i] == n as u64 + 1 {
                self.primes.push(n);
                let prev = self.theta.last().copied().unwrap_or(0.0);
                self.theta.push(prev + (n as f64).ln());
            }
            self.mu.push(mu[i]);
            self.mertens_run += mu[i] as i32;
            if n.is_multiple_of(MERTENS_STRIDE) {
                self.mertens_cp.push(self.mertens_run);
            }
            if n > ROBIN_FROM {
                let ratio = sigma[i] as f64 / (n as f64 * (n as f64).ln().ln());
                if self.robin_records.last().is_none_or(|&(_, best)| ratio > best) {
                    self.robin_records.push((n, ratio));
                }
            }
        }
        self.limit = hi;
    }

    /// π(n), the primes ≤ n (None past the cap).
    pub fn pi(&mut self, n: u32) -> Option<u32> {
        self.ensure(n).then(|| self.primes.partition_point(|&p| p <= n) as u32)
    }

    /// The primes ≤ n, ascending (as far as the cap).
    pub fn primes_upto(&mut self, n: u32) -> &[u32] {
        self.ensure(n);
        let k = self.primes.partition_point(|&p| p <= n);
        &self.primes[..k]
    }

    /// θ(n) = Σ ln p over the primes p ≤ n.
    pub fn theta(&mut self, n: u32) -> Option<f64> {
        let k = self.pi(n)? as usize;
        Some(if k == 0 { 0.0 } else { self.theta[k - 1] })
    }

    /// ψ(n) = Σ Λ(k) for k ≤ n = θ(n) + θ(n^½) + θ(n^⅓) + …
    pub fn psi(&mut self, n: u32) -> Option<f64> {
        let mut s = self.theta(n)?;
        let mut k = 2;
        loop {
            let r = iroot(n, k);
            if r < 2 {
                break;
            }
            s += self.theta(r)?;
            k += 1;
        }
        Some(s)
    }

    /// ψ₀(n) = ψ(n) − ½Λ(n): the staircase at the midpoint of its jumps, which is what
    /// the explicit formula converges to at a prime power.
    pub fn psi0(&mut self, n: u32) -> Option<f64> {
        Some(self.psi(n)? - 0.5 * von_mangoldt(n))
    }

    /// μ(n).
    pub fn mobius(&mut self, n: u32) -> Option<i8> {
        self.ensure(n).then(|| self.mu[n as usize])
    }

    /// M(n) = μ(1) + … + μ(n).
    pub fn mertens(&mut self, n: u32) -> Option<i32> {
        if !self.ensure(n) {
            return None;
        }
        let c = n / MERTENS_STRIDE;
        let from = c * MERTENS_STRIDE;
        Some(self.mertens_cp[c as usize] + self.mu[(from + 1) as usize..=n as usize].iter().map(|&x| x as i32).sum::<i32>())
    }

    /// The Robin records up to n: the n' ≤ n (past ROBIN_FROM) whose ratio
    /// σ(n')/(n'·ln ln n') beats every earlier one, with that ratio.
    pub fn robin_records(&mut self, n: u32) -> &[(u32, f64)] {
        self.ensure(n);
        let k = self.robin_records.partition_point(|&(r, _)| r <= n);
        &self.robin_records[..k]
    }
}

/// The shared engine. The tables only grow; a lock is held for each query.
pub fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE.get_or_init(|| Mutex::new(Engine::new())).lock().unwrap_or_else(|e| e.into_inner())
}

/// ⌊n^(1/k)⌋, exactly.
pub fn iroot(n: u32, k: u32) -> u32 {
    if k == 1 || n < 2 {
        return n;
    }
    let mut r = (n as f64).powf(1.0 / k as f64).round() as u64;
    let pow = |b: u64| (0..k).try_fold(1u64, |a, _| a.checked_mul(b).filter(|&v| v <= u32::MAX as u64 + 1));
    while r > 0 && pow(r).is_none_or(|v| v > n as u64) {
        r -= 1;
    }
    while pow(r + 1).is_some_and(|v| v <= n as u64) {
        r += 1;
    }
    r as u32
}

/// Λ(n): ln p when n is a power of the prime p, else 0.
pub fn von_mangoldt(n: u32) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let p = smallest_factor(n);
    let mut m = n;
    while m.is_multiple_of(p) {
        m /= p;
    }
    if m == 1 { (p as f64).ln() } else { 0.0 }
}

fn smallest_factor(n: u32) -> u32 {
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut d = 3u32;
    while (d as u64) * (d as u64) <= n as u64 {
        if n.is_multiple_of(d) {
            return d;
        }
        d += 2;
    }
    n
}

/// The prime factorization of n as (p, e), by trial division.
pub fn factor(mut n: u64) -> Vec<(u64, u32)> {
    let mut out = Vec::new();
    let mut d = 2u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            let mut e = 0;
            while n.is_multiple_of(d) {
                n /= d;
                e += 1;
            }
            out.push((d, e));
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        out.push((n, 1));
    }
    out
}

/// σ(n), the sum of the divisors of n.
pub fn sigma(n: u64) -> u64 {
    factor(n).iter().map(|&(p, e)| (p.pow(e + 1) - 1) / (p - 1)).product()
}

/// φ(n), Euler's totient.
pub fn phi(n: u64) -> u64 {
    factor(n).iter().fold(n, |acc, &(p, _)| acc / p * (p - 1))
}

/// li(x) = PV ∫₀ˣ dt/ln t (so li(2) ≈ 1.045), by Ramanujan's series
/// γ + ln ln x + Σ (ln x)ᵏ/(k·k!), exact to f64 for x > 1; checked against a numerical
/// integral in the tests. 0 for x ≤ 1 (−∞ at 1).
pub fn li(x: f64) -> f64 {
    if x <= 1.0 {
        return 0.0;
    }
    let l = x.ln();
    let (mut sum, mut term) = (0.0f64, 1.0f64);
    for k in 1..400 {
        term *= l / k as f64;
        let add = term / k as f64;
        sum += add;
        if add < 1e-17 * sum {
            break;
        }
    }
    EULER_GAMMA + l.ln() + sum
}

/// The term the zero ½ ± iγ pair puts in Riemann's explicit formula for ψ(x):
/// 2√x·(½cos(γ ln x) + γ sin(γ ln x))/(¼ + γ²) = x^ρ/ρ + x^ρ̄/ρ̄, which ψ subtracts.
pub fn zero_term(x: f64, gamma: f64) -> f64 {
    let a = gamma * x.ln();
    2.0 * x.sqrt() * (0.5 * a.cos() + gamma * a.sin()) / (0.25 + gamma * gamma)
}

/// Riemann's explicit formula for ψ(x) truncated to the first k zeros:
/// x − Σ (x^ρ/ρ + x^ρ̄/ρ̄) − ln 2π − ½ ln(1 − x⁻²), for x > 1.
pub fn explicit_psi(x: f64, k: usize) -> f64 {
    let zeros: f64 = ZETA_ZEROS[..k.min(ZETA_ZEROS.len())].iter().map(|&g| zero_term(x, g)).sum();
    x - zeros - (2.0 * std::f64::consts::PI).ln() - 0.5 * (1.0 - 1.0 / (x * x)).ln()
}

/// The RH fences at n, each as its value over its bound (|·| < 1 inside the fence).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fences {
    pub n: u32,
    /// (π(n) − li(n)) / (√n·ln n/(8π)): Schoenfeld's bound under RH, for n ≥ 2657.
    pub prime: Option<f64>,
    pub pi: Option<u32>,
    pub li: f64,
    /// M(n)/√n for n ≥ 2 (the disproved Mertens conjecture's bound; it holds far past the
    /// cap).
    pub mertens: Option<f64>,
    pub m: Option<i32>,
    /// σ(n)/(n·ln ln n) over e^γ: Robin's inequality, equivalent to RH, for n > 5040.
    pub robin: Option<f64>,
    pub sigma: u64,
    /// n is a Robin record (its ratio beats every earlier n past 5040).
    pub robin_record: bool,
}

/// The three fences at n (None where n is past the cap or below a fence's range).
pub fn fences(n: u32) -> Fences {
    let mut e = engine();
    let nf = n as f64;
    let pi = e.pi(n);
    let li = li(nf);
    let prime = pi.filter(|_| n >= SCHOENFELD_FROM).map(|p| (p as f64 - li) / (nf.sqrt() * nf.ln() / (8.0 * std::f64::consts::PI)));
    let m = if n >= 1 { e.mertens(n) } else { None };
    // (strict from n = 2: |M(1)| = 1 = √1)
    let mertens = m.filter(|_| n >= 2).map(|m| m as f64 / nf.sqrt());
    let sigma = if n >= 1 { sigma(n as u64) } else { 0 };
    let robin = (n > ROBIN_FROM).then(|| sigma as f64 / (nf * nf.ln().ln()) / E_GAMMA);
    let robin_record = n > ROBIN_FROM && n <= COMPUTE_CAP && e.robin_records(n).last().is_some_and(|&(r, _)| r == n);
    Fences { n, prime, pi, li, mertens, m, robin, sigma, robin_record }
}

/// ZETA WAVE's value at row n: 0 RAW (the explicit formula with k zeros), 1 RESIDUAL
/// (ψ₀(n) minus it; None past the cap), 2 SPECTRUM (zero `zero`'s own contribution to
/// ψ, −term). None below row 2.
pub fn zeta_wave(e: &mut Engine, n: i64, k: usize, mode: u32, zero: usize) -> Option<f64> {
    if n < 2 || n > u32::MAX as i64 {
        return None;
    }
    let x = n as f64;
    match mode {
        0 => Some(explicit_psi(x, k)),
        1 => Some(e.psi0(n as u32)? - explicit_psi(x, k)),
        _ => Some(-zero_term(x, ZETA_ZEROS[zero.min(ZETA_ZEROS.len() - 1)])),
    }
}

/// GRH RESIDUE over sampled rows: for each row n (ascending, None where there is no
/// row) and each class r mod m, (π(n; m, r) − π(n)/φ(m)) / (√n·ln(n·m)) for the classes
/// coprime to m, 0 for the others and for rows below 2 or past the cap. Row-major,
/// m entries per row.
pub fn grh_rows(rows: &[Option<u32>], m: u32) -> Vec<f32> {
    let m = m.max(1);
    let mut out = vec![0f32; rows.len() * m as usize];
    let top = rows.iter().flatten().copied().max().unwrap_or(0).min(COMPUTE_CAP);
    if top < 2 {
        return out;
    }
    let ph = phi(m as u64) as f64;
    let coprime: Vec<bool> = (0..m).map(|r| crate::math::gcd_u64(r as u64, m as u64) == 1).collect();
    let mut e = engine();
    let primes = e.primes_upto(top);
    // rows in ascending order of n, walking the primes once
    let mut order: Vec<usize> = (0..rows.len()).filter(|&j| rows[j].is_some_and(|n| (2..=COMPUTE_CAP).contains(&n))).collect();
    order.sort_by_key(|&j| rows[j]);
    let mut counts = vec![0u32; m as usize];
    let (mut next, mut total) = (0usize, 0u32);
    for j in order {
        let n = rows[j].expect("filtered");
        while next < primes.len() && primes[next] <= n {
            counts[(primes[next] % m) as usize] += 1;
            total += 1;
            next += 1;
        }
        let expect = total as f64 / ph;
        let scale = (n as f64).sqrt() * (n as f64 * m as f64).ln();
        let row = &mut out[j * m as usize..(j + 1) * m as usize];
        for r in 0..m as usize {
            if coprime[r] {
                row[r] = ((counts[r] as f64 - expect) / scale) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// θ(100), summed directly.
    const THETA_100: f64 = 83.728_390_399_063_93;

    #[test]
    fn the_classic_values() {
        let mut e = engine();
        assert_eq!(e.pi(10_000), Some(1229));
        assert_eq!(e.pi(1_000_000), Some(78_498));
        assert_eq!(e.mertens(100), Some(1));
        assert_eq!((e.mertens(1), e.mertens(2), e.mertens(10), e.mertens(1000)), (Some(1), Some(0), Some(-1), Some(2)));
        assert_eq!((e.mobius(30), e.mobius(12), e.mobius(1)), (Some(-1), Some(0), Some(1)));
        drop(e);
        assert_eq!(sigma(5040), 19_344);
        assert_eq!((sigma(1), sigma(12), sigma(97)), (1, 28, 98));
        assert_eq!((phi(1), phi(10), phi(97), phi(360)), (1, 4, 96, 96));
        assert!((li(10_000.0) - 1_246.137_215_9).abs() < 1e-6, "{}", li(10_000.0));
        assert!((li(2.0) - 1.045_163_780_117_493).abs() < 1e-12);
        assert!((li(1e6) - 78_627.549_159_5).abs() < 1e-4, "{}", li(1e6));
        let mut e = engine();
        // ψ(100) = 94.0453…, θ(100) = 83.7282… (summed directly in Python)
        assert!((e.psi(100).unwrap() - 94.045_311_229_357_4).abs() < 1e-9, "{:?}", e.psi(100));
        assert!((e.theta(100).unwrap() - THETA_100).abs() < 1e-9, "{:?}", e.theta(100));
        assert_eq!(e.pi(COMPUTE_CAP + 1), None);
    }

    #[test]
    fn li_is_the_integral() {
        // li(x) = li(2) + ∫₂ˣ dt/ln t, by Simpson's rule on a fine grid
        for x in [3.0, 100.0, 10_000.0, 1e6] {
            let n = 2_000_000usize;
            let h = (x - 2.0) / n as f64;
            let f = |t: f64| 1.0 / t.ln();
            let mut s = f(2.0) + f(x);
            for i in 1..n {
                s += f(2.0 + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
            }
            let quad = li(2.0) + s * h / 3.0;
            assert!((li(x) - quad).abs() < 1e-6 * li(x), "li({x}) = {} vs ∫ {quad}", li(x));
        }
    }

    #[test]
    fn the_sieve_agrees_with_trial_division_across_segments() {
        let mut e = engine();
        e.ensure(3 * SEGMENT + 17);
        for n in (1..3 * SEGMENT + 17).step_by(977).chain([SEGMENT - 1, SEGMENT, SEGMENT + 1, 2 * SEGMENT]) {
            let f = factor(n as u64);
            let mu = if f.iter().any(|&(_, e)| e > 1) { 0 } else if f.len().is_multiple_of(2) { 1 } else { -1 };
            assert_eq!(e.mobius(n), Some(mu), "μ({n})");
            let prime = f.len() == 1 && f[0].1 == 1;
            assert_eq!(e.primes_upto(n).last() == Some(&n), prime, "{n} prime");
        }
        // M at and between checkpoints, against a direct sum
        let mut m = 0i32;
        for n in 1..=5000u32 {
            m += e.mobius(n).unwrap() as i32;
            assert_eq!(e.mertens(n), Some(m), "M({n})");
        }
    }

    #[test]
    fn integer_roots_and_von_mangoldt() {
        for (n, k, r) in [(8u32, 3u32, 2u32), (26, 3, 2), (27, 3, 3), (u32::MAX, 2, 65_535), (1 << 30, 2, 1 << 15), (1_000_000, 6, 10), (999_999, 6, 9)] {
            assert_eq!(iroot(n, k), r, "{n}^(1/{k})");
        }
        assert_eq!(von_mangoldt(1), 0.0);
        assert_eq!(von_mangoldt(32), 2f64.ln());
        assert_eq!(von_mangoldt(12), 0.0);
        assert_eq!(von_mangoldt(97), 97f64.ln());
    }

    #[test]
    fn the_zeros_and_the_explicit_formula() {
        assert_eq!(ZETA_ZEROS.len(), 100);
        assert!((ZETA_ZEROS[0] - 14.134_725).abs() < 1e-6 && (ZETA_ZEROS[1] - 21.022_040).abs() < 1e-6);
        assert!((ZETA_ZEROS[99] - 236.524_229_666).abs() < 1e-8);
        assert!(ZETA_ZEROS.windows(2).all(|w| w[0] < w[1]));
        // the residual ψ₀(n) − explicit formula shrinks as more zeros come in
        let mut e = engine();
        let rms = |e: &mut Engine, k: usize| {
            let s: f64 = (2..=20_000u32).map(|n| (e.psi0(n).unwrap() - explicit_psi(n as f64, k)).powi(2)).sum();
            (s / 19_999.0).sqrt()
        };
        let r: Vec<f64> = [1, 10, 30, 100].iter().map(|&k| rms(&mut e, k)).collect();
        assert!(r.windows(2).all(|w| w[1] < w[0]), "rms residuals {r:?}");
        assert!(r[3] < 0.5 * r[0], "{r:?}");
        // the modes: RAW is the formula, RESIDUAL ψ₀ minus it, SPECTRUM one zero's term
        assert_eq!(zeta_wave(&mut e, 1000, 30, 0, 0), Some(explicit_psi(1000.0, 30)));
        assert_eq!(zeta_wave(&mut e, 1000, 30, 1, 0), Some(e.psi0(1000).unwrap() - explicit_psi(1000.0, 30)));
        assert_eq!(zeta_wave(&mut e, 1000, 30, 2, 4), Some(-zero_term(1000.0, ZETA_ZEROS[4])));
        assert_eq!(zeta_wave(&mut e, 1, 30, 0, 0), None);
        assert_eq!(zeta_wave(&mut e, COMPUTE_CAP as i64 + 1, 30, 1, 0), None, "ψ past the cap");
        assert!(zeta_wave(&mut e, COMPUTE_CAP as i64 + 1, 30, 0, 0).is_some());
    }

    #[test]
    fn the_fences_hold_over_the_whole_range() {
        // every n up to the cap: π − li inside Schoenfeld's fence (from 2657), M inside
        // ±√n, σ below Robin's bound (past 5040). These are known to hold far beyond the
        // cap, so a failure here is a bug in the engine.
        let mut e = engine();
        e.ensure(COMPUTE_CAP);
        // (|M(1)| = 1 = √1: the Mertens bound is strict from n = 2)
        let (mut worst, mut pi, mut m) = ([0f64; 3], 0u32, 1i32);
        let mut next_prime = 0usize;
        let primes = e.primes.clone();
        let records = e.robin_records.clone();
        let mut rec = 0usize;
        let mut at = [0u32; 3];
        for n in 2..=COMPUTE_CAP {
            m += e.mu[n as usize] as i32;
            let nf = n as f64;
            let f = m.unsigned_abs() as f64 / nf.sqrt();
            if f > worst[1] {
                (worst[1], at[1]) = (f, n);
            }
            while next_prime < primes.len() && primes[next_prime] <= n {
                pi += 1;
                next_prime += 1;
            }
            // π − li is extreme at a prime (π just went up) and just before one (li has
            // grown the most since); li between those moves monotonically
            let at_prime = primes.get(next_prime.wrapping_sub(1)) == Some(&n);
            let before_prime = primes.get(next_prime) == Some(&(n + 1));
            if n >= SCHOENFELD_FROM && (at_prime || before_prime || n == SCHOENFELD_FROM) {
                let f = (pi as f64 - li(nf)).abs() / (nf.sqrt() * nf.ln() / (8.0 * std::f64::consts::PI));
                if f > worst[0] {
                    (worst[0], at[0]) = (f, n);
                }
            }
            if rec < records.len() && records[rec].0 == n {
                if records[rec].1 / E_GAMMA > worst[2] {
                    (worst[2], at[2]) = (records[rec].1 / E_GAMMA, n);
                }
                rec += 1;
            }
        }
        eprintln!("worst over 2..={COMPUTE_CAP}: prime {:.4} (n = {}), Mertens {:.4} (n = {}), Robin {:.6} (n = {})", worst[0], at[0], worst[1], at[1], worst[2], at[2]);
        assert!(worst.iter().all(|&w| w < 1.0), "a fence is crossed: {worst:?}");
        assert_eq!(rec, records.len());
        // the records are increasing, and each beats every n before it
        assert!(records.windows(2).all(|w| w[0].1 < w[1].1));
        assert_eq!(records[0].0, ROBIN_FROM + 1);
        for &(r, ratio) in records.iter().take(40) {
            assert!((sigma(r as u64) as f64 / (r as f64 * (r as f64).ln().ln()) - ratio).abs() < 1e-12);
        }
    }

    #[test]
    fn fences_report_fractions_of_their_bounds() {
        let f = fences(1_000_000);
        assert_eq!((f.pi, f.m), (Some(78_498), Some(212)));
        let bound = 1000.0 * 1e6f64.ln() / (8.0 * std::f64::consts::PI);
        assert!((f.prime.unwrap() - (78_498.0 - li(1e6)) / bound).abs() < 1e-12);
        assert!((f.mertens.unwrap() - 0.212).abs() < 1e-12);
        assert!(f.robin.unwrap() < 1.0);
        assert_eq!(fences(2000).prime, None, "below 2657");
        assert_eq!(fences(5040).robin, None);
        // 5040 itself is past Robin's bound: that is why the inequality starts after it
        assert!(sigma(5040) as f64 / (5040.0 * 5040f64.ln().ln()) > E_GAMMA);
        assert!(fences(5041).robin_record);
        let big = fences(COMPUTE_CAP + 10);
        assert_eq!((big.prime, big.mertens), (None, None));
        assert!(big.robin.is_some(), "σ by trial division past the cap");
    }

    #[test]
    fn grh_rows_count_primes_per_class() {
        let rows = [Some(100), None, Some(10), Some(1), Some(1000)];
        let m = 10;
        let t = grh_rows(&rows, m);
        assert_eq!(t.len(), 5 * 10);
        let mut e = engine();
        for (j, row) in rows.iter().enumerate() {
            for r in 0..m {
                let want = match row {
                    Some(n) if *n >= 2 && crate::math::gcd_u64(r as u64, m as u64) == 1 => {
                        let n = *n;
                        let count = e.primes_upto(n).iter().filter(|&&p| p % m == r).count() as f64;
                        let expect = e.pi(n).unwrap() as f64 / 4.0;
                        ((count - expect) / ((n as f64).sqrt() * (n as f64 * m as f64).ln())) as f32
                    }
                    _ => 0.0,
                };
                assert_eq!(t[j * m as usize + r as usize], want, "row {row:?} class {r}");
            }
        }
        // the classes coprime to m share the primes not dividing m: the deviations of a
        // row sum to −(primes dividing m)/scale
        let row = &t[4 * 10..5 * 10];
        let s: f32 = row.iter().sum();
        let scale = (1000f64.sqrt() * (10_000f64).ln()) as f32;
        assert!((s - (-2.0 / scale)).abs() < 1e-5, "{s}");
    }
}
