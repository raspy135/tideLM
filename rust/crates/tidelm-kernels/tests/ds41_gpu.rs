//! GPU tests for cuda/ds41.cu: every kernel against a CPU transcription of the Python it
//! reproduces. GEMMs are checked against an f64 reference (within one bf16 ulp after
//! rounding, or a tight relative bound for fp32 outputs); elementwise kernels whose math
//! is exact (dequant, embed, QDQ) must match bit for bit. Small allocations only.

use std::os::raw::c_void;

use tidelm_cuda::{gpu_available, set_device, DeviceBuffer, Stream};
use tidelm_kernels::ds41::*;

// ------------------------------------------------------------------ helpers
fn bf16_from_f32(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn f32_from_bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn bf(f: f32) -> f32 {
    f32_from_bf16(bf16_from_f32(f))
}
fn e4m3(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 15 && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 {
        s * m * 2f32.powi(-9)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}
fn e8m0_lin(b: u8) -> f32 {
    f32::from_bits((b as u32) << 23)
}
/// Round-to-nearest-even into e4m3 (positive finite inputs <= 448), then back to f32.
fn round_e4m3(x: f32) -> f32 {
    let mut best = 0f32;
    let mut best_b = 0u8;
    for b in 0u8..=0x7e {
        let v = e4m3(b);
        let d = (v - x).abs();
        let bd = (best - x).abs();
        if d < bd || (d == bd && (b & 1) == 0 && (best_b & 1) == 1) {
            best = v;
            best_b = b;
        }
    }
    best
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unif().max(1e-7), self.unif());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
    fn bf16_vec(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| bf16_from_f32(self.normal() * scale)).collect()
    }
    fn fp8_vec(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| loop {
                let b = (self.next() >> 32) as u8;
                if b & 0x7f != 0x7f {
                    break b;
                }
            })
            .collect()
    }
}

fn dev<T: Copy>(v: &[T]) -> DeviceBuffer<T> {
    DeviceBuffer::from_slice(v).unwrap()
}
fn p<T: Copy>(b: &DeviceBuffer<T>) -> *mut c_void {
    b.raw()
}
fn null() -> *mut c_void {
    std::ptr::null_mut()
}

fn setup() -> Option<Stream> {
    if !gpu_available() {
        eprintln!("no CUDA device; skipping");
        return None;
    }
    set_device(0).unwrap();
    Some(Stream::new().unwrap())
}

fn ok(rc: i32) {
    assert_eq!(rc, 0, "kernel launch failed with CUDA error {rc}");
}

/// |got - want| <= 1 bf16 ulp at want's magnitude (bf16 rounding of an f64-exact sum may
/// land either side when the fp32 accumulation differs in its last bits).
fn assert_bf16_close(got: &[u16], want: &[f64], what: &str) {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = f32_from_bf16(g) as f64;
        let ulp = (w.abs().max(1e-30)).log2().floor();
        let tol = 2f64.powf(ulp - 7.0) * 1.01;
        assert!((g - w).abs() <= tol + 1e-30, "{what}[{i}]: got {g}, want {w} (tol {tol})");
    }
}

fn assert_f32_close(got: &[f32], want: &[f64], rel: f64, what: &str) {
    let scale = want.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-30);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            ((g as f64) - w).abs() <= rel * scale,
            "{what}[{i}]: got {g}, want {w} (scale {scale})"
        );
    }
}

// ------------------------------------------------------------------ GEMMs
/// (sum, sum of |terms|) per output: the second bounds fp32 accumulation error, which with
/// cancelling random terms can exceed one bf16 ulp of a small result.
fn ref_linear_mag(x: &[u16], w: impl Fn(usize, usize) -> f64, m: usize, n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut out, mut mag) = (vec![0f64; m * n], vec![0f64; m * n]);
    for i in 0..m {
        for j in 0..n {
            for kk in 0..k {
                let t = f32_from_bf16(x[i * k + kk]) as f64 * w(j, kk);
                out[i * n + j] += t;
                mag[i * n + j] += t.abs();
            }
        }
    }
    (out, mag)
}

/// Half a bf16 ulp of rounding plus fp32 accumulation error (a few 2^-24 x sum|terms|).
fn assert_bf16_accum(got: &[u16], want: &[f64], mag: &[f64], what: &str) {
    for (i, ((&g, &w), &a)) in got.iter().zip(want).zip(mag).enumerate() {
        let g = f32_from_bf16(g) as f64;
        let ulp = 2f64.powf((w.abs().max(1e-30)).log2().floor() - 7.0);
        let tol = 0.51 * ulp + 2f64.powi(-24) * 8.0 * a + 1e-30;
        assert!((g - w).abs() <= tol, "{what}[{i}]: got {g}, want {w} (tol {tol})");
    }
}

fn ref_linear(x: &[u16], w: impl Fn(usize, usize) -> f64, m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f64;
            for kk in 0..k {
                acc += f32_from_bf16(x[i * k + kk]) as f64 * w(j, kk);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

#[test]
fn linear_fp8_matches_reference_and_is_row_invariant() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(7);
    let (n, k) = (96usize, 1280usize); // N not a multiple of 32 rows per block, K not of 512
    let w = rng.fp8_vec(n * k);
    let lds = k.div_ceil(32);
    let s: Vec<u8> = (0..n.div_ceil(32) * lds).map(|_| 118 + (rng.next() % 12) as u8).collect();
    let wf = |j: usize, kk: usize| e4m3(w[j * k + kk]) as f64 * e8m0_lin(s[(j / 32) * lds + kk / 32]) as f64;
    let (dw, ds) = (dev(&w), dev(&s));
    let mut row0: Option<Vec<u16>> = None;
    for m in [1usize, 3, 6, 16] {
        let x = rng.bf16_vec(m * k, 1.0);
        let want = ref_linear(&x, wf, m, n, k);
        let (dx, dy) = (dev(&x), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
        ok(unsafe {
            ds_linear_fp8(st.raw(), p(&dx), k as i64, p(&dw), p(&ds), lds as i64, m as i32, n as i32,
                          k as i32, 1, p(&dy), null(), n as i64, null())
        });
        st.synchronize().unwrap();
        let got = dy.download().unwrap();
        assert_bf16_close(&got, &want, &format!("fp8 M={m}"));
        // row invariance: the same input row gives the same bits whatever M is
        let x0 = &x[..k];
        let (dx1, dy1) = (dev(x0), DeviceBuffer::<u16>::zeroed(n).unwrap());
        ok(unsafe {
            ds_linear_fp8(st.raw(), p(&dx1), k as i64, p(&dw), p(&ds), lds as i64, 1, n as i32, k as i32,
                          1, p(&dy1), null(), n as i64, null())
        });
        st.synchronize().unwrap();
        assert_eq!(dy1.download().unwrap(), got[..n].to_vec(), "row 0 differs between M=1 and M={m}");
        row0.get_or_insert(got[..n].to_vec());
    }
    // split-K into fp32 partials, reduced in split order
    let m = 4;
    let x = rng.bf16_vec(m * k, 1.0);
    let want = ref_linear(&x, wf, m, n, k);
    let splits = 3;
    let (dx, dpart, dy) = (
        dev(&x),
        DeviceBuffer::<f32>::zeroed(splits * m * n).unwrap(),
        DeviceBuffer::<f32>::zeroed(m * n).unwrap(),
    );
    ok(unsafe {
        ds_linear_fp8(st.raw(), p(&dx), k as i64, p(&dw), p(&ds), lds as i64, m as i32, n as i32, k as i32,
                      splits as i32, null(), null(), n as i64, p(&dpart))
    });
    ok(unsafe { ds_splits_reduce(st.raw(), p(&dpart), splits as i32, m as i32, n as i32, null(), p(&dy), n as i64) });
    st.synchronize().unwrap();
    assert_f32_close(&dy.download().unwrap(), &want, 1e-5, "fp8 split-K");
}

#[test]
fn linear_fp8_grouped_reads_each_groups_slice() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(11);
    let (g, r, k, m) = (4usize, 64usize, 512usize, 3usize);
    let n = g * r;
    let w = rng.fp8_vec(n * k);
    let lds = k / 32;
    let s: Vec<u8> = (0..(n / 32) * lds).map(|_| 120 + (rng.next() % 8) as u8).collect();
    let x = rng.bf16_vec(m * g * k, 1.0); // [M, G, K]
    let mut want = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let grp = j / r;
            let mut acc = 0f64;
            for kk in 0..k {
                acc += f32_from_bf16(x[(i * g + grp) * k + kk]) as f64
                    * e4m3(w[j * k + kk]) as f64
                    * e8m0_lin(s[(j / 32) * lds + kk / 32]) as f64;
            }
            want[i * n + j] = acc;
        }
    }
    let (dx, dw, ds, dy) = (dev(&x), dev(&w), dev(&s), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
    ok(unsafe {
        ds_linear_fp8_grouped(st.raw(), p(&dx), (g * k) as i64, k as i64, r as i32, p(&dw), p(&ds),
                              lds as i64, m as i32, n as i32, k as i32, p(&dy), n as i64)
    });
    st.synchronize().unwrap();
    assert_bf16_close(&dy.download().unwrap(), &want, "grouped");
}

#[test]
fn linear_bf16_and_f32_weights() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(13);
    let (m, n, k) = (5usize, 70usize, 1536usize);
    let x = rng.bf16_vec(m * k, 1.0);
    let wb = rng.bf16_vec(n * k, 0.05);
    let want = ref_linear(&x, |j, kk| f32_from_bf16(wb[j * k + kk]) as f64, m, n, k);
    let (dx, dwb, dy) = (dev(&x), dev(&wb), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
    ok(unsafe {
        ds_linear_bf16(st.raw(), p(&dx), k as i64, p(&dwb), m as i32, n as i32, k as i32, 1, p(&dy), null(),
                       n as i64, null())
    });
    st.synchronize().unwrap();
    assert_bf16_close(&dy.download().unwrap(), &want, "bf16 weights");

    let wf: Vec<f32> = (0..n * k).map(|_| rng.normal() * 0.05).collect();
    let want = ref_linear(&x, |j, kk| wf[j * k + kk] as f64, m, n, k);
    let (dwf, dyf) = (dev(&wf), DeviceBuffer::<f32>::zeroed(m * n).unwrap());
    ok(unsafe {
        ds_linear_f32w(st.raw(), p(&dx), k as i64, p(&dwf), m as i32, n as i32, k as i32, 1, p(&dyf),
                       n as i64, null())
    });
    st.synchronize().unwrap();
    assert_f32_close(&dyf.download().unwrap(), &want, 1e-5, "f32 weights");
}

/// Past 16 rows one FMA launch tiles M by 16 (gridDim.z): each row keeps the bits of its
/// 16-row slice launched alone - the HC mixes' split-K fp32 GEMM, and fp8 without split-K.
#[test]
fn linear_past_16_rows_is_its_16_row_slices() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(19);
    let (m, n, k, splits) = (300usize, 24usize, 4096usize, 16usize);
    let x = rng.bf16_vec(m * k, 1.0);
    let wf: Vec<f32> = (0..n * k).map(|_| rng.normal() * 0.05).collect();
    let (dx, dwf) = (dev(&x), dev(&wf));
    let part = DeviceBuffer::<f32>::zeroed(splits * m * n).unwrap();
    let (whole, sliced) = (DeviceBuffer::<f32>::zeroed(m * n).unwrap(), DeviceBuffer::<f32>::zeroed(m * n).unwrap());
    ok(unsafe { ds_linear_f32w(st.raw(), p(&dx), k as i64, p(&dwf), m as i32, n as i32, k as i32, splits as i32, null(), n as i64, p(&part)) });
    ok(unsafe { ds_splits_reduce(st.raw(), p(&part), splits as i32, m as i32, n as i32, null(), p(&whole), n as i64) });
    for r0 in (0..m).step_by(16) {
        let mt = 16.min(m - r0);
        ok(unsafe {
            ds_linear_f32w(st.raw(), dx.ptr_at(r0 * k), k as i64, p(&dwf), mt as i32, n as i32, k as i32, splits as i32, null(),
                           n as i64, p(&part))
        });
        ok(unsafe { ds_splits_reduce(st.raw(), p(&part), splits as i32, mt as i32, n as i32, null(), sliced.ptr_at(r0 * n), n as i64) });
    }
    st.synchronize().unwrap();
    let got = whole.download().unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
               sliced.download().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "f32w split-K, M={m}");
    assert_f32_close(&got, &ref_linear(&x, |j, kk| wf[j * k + kk] as f64, m, n, k), 1e-5, "f32w M=300");

    let (n, k) = (96usize, 1280usize);
    let w = rng.fp8_vec(n * k);
    let lds = k / 32;
    let s: Vec<u8> = (0..n.div_ceil(32) * lds).map(|_| 118 + (rng.next() % 12) as u8).collect();
    let (dw, ds) = (dev(&w), dev(&s));
    let m = 37;
    let x = rng.bf16_vec(m * k, 1.0);
    let dx = dev(&x);
    let (whole, sliced) = (DeviceBuffer::<u16>::zeroed(m * n).unwrap(), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
    ok(unsafe { ds_linear_fp8(st.raw(), p(&dx), k as i64, p(&dw), p(&ds), lds as i64, m as i32, n as i32, k as i32, 1, p(&whole), null(), n as i64, null()) });
    for r0 in (0..m).step_by(16) {
        let mt = 16.min(m - r0);
        ok(unsafe {
            ds_linear_fp8(st.raw(), dx.ptr_at(r0 * k), k as i64, p(&dw), p(&ds), lds as i64, mt as i32, n as i32, k as i32, 1,
                          sliced.ptr_at(r0 * n), null(), n as i64, null())
        });
    }
    st.synchronize().unwrap();
    assert_eq!(whole.download().unwrap(), sliced.download().unwrap(), "fp8, M={m}");
}

// ------------------------------------------------------------------ norms / HC
fn ref_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let rs = 1.0 / (ss * (1.0 / d as f32) + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| bf(g * (v * rs))).collect()
}

#[test]
fn rmsnorm_and_hc_pre_norm() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(17);
    let (m, d, hc) = (3usize, 5120usize, 4usize);
    let eps = 1e-20f32;
    let x = rng.bf16_vec(m * d, 2.0);
    let w = rng.bf16_vec(d, 1.0);
    let wf: Vec<f32> = w.iter().map(|&b| f32_from_bf16(b)).collect();
    let (dx, dw, dy) = (dev(&x), dev(&w), DeviceBuffer::<u16>::zeroed(m * d).unwrap());
    ok(unsafe { ds_rmsnorm(st.raw(), p(&dx), d as i64, p(&dw), p(&dy), d as i64, m as i32, d as i32, eps) });
    st.synchronize().unwrap();
    let got = dy.download().unwrap();
    for i in 0..m {
        let row: Vec<f32> = x[i * d..(i + 1) * d].iter().map(|&b| f32_from_bf16(b)).collect();
        let want = ref_rmsnorm(&row, &wf, eps);
        let want64: Vec<f64> = want.iter().map(|&v| v as f64).collect();
        assert_bf16_close(&got[i * d..(i + 1) * d], &want64, "rmsnorm");
    }

    let h = rng.bf16_vec(m * hc * d, 1.0);
    let pre: Vec<f32> = (0..m * hc).map(|_| rng.unif()).collect();
    let (dh, dpre, dy2) = (dev(&h), dev(&pre), DeviceBuffer::<u16>::zeroed(m * d).unwrap());
    ok(unsafe { ds_hc_pre_norm(st.raw(), p(&dh), p(&dpre), p(&dw), p(&dy2), m as i32, d as i32, hc as i32, eps) });
    st.synchronize().unwrap();
    let got = dy2.download().unwrap();
    for i in 0..m {
        let v: Vec<f32> = (0..d)
            .map(|j| {
                let mut acc = pre[i * hc] * f32_from_bf16(h[(i * hc) * d + j]);
                for c in 1..hc {
                    acc += pre[i * hc + c] * f32_from_bf16(h[(i * hc + c) * d + j]);
                }
                bf(acc)
            })
            .collect();
        let want: Vec<f64> = ref_rmsnorm(&v, &wf, eps).iter().map(|&v| v as f64).collect();
        assert_bf16_close(&got[i * d..(i + 1) * d], &want, "hc_pre_norm");
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn hc_sinkhorn_matches_the_reference_transcription() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(19);
    let (m, iters, eps) = (5usize, 20, 1e-6f32);
    let mixes: Vec<f32> = (0..m * 24).map(|_| rng.normal()).collect();
    let rsq: Vec<f32> = (0..m).map(|_| 0.5 + rng.unif()).collect();
    let scale = [0.7f32, 1.3, 0.9];
    let base: Vec<f32> = (0..24).map(|_| rng.normal() * 0.3).collect();
    let (dmx, drs, dsc, dba) = (dev(&mixes), dev(&rsq), dev(&scale), dev(&base));
    let (dpre, dpost, dcomb) = (
        DeviceBuffer::<f32>::zeroed(m * 4).unwrap(),
        DeviceBuffer::<f32>::zeroed(m * 4).unwrap(),
        DeviceBuffer::<f32>::zeroed(m * 16).unwrap(),
    );
    ok(unsafe {
        ds_hc_sinkhorn(st.raw(), p(&dmx), p(&drs), p(&dsc), p(&dba), m as i32, iters, eps, p(&dpre), p(&dpost),
                       p(&dcomb))
    });
    st.synchronize().unwrap();
    let (gpre, gpost, gcomb) = (dpre.download().unwrap(), dpost.download().unwrap(), dcomb.download().unwrap());
    for r in 0..m {
        let mx: Vec<f32> = (0..24).map(|i| mixes[r * 24 + i] * rsq[r]).collect();
        for i in 0..4 {
            let pre = sigmoid(mx[i] * scale[0] + base[i]) + eps;
            let post = 2.0 * sigmoid(mx[4 + i] * scale[1] + base[4 + i]);
            assert!((gpre[r * 4 + i] - pre).abs() < 1e-6);
            assert!((gpost[r * 4 + i] - post).abs() < 1e-6);
        }
        let mut c = [[0f32; 4]; 4];
        for i in 0..4 {
            let row: Vec<f32> = (0..4).map(|j| mx[8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j]).collect();
            let mxr = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|v| (v - mxr).exp()).collect();
            let s: f32 = e.iter().sum();
            for j in 0..4 {
                c[i][j] = e[j] / s + eps;
            }
        }
        let col = |c: &mut [[f32; 4]; 4]| {
            for j in 0..4 {
                let s: f32 = (0..4).map(|i| c[i][j]).sum();
                for row in c.iter_mut() {
                    row[j] /= s + eps;
                }
            }
        };
        col(&mut c);
        for _ in 0..iters - 1 {
            for row in c.iter_mut() {
                let s: f32 = row.iter().sum();
                for v in row.iter_mut() {
                    *v /= s + eps;
                }
            }
            col(&mut c);
        }
        for i in 0..4 {
            for j in 0..4 {
                assert!((gcomb[r * 16 + i * 4 + j] - c[i][j]).abs() < 2e-6, "comb[{r}][{i}][{j}]");
            }
        }
    }
}

#[test]
fn hc_post_mixes_over_the_first_index() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(23);
    let (m, d) = (2usize, 1000usize);
    let y = rng.bf16_vec(m * d, 1.0);
    let res = rng.bf16_vec(m * 4 * d, 1.0);
    let post: Vec<f32> = (0..m * 4).map(|_| rng.unif() * 2.0).collect();
    let comb: Vec<f32> = (0..m * 16).map(|_| rng.unif()).collect();
    let (dy, dres, dpost, dcomb) = (dev(&y), dev(&res), dev(&post), dev(&comb));
    // in place on the residual, as the engine runs it
    ok(unsafe { ds_hc_post(st.raw(), p(&dy), p(&dres), p(&dpost), p(&dcomb), p(&dres), m as i32, d as i32) });
    st.synchronize().unwrap();
    let got = dres.download().unwrap();
    for r in 0..m {
        for j in 0..4 {
            for c in 0..d {
                let mut mixed = comb[r * 16 + j] * f32_from_bf16(res[(r * 4) * d + c]);
                for i in 1..4 {
                    mixed = comb[r * 16 + i * 4 + j].mul_add(f32_from_bf16(res[(r * 4 + i) * d + c]), mixed);
                }
                let want = bf(post[r * 4 + j] * f32_from_bf16(y[r * d + c]) + mixed);
                assert_eq!(f32_from_bf16(got[(r * 4 + j) * d + c]), want, "hc_post[{r}][{j}][{c}]");
            }
        }
    }
}

// ------------------------------------------------------------------ rope / router / ffn
#[test]
fn rope_rotates_adjacent_pairs_and_inverts() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(29);
    let (rows, heads, hd, rd) = (3usize, 4usize, 512usize, 64usize);
    let x = rng.bf16_vec(rows * heads * hd, 1.0);
    let positions = [0i32, 5, 700];
    let table: Vec<[f32; 2]> = (0..701)
        .flat_map(|p| {
            (0..rd / 2).map(move |i| {
                let f = 1.0f32 / 10000f32.powf((2 * i) as f32 / rd as f32);
                let a = p as f32 * f;
                [a.cos(), a.sin()]
            })
        })
        .collect();
    let flat: Vec<f32> = table.iter().flatten().copied().collect();
    let (dx, dpos, dtab) = (dev(&x), dev(&positions), dev(&flat));
    ok(unsafe {
        ds_rope(st.raw(), p(&dx), (heads * hd) as i64, rows as i32, heads as i32, hd as i64, (hd - rd) as i32,
                rd as i32, p(&dpos), p(&dtab), 0)
    });
    st.synchronize().unwrap();
    let got = dx.download().unwrap();
    for r in 0..rows {
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            assert_eq!(&got[base..base + hd - rd], &x[base..base + hd - rd], "non-rope dims touched");
            for i in 0..rd / 2 {
                let [c, s] = table[positions[r] as usize * (rd / 2) + i];
                let a = f32_from_bf16(x[base + hd - rd + 2 * i]);
                let b = f32_from_bf16(x[base + hd - rd + 2 * i + 1]);
                assert_eq!(f32_from_bf16(got[base + hd - rd + 2 * i]), bf(a * c - b * s));
                assert_eq!(f32_from_bf16(got[base + hd - rd + 2 * i + 1]), bf(a * s + b * c));
            }
        }
    }
}

#[test]
fn router_selects_topk_on_biased_scores_and_weights_by_raw_scores() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(31);
    let (m, e, k) = (3usize, 384usize, 6usize);
    let z: Vec<f32> = (0..m * e).map(|_| rng.normal() * 3.0).collect();
    let bias: Vec<f32> = (0..e).map(|_| rng.normal() * 0.1).collect();
    let mut keep = vec![1u8; e];
    for i in (0..e).step_by(5) {
        keep[i] = 0;
    }
    let (dz, db, dk) = (dev(&z), dev(&bias), dev(&keep));
    let (di, dw) = (DeviceBuffer::<i32>::zeroed(m * k).unwrap(), DeviceBuffer::<f32>::zeroed(m * k).unwrap());
    ok(unsafe { ds_router(st.raw(), p(&dz), p(&db), p(&dk), m as i32, e as i32, k as i32, 1.5, p(&di), p(&dw), null(), null()) });
    st.synchronize().unwrap();
    let (gi, gw) = (di.download().unwrap(), dw.download().unwrap());
    for r in 0..m {
        let score: Vec<f32> = (0..e)
            .map(|j| {
                let x = z[r * e + j];
                (if x > 20.0 { x } else { x.exp().ln_1p() }).sqrt()
            })
            .collect();
        let mut order: Vec<usize> = (0..e).filter(|&j| keep[j] == 1).collect();
        order.sort_by(|&a, &b| (score[b] + bias[b]).partial_cmp(&(score[a] + bias[a])).unwrap().then(a.cmp(&b)));
        let want: Vec<i32> = order[..k].iter().map(|&j| j as i32).collect();
        assert_eq!(&gi[r * k..(r + 1) * k], &want[..], "router indices row {r}");
        let sum: f32 = order[..k].iter().map(|&j| score[j]).sum();
        for (t, &j) in order[..k].iter().enumerate() {
            let w = score[j] / (sum + 1e-20) * 1.5;
            assert!((gw[r * k + t] - w).abs() < 1e-6, "router weight");
        }
    }
}

/// Demand recording: the unmasked top-6 counted and score-weighted per lane, misses per lane
/// and phase, filler rows (lane >= lanes) nothing, the routing outputs unchanged; the hot
/// shares, and the candidates kernel's top 12 of them.
#[test]
fn router_records_unmasked_demand_misses_and_hot_shares() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(33);
    let (m, e, k, lanes) = (7usize, 384usize, 6usize, 2usize);
    let z: Vec<f32> = (0..m * e).map(|_| rng.normal() * 3.0).collect();
    let bias: Vec<f32> = (0..e).map(|_| rng.normal() * 0.1).collect();
    let keep: Vec<u8> = (0..e).map(|j| (j % 3 != 0) as u8).collect();
    let lane = [0i32, 1, 0, 1, 2, 0, 1]; // row 4 is filler
    let phase = [0i32, 0, 1, 1, 1, 0, 1];
    let (dz, db, dk, dl, dp) = (dev(&z), dev(&bias), dev(&keep), dev(&lane), dev(&phase));
    let (di, dw) = (DeviceBuffer::<i32>::zeroed(m * k).unwrap(), DeviceBuffer::<f32>::zeroed(m * k).unwrap());
    let (di0, dw0) = (DeviceBuffer::<i32>::zeroed(m * k).unwrap(), DeviceBuffer::<f32>::zeroed(m * k).unwrap());
    let stride = 2 * e; // a lane's counts row then its mass row, one layer
    let rec = DeviceBuffer::<f64>::zeroed(lanes * stride).unwrap();
    let miss = DeviceBuffer::<f64>::zeroed(lanes * 8).unwrap();
    let hot = DeviceBuffer::<f32>::zeroed(m * k * 2).unwrap();
    let cand = DeviceBuffer::<f32>::zeroed(24).unwrap();
    ok(unsafe { ds_router(st.raw(), p(&dz), p(&db), p(&dk), m as i32, e as i32, k as i32, 1.5, p(&di0), p(&dw0), null(), null()) });
    ok(unsafe {
        ds_router_rec(st.raw(), p(&dz), p(&db), p(&dk), m as i32, e as i32, k as i32, 1.5, p(&di), p(&dw), p(&rec),
                      rec.ptr_at(e), p(&miss), stride as i64, p(&dl), lanes as i32, p(&dp), p(&hot), null(), null(), null())
    });
    ok(unsafe { ds_hot_candidates(st.raw(), p(&hot), (m * k) as i32, 12, p(&cand)) });
    st.synchronize().unwrap();
    assert_eq!(di.download().unwrap(), di0.download().unwrap(), "recording changed the routing");
    assert_eq!(dw.download().unwrap(), dw0.download().unwrap(), "recording changed the weights");
    let (recv, missv, hotv, candv) = (rec.download().unwrap(), miss.download().unwrap(), hot.download().unwrap(), cand.download().unwrap());
    let mut want_rec = vec![0f64; lanes * stride];
    let mut want_miss = vec![0f64; lanes * 8];
    let mut want_hot = vec![0f32; m * k * 2];
    for r in 0..m {
        let score: Vec<f32> = (0..e)
            .map(|j| {
                let x = z[r * e + j];
                (if x > 20.0 { x } else { x.exp().ln_1p() }).sqrt()
            })
            .collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| (score[b] + bias[b]).partial_cmp(&(score[a] + bias[a])).unwrap().then(a.cmp(&b)));
        let picks = &order[..k];
        let ssum: f32 = picks.iter().map(|&j| score[j]).sum();
        for (t, &j) in picks.iter().enumerate() {
            // a filler row (lane >= lanes) asks for nothing
            want_hot[(r * k + t) * 2] = if keep[j] == 0 && (lane[r] as usize) < lanes { score[j] / (ssum + 1e-20) } else { 0.0 };
            want_hot[(r * k + t) * 2 + 1] = j as f32;
        }
        let l = lane[r] as usize;
        if l >= lanes {
            continue;
        }
        let ms = l * 8 + if phase[r] == 1 { 4 } else { 0 };
        for &j in picks {
            want_rec[l * stride + j] += 1.0;
            want_rec[l * stride + e + j] += score[j] as f64;
            if keep[j] == 0 {
                want_miss[ms] += 1.0;
                want_miss[ms + 2] += score[j] as f64;
            }
            want_miss[ms + 1] += 1.0;
            want_miss[ms + 3] += score[j] as f64;
        }
    }
    // counts exact; score sums to float precision (the device's expf / log1pf round
    // differently from the host's in the last bit)
    for (i, (&g, &w)) in recv.iter().zip(&want_rec).enumerate() {
        let tol = if i % stride < e { 0.0 } else { 1e-6 * w.abs().max(1.0) };
        assert!((g - w).abs() <= tol, "demand [{i}]: {g} vs {w}");
    }
    // per phase [missed, picks] exact, [missed score, score] to float precision
    for (i, (&g, &w)) in missv.iter().zip(&want_miss).enumerate() {
        let tol = if i % 4 < 2 { 0.0 } else { 1e-6 * w.abs().max(1.0) };
        assert!((g - w).abs() <= tol, "miss [{i}]: {g} vs {w}");
    }
    for (i, (&g, &w)) in hotv.iter().zip(&want_hot).enumerate() {
        assert!((g - w).abs() <= 1e-6, "hot [{i}]: {g} vs {w}");
    }
    let mut entries: Vec<(f32, usize)> = (0..m * k).map(|i| (want_hot[2 * i], i)).collect();
    entries.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    for w in 0..12 {
        let (v, i) = entries[w];
        assert!((candv[w] - v).abs() <= 1e-6 && candv[12 + w] == want_hot[2 * i + 1], "candidate {w}: {} / {}", candv[w], candv[12 + w]);
    }
}

/// Hot reads' marks route an expert to its ring slot for a step and put everything back.
#[test]
fn hot_marks_apply_and_undo() {
    let Some(st) = setup() else { return };
    let lut0: Vec<i32> = (0..40).map(|i| if i % 3 == 0 { -1 } else { i * 10 }).collect();
    let keep0: Vec<u8> = (0..32).map(|i| (i % 2) as u8).collect();
    let (lut, keep) = (dev(&lut0), dev(&keep0));
    let marks = dev(&[3i32, 4, 900, 7, 5, 901, 9, 6, 902]);
    let saved = DeviceBuffer::<i32>::zeroed(6).unwrap();
    ok(unsafe { ds_hot_marks(st.raw(), p(&lut), p(&keep), p(&marks), p(&saved), 3, 1) });
    st.synchronize().unwrap();
    let (l1, k1) = (lut.download().unwrap(), keep.download().unwrap());
    assert_eq!((l1[3], l1[7], l1[9]), (900, 901, 902));
    assert_eq!((k1[4], k1[5], k1[6]), (1, 1, 1));
    ok(unsafe { ds_hot_marks(st.raw(), p(&lut), p(&keep), p(&marks), p(&saved), 3, 0) });
    st.synchronize().unwrap();
    assert_eq!(lut.download().unwrap(), lut0);
    assert_eq!(keep.download().unwrap(), keep0);
}

#[test]
fn swiglu_and_moe_combine() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(37);
    let (m, n) = (3usize, 2304usize);
    let g = rng.bf16_vec(m * n, 6.0);
    let u = rng.bf16_vec(m * n, 6.0);
    let (dg, du, dh) = (dev(&g), dev(&u), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
    ok(unsafe { ds_swiglu(st.raw(), p(&dg), n as i64, p(&du), n as i64, p(&dh), n as i64, m as i32, n as i32, 10.0) });
    st.synchronize().unwrap();
    let got = dh.download().unwrap();
    for i in 0..m * n {
        let gate = f32_from_bf16(g[i]).min(10.0);
        let up = f32_from_bf16(u[i]).clamp(-10.0, 10.0);
        let want = bf(gate / (1.0 + (-gate).exp()) * up);
        let gv = f32_from_bf16(got[i]);
        assert!((gv - want).abs() <= want.abs() * 2f32.powi(-7) + 1e-30, "swiglu[{i}] {gv} vs {want}");
    }

    let (k, d) = (6usize, 5120usize);
    let parts: Vec<f32> = (0..k * m * d).map(|_| bf(rng.normal())).collect();
    let shared = rng.bf16_vec(m * d, 1.0);
    let (dp, ds, dout) = (dev(&parts), dev(&shared), DeviceBuffer::<u16>::zeroed(m * d).unwrap());
    ok(unsafe { ds_moe_combine(st.raw(), p(&dp), k as i32, m as i32, p(&ds), p(&dout), d as i32) });
    st.synchronize().unwrap();
    let got = dout.download().unwrap();
    for r in 0..m {
        for c in 0..d {
            let mut acc = parts[r * d + c];
            for kk in 1..k {
                acc += parts[(kk * m + r) * d + c];
            }
            assert_eq!(f32_from_bf16(got[r * d + c]), bf(acc + f32_from_bf16(shared[r * d + c])));
        }
    }
}

// ------------------------------------------------------------------ attention
#[test]
fn attention_decode_matches_the_sinked_softmax_reference() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(41);
    // 40 heads: a full and a partial block of 32 / of 16 heads
    let (m, h, d, ring_size, w, c) = (2usize, 40usize, 512usize, 256usize, 128usize, 40usize);
    let q = rng.bf16_vec(m * h * d, 0.2);
    let ring = rng.bf16_vec(ring_size * d, 1.0);
    let n_ckv = 64usize;
    let ckv = rng.bf16_vec(n_ckv * d, 1.0);
    let positions = [60i32, 300]; // the first sees a partial window (masked below 0)
    let mut cidx = vec![-1i32; m * c];
    for (r, row) in cidx.chunks_mut(c).enumerate() {
        for (j, v) in row.iter_mut().enumerate().take(if r == 0 { 10 } else { 33 }) {
            *v = j as i32 * 2 % n_ckv as i32;
        }
    }
    let sink: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
    let scale = (d as f64).powf(-0.5) as f32;
    let (dq, dring, dpos, dckv, dcidx, dsink) = (dev(&q), dev(&ring), dev(&positions), dev(&ckv), dev(&cidx), dev(&sink));
    // both kernels: the per-head one (no workspace) and the split-key one
    let wb = unsafe { ds_attn_work_bytes(m as i32, h as i32, (w + c) as i32) } as usize;
    let work = DeviceBuffer::<u8>::zeroed(wb).unwrap();
    // 0 per-head, 1 split-key, 2 the one-pass prompt-row kernel, 3 a mixed step: row 0 a
    // decode row (split-key), row 1 a prompt row (one-pass), each kernel skipping the other's,
    // 4 the one-pass kernel at 32 heads a block (32-key tiles)
    let decode_rows = dev(&[1i32, 0]);
    for mode in 0..5 {
    let split = mode > 0;
    let dout = DeviceBuffer::<u16>::zeroed(m * h * d).unwrap();
    let (wp, wl) = if mode == 1 || mode == 3 { (p(&work), wb as i64) } else { (null(), 0) };
    if mode != 2 && mode != 4 {
        ok(unsafe {
            ds_attn_decode(st.raw(), p(&dq), p(&dring), ring_size as i32, p(&dpos), w as i32, null(), p(&dckv), p(&dcidx),
                           c as i32, p(&dsink), scale, p(&dout), m as i32, h as i32, null(), 0, 0, wp, wl,
                           if mode == 3 { p(&decode_rows) } else { null() }, 0)
        });
    }
    if mode >= 2 {
        ok(unsafe {
            ds_attn_prefill(st.raw(), p(&dq), p(&dring), ring_size as i32, p(&dpos), w as i32, null(), p(&dckv), p(&dcidx),
                            c as i32, p(&dsink), scale, p(&dout), m as i32, h as i32, null(), 0, 0,
                            if mode == 3 { p(&decode_rows) } else { null() }, if mode == 4 { 32 } else { 16 }, 0)
        });
    }
    st.synchronize().unwrap();
    let got = dout.download().unwrap();
    for r in 0..m {
        let mut keys: Vec<&[u16]> = Vec::new();
        for j in 0..w {
            let kp = positions[r] - (w as i32 - 1 - j as i32);
            if kp >= 0 {
                let slot = kp as usize % ring_size;
                keys.push(&ring[slot * d..(slot + 1) * d]);
            }
        }
        for &j in &cidx[r * c..(r + 1) * c] {
            if j >= 0 {
                keys.push(&ckv[j as usize * d..(j as usize + 1) * d]);
            }
        }
        for hh in 0..h {
            let qr = &q[(r * h + hh) * d..(r * h + hh + 1) * d];
            let s: Vec<f64> = keys
                .iter()
                .map(|k| {
                    qr.iter().zip(k.iter()).map(|(&a, &b)| f32_from_bf16(a) as f64 * f32_from_bf16(b) as f64).sum::<f64>()
                        * scale as f64
                })
                .collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max).max(-1e30);
            let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
            let denom = e.iter().sum::<f64>() + (sink[hh] as f64 - mx).exp();
            let want: Vec<f64> = (0..d)
                .map(|dd| keys.iter().zip(&e).map(|(k, &p)| p / denom * f32_from_bf16(k[dd]) as f64).sum())
                .collect();
            let row = &got[(r * h + hh) * d..(r * h + hh + 1) * d];
            // a sum's error scales with sum |p v|, which a cancelling output can sit far below:
            // PV on the tensor cores takes p as a bf16 high part + remainder (~16 bits), the
            // per-head kernel's is fp32
            let mag: Vec<f64> = (0..d)
                .map(|dd| keys.iter().zip(&e).map(|(k, &p)| p / denom * (f32_from_bf16(k[dd]) as f64).abs()).sum())
                .collect();
            let rel = if split { 2f64.powi(-15) } else { 2f64.powi(-20) };
            for (i, ((&g, &w), &a)) in row.iter().zip(&want).zip(&mag).enumerate() {
                let g = f32_from_bf16(g) as f64;
                let ulp = 2f64.powf((w.abs().max(1e-30)).log2().floor() - 7.0);
                let tol = 0.51 * ulp + rel * a + 1e-30;
                assert!((g - w).abs() <= tol, "attn (mode {mode}) r{r} h{hh}[{i}]: got {g}, want {w} (tol {tol})");
            }
        }
    }
    }
}

/// Packed KV (engine/packed_kv.py): rows written packed decode to exactly the QDQ'd bf16 rows -
/// midpoints, both zeros, tiny and large groups included - and attention over packed rows
/// (split-key and one-pass prompt kernels) gives the bf16 rows' bits.
#[test]
fn packed_kv_is_the_qdq_rows_and_attention_reads_it_bit_for_bit() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(71);
    let d = 512usize;
    let rows = 40usize;
    // raw (pre-QDQ) rows: scales from 1e-7 to 100, every FP4 midpoint and both zeros
    let mut raw: Vec<u16> = Vec::with_capacity(rows * d);
    for r in 0..rows {
        let scale = [1e-7f32, 1e-3, 0.01, 1.0, 16.0, 100.0][r % 6];
        for i in 0..d {
            let v = match (r, i % 16) {
                (0..=5, j) => [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0][j] * scale,
                (6, j) if j < 8 => 0.0,
                (6, _) => -0.0,
                _ => rng.normal() * scale,
            };
            raw.push(bf16_from_f32(v));
        }
    }
    let qdq = dev(&raw);
    ok(unsafe { ds_fp4_qdq_e4m3(st.raw(), p(&qdq), (rows * d) as i64) });
    // pack: every row is its own compressed row (ratio 1, positions 0..rows)
    let pos: Vec<i32> = (0..rows as i32).collect();
    let (draw, dpos) = (dev(&raw), dev(&pos));
    let packed = DeviceBuffer::<u8>::zeroed(rows * 288).unwrap();
    ok(unsafe { ds_scatter_compressed_fp4(st.raw(), p(&draw), d as i64, p(&packed), p(&dpos), 1, rows as i32, d as i32, null(), 0) });
    let back = DeviceBuffer::<u16>::zeroed(rows * d).unwrap();
    ok(unsafe { ds_unpack_fp4_rows(st.raw(), p(&packed), p(&back), rows as i32) });
    st.synchronize().unwrap();
    let (want, got) = (qdq.download().unwrap(), back.download().unwrap());
    for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
        assert_eq!(a, b, "row {} [{}]: qdq {:#06x}, packed {:#06x}", i / d, i % d, a, b);
    }
    // attention over the QDQ'd bf16 rows and over the packed rows: the same bits
    let (m, h, ring_size, w, c) = (3usize, 40usize, 256usize, 128usize, 24usize);
    let q = rng.bf16_vec(m * h * d, 0.2);
    let ring = rng.bf16_vec(ring_size * d, 1.0);
    let positions = [60i32, 200, 300];
    let cidx: Vec<i32> = (0..m * c).map(|i| if i % 7 == 3 { -1 } else { ((i * 5) % rows) as i32 }).collect();
    let sink: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
    let scale = (d as f64).powf(-0.5) as f32;
    let (dq, dring, dp, dc, ds) = (dev(&q), dev(&ring), dev(&positions), dev(&cidx), dev(&sink));
    let wb = unsafe { ds_attn_work_bytes(m as i32, h as i32, (w + c) as i32) } as usize;
    let work = DeviceBuffer::<u8>::zeroed(wb).unwrap();
    let run = |ckv: *mut std::ffi::c_void, fp4: i32, prefill: bool| -> Vec<u16> {
        let out = DeviceBuffer::<u16>::zeroed(m * h * d).unwrap();
        ok(unsafe {
            if prefill {
                ds_attn_prefill(st.raw(), p(&dq), p(&dring), ring_size as i32, p(&dp), w as i32, null(), ckv, p(&dc), c as i32, p(&ds),
                                scale, p(&out), m as i32, h as i32, null(), 0, 0, null(), 32, fp4)
            } else {
                ds_attn_decode(st.raw(), p(&dq), p(&dring), ring_size as i32, p(&dp), w as i32, null(), ckv, p(&dc), c as i32, p(&ds),
                               scale, p(&out), m as i32, h as i32, null(), 0, 0, p(&work), wb as i64, null(), fp4)
            }
        });
        st.synchronize().unwrap();
        out.download().unwrap()
    };
    for prefill in [false, true] {
        assert_eq!(run(p(&qdq), 0, prefill), run(p(&packed), 1, prefill), "attention over packed rows (prefill {prefill})");
    }
}

// ------------------------------------------------------------------ compressor / engram / misc
#[test]
fn compress_pair_and_fp4_qdq() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(43);
    let d = 512usize;
    let v: Vec<Vec<f32>> = (0..4).map(|_| (0..d).map(|_| rng.normal()).collect()).collect();
    let (dka, dsa, dkb, dsb) = (dev(&v[0]), dev(&v[1]), dev(&v[2]), dev(&v[3]));
    let dout = DeviceBuffer::<u16>::zeroed(d).unwrap();
    ok(unsafe { ds_compress_pair(st.raw(), p(&dka), p(&dsa), p(&dkb), p(&dsb), p(&dout), d as i32) });
    st.synchronize().unwrap();
    let got = dout.download().unwrap();
    for i in 0..d {
        let (a, b) = (v[1][i], v[3][i]);
        let mx = a.max(b);
        let (ea, eb) = ((a - mx).exp(), (b - mx).exp());
        let den = ea + eb;
        let want = bf(v[0][i] * (ea / den) + v[2][i] * (eb / den));
        let g = f32_from_bf16(got[i]);
        assert!((g - want).abs() <= want.abs() * 2f32.powi(-7) + 1e-30, "pair[{i}] {g} vs {want}");
    }

    let x = rng.bf16_vec(4 * d, 1.5);
    let dx = dev(&x);
    ok(unsafe { ds_fp4_qdq_e4m3(st.raw(), p(&dx), (4 * d) as i64) });
    st.synchronize().unwrap();
    let got = dx.download().unwrap();
    for (gi, grp) in x.chunks(16).enumerate() {
        let vals: Vec<f32> = grp.iter().map(|&b| f32_from_bf16(b)).collect();
        let amax = vals.iter().fold(0f32, |a, v| a.max(v.abs())).max(6.0 * 2f32.powi(-9));
        let s = round_e4m3(amax / 6.0);
        for (i, &vv) in vals.iter().enumerate() {
            let t = (vv / s).clamp(-6.0, 6.0);
            let a = t.abs();
            let q = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
                .iter()
                .position(|&mid| a <= mid)
                .map(|i| [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0][i])
                .unwrap_or(6.0);
            let want = bf(q * t.signum() * if t == 0.0 { 0.0 } else { 1.0 } * s);
            assert_eq!(f32_from_bf16(got[gi * 16 + i]), want, "qdq group {gi} value {i}");
        }
    }
}

#[test]
fn engram_dequant_gate_embed_argmax() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(47);
    // dequant: exact
    let n_uniq = 5usize;
    let raw: Vec<u8> = (0..n_uniq)
        .flat_map(|_| {
            let mut row = rng.fp8_vec(256);
            row.extend((0..8).map(|_| 110 + (rng.next() % 20) as u8));
            row
        })
        .collect();
    let (tokens, cols) = (2usize, 24usize);
    let inv: Vec<i32> = (0..tokens * cols).map(|i| (i * 7 % n_uniq) as i32).collect();
    let (draw, dinv) = (dev(&raw), dev(&inv));
    let dout = DeviceBuffer::<u16>::zeroed(tokens * cols * 256).unwrap();
    ok(unsafe { ds_engram_dequant(st.raw(), p(&draw), p(&dinv), tokens as i32, cols as i32, p(&dout)) });
    st.synchronize().unwrap();
    let got = dout.download().unwrap();
    for (tc, &u) in inv.iter().enumerate() {
        let row = &raw[u as usize * 264..(u as usize + 1) * 264];
        for v in 0..256 {
            let want = bf(e4m3(row[v]) * 2f32.powi(row[256 + v / 32] as i32 - 127));
            assert_eq!(f32_from_bf16(got[tc * 256 + v]), want);
        }
    }

    // gate
    let (m, d, hc) = (2usize, 5120usize, 4usize);
    let h = rng.bf16_vec(m * hc * d, 1.0);
    let kv = rng.bf16_vec(m * (hc + 1) * d, 1.0);
    let weight: Vec<f32> = (0..hc * d).map(|_| rng.normal()).collect();
    let (dh, dkv, dwt) = (dev(&h), dev(&kv), dev(&weight));
    let eps = 1e-20f32;
    let dim_scale = (d as f64).powf(-0.5) as f32;
    ok(unsafe { ds_engram_gate(st.raw(), p(&dh), p(&dkv), p(&dwt), m as i32, d as i32, hc as i32, eps, dim_scale, null()) });
    st.synchronize().unwrap();
    let got = dh.download().unwrap();
    for r in 0..m {
        for i in 0..hc {
            let hr = &h[(r * hc + i) * d..(r * hc + i + 1) * d];
            let kr = &kv[(r * (hc + 1) + i) * d..(r * (hc + 1) + i + 1) * d];
            let vr = &kv[(r * (hc + 1) + hc) * d..(r * (hc + 1) + hc + 1) * d];
            let (mut sh, mut sk, mut dot) = (0f64, 0f64, 0f64);
            for c in 0..d {
                let (a, b) = (f32_from_bf16(hr[c]) as f64, f32_from_bf16(kr[c]) as f64);
                sh += a * a;
                sk += b * b;
                dot += a * weight[i * d + c] as f64 * b;
            }
            let rstd = (sh / d as f64 + eps as f64).powf(-0.5) * (sk / d as f64 + eps as f64).powf(-0.5);
            let x = dot * rstd * dim_scale as f64;
            let g = 1.0 / (1.0 + (-(x.abs().max(1e-6).sqrt().copysign(x))).exp());
            let want: Vec<f64> =
                (0..d).map(|c| f32_from_bf16(hr[c]) as f64 + g * f32_from_bf16(vr[c]) as f64).collect();
            assert_bf16_close(&got[(r * hc + i) * d..(r * hc + i + 1) * d], &want, "engram gate");
        }
    }

    // embed: exact copy into every hc stream
    let vocab = 50usize;
    let table = rng.bf16_vec(vocab * d, 1.0);
    let ids = [3i32, 49];
    let (dt, di, dh2) = (dev(&table), dev(&ids), DeviceBuffer::<u16>::zeroed(2 * hc * d).unwrap());
    ok(unsafe { ds_embed_hc(st.raw(), p(&di), p(&dt), p(&dh2), 2, d as i32, hc as i32) });
    st.synchronize().unwrap();
    let got = dh2.download().unwrap();
    for (r, &id) in ids.iter().enumerate() {
        for c in 0..hc {
            assert_eq!(&got[(r * hc + c) * d..(r * hc + c + 1) * d], &table[id as usize * d..(id as usize + 1) * d]);
        }
    }

    // argmax: first index of the maximum
    let n = 129_280usize;
    let mut logits = rng.bf16_vec(2 * n, 1.0);
    logits[777] = bf16_from_f32(50.0);
    logits[90_000] = bf16_from_f32(50.0); // a tie: the first index wins
    logits[n + 128_000] = bf16_from_f32(60.0);
    let (dl, da) = (dev(&logits), DeviceBuffer::<i32>::zeroed(2).unwrap());
    ok(unsafe { ds_argmax_bf16(st.raw(), p(&dl), n as i64, 2, n as i32, p(&da)) });
    st.synchronize().unwrap();
    assert_eq!(da.download().unwrap(), vec![777, 128_000]);
}

// ------------------------------------------------------------------ indexer
#[test]
fn index_scores_match_the_bf16_einsum_reference() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(53);
    let (t, n, h, dd) = (3usize, 300usize, 32usize, 128usize);
    let q = rng.bf16_vec(t * h * dd, 0.3);
    let k = rng.bf16_vec(n * dd, 0.3);
    let w: Vec<f32> = (0..t * h).map(|_| rng.unif()).collect();
    let clen = [100i32, 250, 300];
    let cand: Vec<u8> = (0..t * n).map(|i| ((i / 8) % 3 != 1) as u8).collect();
    let (dq, dk, dw, dc, dcand) = (dev(&q), dev(&k), dev(&w), dev(&clen), dev(&cand));
    for masked in [false, true] {
        let dout = DeviceBuffer::<u16>::zeroed(t * n).unwrap();
        ok(unsafe {
            ds_index_scores(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), if masked { p(&dcand) } else { null() },
                            n as i64, n as i32, p(&dout), n as i64, t as i32, null(), 0)
        });
        st.synchronize().unwrap();
        let got = dout.download().unwrap();
        for r in 0..t {
            for j in 0..n {
                let g = f32_from_bf16(got[r * n + j]);
                if j as i32 >= clen[r] || (masked && cand[r * n + j] == 0) {
                    assert!(g.is_infinite() && g < 0.0, "row {r} key {j} should be masked, got {g}");
                    continue;
                }
                let (mut sum, mut mag) = (0f64, 0f64);
                for hh in 0..h {
                    let dot: f64 = (0..dd)
                        .map(|c| f32_from_bf16(q[(r * h + hh) * dd + c]) as f64 * f32_from_bf16(k[j * dd + c]) as f64)
                        .sum();
                    let term = (bf(dot as f32).max(0.0) * w[r * h + hh]) as f64;
                    sum += term;
                    mag += term.abs() + 2f64.powi(-8) * (dot.abs() * w[r * h + hh] as f64);
                }
                assert!((g as f64 - sum).abs() <= mag * 2f64.powi(-7) + 1e-6, "score[{r}][{j}] {g} vs {sum}");
            }
        }
    }
}

/// The tensor-core scores against index_scores_kernel: masks exact, values within the dots'
/// rounding (a dot that crosses a bf16 boundary moves one head's term by an ulp), rows of two
/// lanes sharing a block, causal clen over a prefill-like step.
#[test]
fn index_scores_mma_matches_the_fma_kernel() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(61);
    let (t, n, h, dd) = (45usize, 700usize, 32usize, 128usize);
    let q = rng.bf16_vec(t * h * dd, 0.3);
    let k = rng.bf16_vec(2 * n * dd, 0.3);
    let w: Vec<f32> = (0..t * h).map(|_| rng.unif()).collect();
    let clen: Vec<i32> = (0..t).map(|r| (100 + 13 * r as i32).min(n as i32)).collect();
    // rows 20..30 read lane 1's keys
    let lanes: Vec<i32> = (0..t).map(|r| (20..30).contains(&r) as i32).collect();
    let cand: Vec<u8> = (0..t * n).map(|i| ((i / 8) % 3 != 1) as u8).collect();
    let (dq, dk, dw, dc, dl, dcand) = (dev(&q), dev(&k), dev(&w), dev(&clen), dev(&lanes), dev(&cand));
    for masked in [false, true] {
        let run = |mma: bool| -> Vec<u16> {
            let dout = DeviceBuffer::<u16>::zeroed(t * n).unwrap();
            let cm = if masked { p(&dcand) } else { null() };
            ok(unsafe {
                if mma {
                    ds_index_scores_mma(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), cm, n as i64, n as i32, p(&dout), n as i64,
                                        t as i32, p(&dl), (n * dd) as i64)
                } else {
                    ds_index_scores(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), cm, n as i64, n as i32, p(&dout), n as i64,
                                    t as i32, p(&dl), (n * dd) as i64)
                }
            });
            st.synchronize().unwrap();
            dout.download().unwrap()
        };
        let (want, got) = (run(false), run(true));
        let mut differ = 0;
        for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
            let (fa, fb) = (f32_from_bf16(a), f32_from_bf16(b));
            if fa.is_infinite() || fb.is_infinite() {
                assert_eq!(a, b, "mask differs at row {} key {}", i / n, i % n);
                continue;
            }
            if a != b {
                differ += 1;
                assert!((fa - fb).abs() <= 2f32.powi(-6) * fa.abs().max(fb.abs()) + 1e-4, "[{}][{}] {fa} vs {fb}", i / n, i % n);
            }
        }
        let live = want.iter().filter(|&&a| !f32_from_bf16(a).is_infinite()).count();
        assert!(live > 1000 && differ * 20 < live, "{differ} of {live} live scores differ");
    }
}

#[test]
fn topk_select_keeps_the_largest_lowest_index_ties_ascending() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(59);
    let (t, n, width) = (4usize, 5000usize, 1100usize);
    // coarse values force many exact ties at the threshold; some entries masked to -inf
    let s: Vec<u16> = (0..t * n)
        .map(|i| {
            if i % 7 == 3 {
                0xff80
            } else {
                bf16_from_f32(((rng.next() % 64) as f32 - 32.0) / 4.0)
            }
        })
        .collect();
    for (k, rows_n) in [(1024usize, n), (1024, 900), (37, n)] {
        let (ds, dout) = (dev(&s), DeviceBuffer::<i32>::zeroed(t * width).unwrap());
        ok(unsafe { ds_topk_select(st.raw(), p(&ds), n as i64, rows_n as i32, k as i32, p(&dout), width as i32, t as i32) });
        st.synchronize().unwrap();
        let got = dout.download().unwrap();
        for r in 0..t {
            let row = &s[r * n..r * n + rows_n];
            let mut order: Vec<usize> = (0..rows_n).filter(|&i| row[i] != 0xff80).collect();
            order.sort_by(|&a, &b| f32_from_bf16(row[b]).partial_cmp(&f32_from_bf16(row[a])).unwrap().then(a.cmp(&b)));
            let mut want: Vec<i32> = order.iter().take(k).map(|&i| i as i32).collect();
            want.sort_unstable();
            want.resize(width, -1);
            assert_eq!(&got[r * width..(r + 1) * width], &want[..], "row {r} k {k} n {rows_n}");
        }
    }
}

#[test]
fn candidate_blocks_force_the_last_block_and_set_whole_blocks() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(61);
    let (t, n, block, kb) = (2usize, 400usize, 8usize, 10usize);
    let s: Vec<u16> = (0..t * n).map(|_| bf16_from_f32(rng.normal())).collect();
    let clen = [400i32, 123];
    let nb = n / block;
    let (ds, dc) = (dev(&s), dev(&clen));
    let dbmax = DeviceBuffer::<u16>::zeroed(t * nb).unwrap();
    ok(unsafe { ds_candidate_blocks(st.raw(), p(&ds), n as i64, n as i32, block as i32, p(&dc), p(&dbmax), nb as i64, t as i32) });
    let dblocks = DeviceBuffer::<i32>::zeroed(t * kb).unwrap();
    ok(unsafe { ds_topk_select(st.raw(), p(&dbmax), nb as i64, nb as i32, kb as i32, p(&dblocks), kb as i32, t as i32) });
    let dcand = DeviceBuffer::<u8>::zeroed(t * n).unwrap();
    ok(unsafe { ds_candidate_set(st.raw(), p(&dblocks), kb as i32, block as i32, n as i32, p(&dcand), n as i64, t as i32) });
    st.synchronize().unwrap();
    let (bmax, blocks, cand) = (dbmax.download().unwrap(), dblocks.download().unwrap(), dcand.download().unwrap());
    for r in 0..t {
        let last = (clen[r] as usize - 1) / block;
        for b in 0..nb {
            let m = (b * block..(b + 1) * block).map(|i| f32_from_bf16(s[r * n + i])).fold(f32::NEG_INFINITY, f32::max);
            let want = if b == last { f32::INFINITY } else { m };
            assert_eq!(f32_from_bf16(bmax[r * nb + b]), bf(want), "bmax[{r}][{b}]");
        }
        let chosen = &blocks[r * kb..(r + 1) * kb];
        assert!(chosen.contains(&(last as i32)), "the block holding clen-1 is always kept");
        for j in 0..n {
            assert_eq!(cand[r * n + j] == 1, chosen.contains(&((j / block) as i32)), "cand[{r}][{j}]");
        }
    }
}

#[test]
fn candidate_lists_select_what_the_masked_range_selects() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(73);
    let (t, n, h, dd, block, kb, k) = (7usize, 3000usize, 32usize, 128usize, 8usize, 100usize, 64usize);
    let nb = n / block;
    let q = rng.bf16_vec(t * h * dd, 0.3);
    // 37 distinct keys repeat across the range: equal scores at the threshold, whose lowest
    // positions both paths must keep
    let base = rng.bf16_vec(37 * dd, 0.3);
    let k_all: Vec<u16> = (0..2 * n * dd).map(|i| base[(i / dd % 37) * dd + i % dd]).collect();
    let w: Vec<f32> = (0..t * h).map(|_| rng.unif()).collect();
    // full rows, partial last blocks, and rows with fewer visible blocks than the list holds
    let clen: Vec<i32> = vec![3000, 2999, 1234, 803, 200, 17, 2500];
    let lanes: Vec<i32> = (0..t).map(|r| (r % 3 == 1) as i32).collect();
    let (dq, dk, dw, dc, dl) = (dev(&q), dev(&k_all), dev(&w), dev(&clen), dev(&lanes));
    let ks = (n * dd) as i64;
    let full = DeviceBuffer::<u16>::zeroed(t * n).unwrap();
    ok(unsafe { ds_index_scores_mma(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), null(), 0, n as i32, p(&full), n as i64, t as i32, p(&dl), ks) });
    let dbmax = DeviceBuffer::<u16>::zeroed(t * nb).unwrap();
    ok(unsafe { ds_candidate_blocks(st.raw(), p(&full), n as i64, n as i32, block as i32, p(&dc), p(&dbmax), nb as i64, t as i32) });
    let dblocks = DeviceBuffer::<i32>::zeroed(t * kb).unwrap();
    ok(unsafe { ds_topk_select(st.raw(), p(&dbmax), nb as i64, nb as i32, kb as i32, p(&dblocks), kb as i32, t as i32) });
    // the masked range: every key scored, the list's blocks kept
    let dcand = DeviceBuffer::<u8>::zeroed(t * n).unwrap();
    ok(unsafe { ds_candidate_set(st.raw(), p(&dblocks), kb as i32, block as i32, n as i32, p(&dcand), n as i64, t as i32) });
    let masked = DeviceBuffer::<u16>::zeroed(t * n).unwrap();
    ok(unsafe { ds_index_scores_mma(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), p(&dcand), n as i64, n as i32, p(&masked), n as i64, t as i32, p(&dl), ks) });
    let (want, want_lim) = (DeviceBuffer::<i32>::zeroed(t * 512).unwrap(), DeviceBuffer::<i32>::zeroed(t * 512).unwrap());
    ok(unsafe { ds_topk_select(st.raw(), p(&masked), n as i64, n as i32, k as i32, p(&want), 512, t as i32) });
    ok(unsafe { ds_topk_select_lim(st.raw(), p(&masked), n as i64, n as i32, k as i32, p(&want_lim), 512, t as i32, p(&dc)) });
    // the list alone, in blocks of 3 list entries (a ragged last one) and of the serving 64
    for per_cta in [3, 64] {
        let cs = DeviceBuffer::<u16>::zeroed(t * kb * block).unwrap();
        ok(unsafe {
            ds_index_cand_scores(st.raw(), p(&dq), p(&dk), p(&dw), p(&dc), p(&dblocks), kb as i32, n as i32, p(&cs), (kb * block) as i64,
                                 t as i32, p(&dl), ks, per_cta)
        });
        let got = DeviceBuffer::<i32>::zeroed(t * 512).unwrap();
        ok(unsafe { ds_topk_select(st.raw(), p(&cs), (kb * block) as i64, (kb * block) as i32, k as i32, p(&got), 512, t as i32) });
        ok(unsafe { ds_cand_positions(st.raw(), p(&dblocks), kb as i32, p(&got), 512, t as i32) });
        st.synchronize().unwrap();
        let (blocks, m, c) = (dblocks.download().unwrap(), masked.download().unwrap(), cs.download().unwrap());
        for r in 0..t {
            for i in 0..kb * block {
                let b = blocks[r * kb + i / block];
                let j = b * block as i32 + (i % block) as i32;
                let want_bits = if b >= 0 && j < clen[r] { m[r * n + j as usize] } else { 0xff80 };
                assert_eq!(c[r * kb * block + i], want_bits, "row {r} column {i} (position {j}), per_cta {per_cta}");
            }
        }
        let (w0, w1, g) = (want.download().unwrap(), want_lim.download().unwrap(), got.download().unwrap());
        assert_eq!(w0, w1, "reading past clen changes no selection");
        assert_eq!(g, w0, "per_cta {per_cta}");
        assert!(g.chunks(512).filter(|r| r[k - 1] >= 0).count() >= 5 && g[5 * 512 + 16] >= 0 && g[5 * 512 + 17] == -1);
    }
}

// ------------------------------------------------------------------ graph-safe step plumbing
#[test]
fn ring_scatter_visible_lists_and_lut() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(67);
    let (t, d, ring) = (3usize, 64usize, 8usize);
    let src = rng.bf16_vec(t * d, 1.0);
    let pos = [6i32, 7, 8];
    let (dsrc, dpos, dring) = (dev(&src), dev(&pos), DeviceBuffer::<u16>::zeroed(ring * d).unwrap());
    ok(unsafe { ds_scatter_ring(st.raw(), p(&dsrc), p(&dring), ring as i32, p(&dpos), t as i32, d as i32, null(), 0) });
    let c = 6usize;
    let (dc, dl) = (DeviceBuffer::<i32>::zeroed(t * c).unwrap(), DeviceBuffer::<i32>::zeroed(t).unwrap());
    ok(unsafe { ds_visible(st.raw(), p(&dpos), t as i32, 2, c as i32, p(&dc), p(&dl)) });
    let lut: Vec<i32> = (0..10).map(|e| if e % 3 == 0 { -1 } else { 100 + e }).collect();
    let idx = [1i32, 2, 4, 8];
    let (dlut, didx, dslots) = (dev(&lut), dev(&idx), DeviceBuffer::<i32>::zeroed(4).unwrap());
    ok(unsafe { ds_lut_slots(st.raw(), p(&didx), p(&dlut), 4, p(&dslots), null()) });
    let (dlive, dslots2) = (dev(&[2i32]), DeviceBuffer::<i32>::zeroed(4).unwrap());
    ok(unsafe { ds_lut_slots(st.raw(), p(&didx), p(&dlut), 4, p(&dslots2), p(&dlive)) });
    st.synchronize().unwrap();
    assert_eq!(dslots2.download().unwrap(), vec![101, 102, -1, -1], "pairs past `live` are filler");
    let r = dring.download().unwrap();
    for (i, &ps) in pos.iter().enumerate() {
        let slot = ps as usize % ring;
        assert_eq!(&r[slot * d..(slot + 1) * d], &src[i * d..(i + 1) * d]);
    }
    assert_eq!(dl.download().unwrap(), vec![3, 4, 4]);
    let cidx = dc.download().unwrap();
    assert_eq!(&cidx[..c], &[0, 1, 2, -1, -1, -1]);
    assert_eq!(&cidx[2 * c..], &[0, 1, 2, 3, -1, -1]);
    assert_eq!(dslots.download().unwrap(), vec![101, 102, 104, 108]);
}

#[test]
fn device_compressor_pairs_pending_and_rollback_match_the_host_logic() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(71);
    let d = 32usize;
    let row = |rng: &mut Rng| -> Vec<f32> { (0..d).map(|_| rng.normal()).collect() };
    // device state: pending (kv, sc, flag) and the rollback memory
    let (pkv, psc, flag) = (DeviceBuffer::<f32>::zeroed(d).unwrap(), DeviceBuffer::<f32>::zeroed(d).unwrap(), DeviceBuffer::<i32>::zeroed(1).unwrap());
    let tmax = 6;
    let (mkv, msc) = (DeviceBuffer::<f32>::zeroed(tmax * d).unwrap(), DeviceBuffer::<f32>::zeroed(tmax * d).unwrap());
    let (bkv, bsc, bflag, mstart) = (DeviceBuffer::<f32>::zeroed(d).unwrap(), DeviceBuffer::<f32>::zeroed(d).unwrap(),
                                     DeviceBuffer::<i32>::zeroed(1).unwrap(), DeviceBuffer::<i32>::zeroed(1).unwrap());
    let pair = |ka: &[f32], sa: &[f32], kb: &[f32], sb: &[f32]| -> Vec<f32> {
        (0..d).map(|i| {
            let mx = sa[i].max(sb[i]);
            let (ea, eb) = ((sa[i] - mx).exp(), (sb[i] - mx).exp());
            bf(ka[i] * (ea / (ea + eb)) + kb[i] * (eb / (ea + eb)))
        }).collect()
    };
    // host mirror
    let mut h_pending: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut all_kv: Vec<Vec<f32>> = Vec::new();
    let mut all_sc: Vec<Vec<f32>> = Vec::new();
    let mut s = 0usize;
    for t in [3usize, 4] {
        let kv: Vec<Vec<f32>> = (0..t).map(|_| row(&mut rng)).collect();
        let sc: Vec<Vec<f32>> = (0..t).map(|_| row(&mut rng)).collect();
        let pos: Vec<i32> = (s..s + t).map(|x| x as i32).collect();
        let (dkv, dsc, dpos) = (dev(&kv.concat()), dev(&sc.concat()), dev(&pos));
        let out = DeviceBuffer::<u16>::zeroed(t * d).unwrap();
        ok(unsafe { ds_compress_rows(st.raw(), p(&dkv), p(&dsc), p(&pkv), p(&psc), p(&dpos), p(&out), t as i32, d as i32, null()) });
        let (sf, sn, sl) = (dev(&[0i32]), dev(&[t as i32]), dev(&[0i32]));
        ok(unsafe {
            ds_pending_update(st.raw(), p(&dkv), p(&dsc), p(&dpos), p(&sf), p(&sn), p(&sl), 1, p(&pkv), p(&psc), p(&flag),
                              p(&mkv), p(&msc), p(&bkv), p(&bsc), p(&bflag), p(&mstart), d as i32, tmax as i32)
        });
        st.synchronize().unwrap();
        let got = out.download().unwrap();
        for ti in 0..t {
            let ps = s + ti;
            if ps % 2 == 1 {
                let (ka, sa) = if ti > 0 { (kv[ti - 1].clone(), sc[ti - 1].clone()) } else { h_pending.clone().unwrap() };
                let want = pair(&ka, &sa, &kv[ti], &sc[ti]);
                let g: Vec<f32> = got[ti * d..(ti + 1) * d].iter().map(|&b| f32_from_bf16(b)).collect();
                for (x, y) in g.iter().zip(&want) {
                    assert!((x - y).abs() <= y.abs() * 2f32.powi(-7) + 1e-30, "pair at position {ps}: {x} vs {y}");
                }
            }
        }
        h_pending = if (s + t) % 2 == 1 { Some((kv[t - 1].clone(), sc[t - 1].clone())) } else { None };
        assert_eq!(flag.download().unwrap()[0], h_pending.is_some() as i32);
        all_kv.extend(kv);
        all_sc.extend(sc);
        s += t;
    }
    // positions 0..7 done; the last chunk was 3..7 (start 3). Roll back to n = 5: position 4
    // is unpaired, and its inputs are row 1 of the last chunk.
    for (n, want_valid, src_pos) in [(5usize, 1, Some(4usize)), (4, 0, None), (3, 1, Some(2))] {
        let dn = dev(&[n as i32]);
        ok(unsafe {
            ds_rollback_pending(st.raw(), p(&dn), null(), 1, p(&mkv), p(&msc), p(&mstart), p(&bkv), p(&bsc), p(&bflag),
                                p(&pkv), p(&psc), p(&flag), d as i32, tmax as i32)
        });
        st.synchronize().unwrap();
        assert_eq!(flag.download().unwrap()[0], want_valid, "rollback({n}) flag");
        if let Some(ps) = src_pos {
            assert_eq!(pkv.download().unwrap(), all_kv[ps], "rollback({n}) pending kv");
            assert_eq!(psc.download().unwrap(), all_sc[ps], "rollback({n}) pending sc");
        }
    }
}

#[test]
fn greedy_accept_and_flag_wait() {
    let Some(st) = setup() else { return };
    let am = [5i32, 7, 9, 4, 4, 4];
    let block = [1i32, 5, 7, 8, 9, 9];
    let pos = [100i32, 101, 102, 103, 104, 105];
    let (dam, db, dp, dout) = (dev(&am), dev(&block), dev(&pos), DeviceBuffer::<i32>::zeroed(4).unwrap());
    ok(unsafe { ds_greedy_accept(st.raw(), p(&dam), p(&db), 6, p(&dp), p(&dout)) });
    st.synchronize().unwrap();
    // drafts 5, 7 accepted (rows 0, 1 predicted them), row 2 predicts 9 != 8 -> bonus 9
    assert_eq!(dout.download().unwrap(), vec![2, 9, 103, 102]);

    let mut flag = tidelm_cuda::PinnedBuffer::<i32>::zeroed(1).unwrap();
    let err = DeviceBuffer::<i32>::zeroed(1).unwrap();
    flag[0] = 7;
    ok(unsafe { ds_wait_flag(st.raw(), flag.raw(), 7, 1_000_000_000, p(&err)) });
    st.synchronize().unwrap();
    assert_eq!(err.download().unwrap()[0], 0, "a set flag passes at once");
    ok(unsafe { ds_wait_flag(st.raw(), flag.raw(), 8, 2_000_000, p(&err)) });
    st.synchronize().unwrap();
    assert_eq!(err.download().unwrap()[0], 1, "an unset flag times out and says so");
}

// ------------------------------------------------------------------ tensor-core skinny GEMM
#[test]
fn mma_gemm_matches_reference_and_is_row_invariant_across_m() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(73);
    let (n, k) = (200usize, 1280usize); // N not a multiple of 64 rows per block
    let w = rng.fp8_vec(n * k);
    let lds = k / 32;
    let s: Vec<u8> = (0..n.div_ceil(32) * lds).map(|_| 118 + (rng.next() % 12) as u8).collect();
    let wb = rng.bf16_vec(n * k, 0.05);
    let (dw, ds, dwb) = (dev(&w), dev(&s), dev(&wb));
    // past 64 rows (prefill) the grid tiles M: every row must still be computed alike
    let x = rng.bf16_vec(300 * k, 1.0);
    let dx = dev(&x);
    let mut first_rows: Option<(Vec<u16>, Vec<u16>)> = None;
    let mut rows64: Option<(Vec<u16>, Vec<u16>)> = None;
    for m in [1usize, 6, 17, 24, 33, 64, 65, 200, 300] {
        let wf8 = |j: usize, kk: usize| e4m3(w[j * k + kk]) as f64 * e8m0_lin(s[(j / 32) * lds + kk / 32]) as f64;
        let wf16 = |j: usize, kk: usize| f32_from_bf16(wb[j * k + kk]) as f64;
        let (want8, mag8) = ref_linear_mag(&x[..m * k], wf8, m, n, k);
        let (want16, mag16) = ref_linear_mag(&x[..m * k], wf16, m, n, k);
        let (y8, y16) = (DeviceBuffer::<u16>::zeroed(m * n).unwrap(), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
        ok(unsafe {
            ds_mma_fp8(st.raw(), p(&dx), k as i64, 0, 0, p(&dw), p(&ds), lds as i64, m as i32, n as i32, k as i32, 1,
                       p(&y8), null(), n as i64, null())
        });
        ok(unsafe { ds_mma_bf16(st.raw(), p(&dx), k as i64, p(&dwb), m as i32, n as i32, k as i32, 1, p(&y16), null(), n as i64, null()) });
        st.synchronize().unwrap();
        let (g8, g16) = (y8.download().unwrap(), y16.download().unwrap());
        assert_bf16_accum(&g8, &want8, &mag8, &format!("mma fp8 M={m}"));
        assert_bf16_accum(&g16, &want16, &mag16, &format!("mma bf16 M={m}"));
        // row 0 must not depend on how many rows share the call
        match &first_rows {
            None => first_rows = Some((g8[..n].to_vec(), g16[..n].to_vec())),
            Some((a, b)) => {
                assert_eq!(&g8[..n], &a[..], "fp8 row 0 differs at M={m}");
                assert_eq!(&g16[..n], &b[..], "bf16 row 0 differs at M={m}");
            }
        }
        // nor rows 0..64 on whether 64 or 300 rows share it (one 128-row tile spans them)
        if m == 64 {
            rows64 = Some((g8.clone(), g16.clone()));
        } else if m > 64 {
            let (a, b) = rows64.as_ref().unwrap();
            assert_eq!(&g8[..64 * n], &a[..], "fp8 rows 0..64 differ at M={m}");
            assert_eq!(&g16[..64 * n], &b[..], "bf16 rows 0..64 differ at M={m}");
        }
    }
    // split-K into fp32 partials
    let (m, splits) = (24usize, 4usize);
    let want = ref_linear(&x[..m * k], |j, kk| e4m3(w[j * k + kk]) as f64 * e8m0_lin(s[(j / 32) * lds + kk / 32]) as f64, m, n, k);
    let (dpart, dy) = (DeviceBuffer::<f32>::zeroed(splits * m * n).unwrap(), DeviceBuffer::<f32>::zeroed(m * n).unwrap());
    ok(unsafe {
        ds_mma_fp8(st.raw(), p(&dx), k as i64, 0, 0, p(&dw), p(&ds), lds as i64, m as i32, n as i32, k as i32, splits as i32,
                   null(), null(), n as i64, p(&dpart))
    });
    ok(unsafe { ds_splits_reduce(st.raw(), p(&dpart), splits as i32, m as i32, n as i32, null(), p(&dy), n as i64) });
    st.synchronize().unwrap();
    assert_f32_close(&dy.download().unwrap(), &want, 1e-5, "mma split-K");
}

#[test]
fn mma_grouped_reads_each_groups_slice() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(79);
    // rows per group must be a multiple of the block's rows (the model's wo_a groups are 1024)
    let (g, r, k, m) = (4usize, 256usize, 512usize, 20usize);
    let n = g * r;
    let w = rng.fp8_vec(n * k);
    let lds = k / 32;
    let s: Vec<u8> = (0..(n / 32) * lds).map(|_| 120 + (rng.next() % 8) as u8).collect();
    let x = rng.bf16_vec(m * g * k, 1.0);
    let (mut want, mut mag) = (vec![0f64; m * n], vec![0f64; m * n]);
    for i in 0..m {
        for j in 0..n {
            let grp = j / r;
            for kk in 0..k {
                let t = f32_from_bf16(x[(i * g + grp) * k + kk]) as f64 * e4m3(w[j * k + kk]) as f64
                    * e8m0_lin(s[(j / 32) * lds + kk / 32]) as f64;
                want[i * n + j] += t;
                mag[i * n + j] += t.abs();
            }
        }
    }
    let (dx, dw, ds, dy) = (dev(&x), dev(&w), dev(&s), DeviceBuffer::<u16>::zeroed(m * n).unwrap());
    ok(unsafe {
        ds_mma_fp8(st.raw(), p(&dx), (g * k) as i64, k as i64, r as i32, p(&dw), p(&ds), lds as i64, m as i32, n as i32,
                   k as i32, 1, p(&dy), null(), n as i64, null())
    });
    st.synchronize().unwrap();
    assert_bf16_accum(&dy.download().unwrap(), &want, &mag, "mma grouped");
}


// ------------------------------------------------------------------ lanes
/// Two lanes' rows in one call must compute exactly what each lane computes alone, and
/// write only its own lane's caches.
#[test]
fn lane_rows_read_and_write_only_their_own_caches() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(83);
    let (h, d, ring, w, n_ckv) = (8usize, 512usize, 256usize, 128usize, 32usize);
    let lanes = 2usize;
    let rings = rng.bf16_vec(lanes * ring * d, 1.0);
    let ckvs = rng.bf16_vec(lanes * n_ckv * d, 1.0);
    let sink: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
    let scale = (d as f64).powf(-0.5) as f32;
    // rows: lane 1 at position 40, lane 0 at 7 and 8 (lane order need not follow row order)
    let row_lane = [1i32, 0, 0];
    let pos = [40i32, 7, 8];
    let c = 4usize;
    let cidx: Vec<i32> = vec![0, 1, 2, 3, 0, 1, -1, -1, 0, 1, 2, -1];
    let q = rng.bf16_vec(3 * h * d, 0.2);
    let (dq, drings, dckvs, dsink, dl, dp, dc) = (dev(&q), dev(&rings), dev(&ckvs), dev(&sink), dev(&row_lane), dev(&pos), dev(&cidx));
    let both = DeviceBuffer::<u16>::zeroed(3 * h * d).unwrap();
    // the split-key kernel: a row's bits must not depend on the rows beside it
    let wb = unsafe { ds_attn_work_bytes(3, h as i32, (w + c) as i32) } as usize;
    let work = DeviceBuffer::<u8>::zeroed(wb).unwrap();
    ok(unsafe {
        ds_attn_decode(st.raw(), p(&dq), p(&drings), ring as i32, p(&dp), w as i32, null(), p(&dckvs), p(&dc), c as i32, p(&dsink),
                       scale, p(&both), 3, h as i32, p(&dl), (ring * d) as i64, (n_ckv * d) as i64, p(&work), wb as i64, null(), 0)
    });
    st.synchronize().unwrap();
    let both = both.download().unwrap();
    for (row, &ln) in row_lane.iter().enumerate() {
        let ln = ln as usize;
        let (dq1, dr1, dk1, dp1, dc1) = (dev(&q[row * h * d..(row + 1) * h * d]), dev(&rings[ln * ring * d..(ln + 1) * ring * d]),
            dev(&ckvs[ln * n_ckv * d..(ln + 1) * n_ckv * d]), dev(&pos[row..row + 1]), dev(&cidx[row * c..(row + 1) * c]));
        let one = DeviceBuffer::<u16>::zeroed(h * d).unwrap();
        ok(unsafe {
            ds_attn_decode(st.raw(), p(&dq1), p(&dr1), ring as i32, p(&dp1), w as i32, null(), p(&dk1), p(&dc1), c as i32, p(&dsink),
                           scale, p(&one), 1, h as i32, null(), 0, 0, p(&work), wb as i64, null(), 0)
        });
        st.synchronize().unwrap();
        assert_eq!(&both[row * h * d..(row + 1) * h * d], &one.download().unwrap()[..], "attention row {row} (lane {ln})");
    }

    // ring scatter: each row lands in its own lane's ring only
    let src = rng.bf16_vec(3 * d, 1.0);
    let (dsrc, dring2) = (dev(&src), DeviceBuffer::<u16>::zeroed(lanes * ring * d).unwrap());
    ok(unsafe { ds_scatter_ring(st.raw(), p(&dsrc), p(&dring2), ring as i32, p(&dp), 3, d as i32, p(&dl), (ring * d) as i64) });
    st.synchronize().unwrap();
    let r2 = dring2.download().unwrap();
    for (row, (&ln, &ps)) in row_lane.iter().zip(&pos).enumerate() {
        let at = ln as usize * ring * d + (ps as usize % ring) * d;
        assert_eq!(&r2[at..at + d], &src[row * d..(row + 1) * d]);
    }
    let written: usize = r2.chunks(d).filter(|r| r.iter().any(|&x| x != 0)).count();
    assert_eq!(written, 3, "nothing else in either ring is touched");

    // compressor: a lane's first row pairs with that lane's pending, never the other lane's
    let dd = 32usize;
    let kv: Vec<f32> = (0..3 * dd).map(|_| rng.normal()).collect();
    let sc: Vec<f32> = (0..3 * dd).map(|_| rng.normal()).collect();
    let pkv: Vec<f32> = (0..lanes * dd).map(|_| rng.normal()).collect();
    let psc: Vec<f32> = (0..lanes * dd).map(|_| rng.normal()).collect();
    // lane 1 at position 41 (odd: pairs with its pending), lane 0 at 7 (odd: pending) and 8
    let pos_c = [41i32, 7, 8];
    let (dkv, dsc, dpkv, dpsc, dpc) = (dev(&kv), dev(&sc), dev(&pkv), dev(&psc), dev(&pos_c));
    let out = DeviceBuffer::<u16>::zeroed(3 * dd).unwrap();
    ok(unsafe { ds_compress_rows(st.raw(), p(&dkv), p(&dsc), p(&dpkv), p(&dpsc), p(&dpc), p(&out), 3, dd as i32, p(&dl)) });
    st.synchronize().unwrap();
    let got = out.download().unwrap();
    let pair = |ka: &[f32], sa: &[f32], kb: &[f32], sb: &[f32]| -> Vec<u16> {
        (0..dd).map(|i| {
            let mx = sa[i].max(sb[i]);
            let (ea, eb) = ((sa[i] - mx).exp(), (sb[i] - mx).exp());
            bf16_from_f32(ka[i] * (ea / (ea + eb)) + kb[i] * (eb / (ea + eb)))
        }).collect()
    };
    let close = |a: &[u16], b: &[u16]| a.iter().zip(b).all(|(&x, &y)| (f32_from_bf16(x) - f32_from_bf16(y)).abs() <= f32_from_bf16(y).abs() * 2f32.powi(-7) + 1e-30);
    assert!(close(&got[..dd], &pair(&pkv[dd..], &psc[dd..], &kv[..dd], &sc[..dd])), "lane 1 pairs with its own pending");
    assert!(close(&got[dd..2 * dd], &pair(&pkv[..dd], &psc[..dd], &kv[dd..2 * dd], &sc[dd..2 * dd])), "lane 0 pairs with its own pending");
}

/// Per-lane compressor state: segments of two lanes in one launch (plus an empty slot) leave
/// each lane's pending, rollback memory and flag exactly as two separate launches would, and a
/// per-entry rollback restores each lane from its own memory.
#[test]
fn pending_update_and_rollback_per_lane_segment() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(89);
    let (d, lanes, mem_rows) = (32usize, 3usize, 8usize);
    let z = |n: usize| DeviceBuffer::<f32>::zeroed(n).unwrap();
    let zi = |n: usize| DeviceBuffer::<i32>::zeroed(n).unwrap();
    struct St { pkv: DeviceBuffer<f32>, psc: DeviceBuffer<f32>, flag: DeviceBuffer<i32>, mkv: DeviceBuffer<f32>,
                msc: DeviceBuffer<f32>, bkv: DeviceBuffer<f32>, bsc: DeviceBuffer<f32>, bflag: DeviceBuffer<i32>,
                mstart: DeviceBuffer<i32> }
    let mk = || St { pkv: z(lanes * d), psc: z(lanes * d), flag: zi(lanes), mkv: z(lanes * mem_rows * d),
                     msc: z(lanes * mem_rows * d), bkv: z(lanes * d), bsc: z(lanes * d), bflag: zi(lanes), mstart: zi(lanes) };
    let (both, apart) = (mk(), mk());
    // rows 0..3: lane 2 at positions 10..13 (ends unpaired); rows 3..5: lane 0 at 4..6 (paired)
    let kv: Vec<f32> = (0..5 * d).map(|_| rng.normal()).collect();
    let sc: Vec<f32> = (0..5 * d).map(|_| rng.normal()).collect();
    let pos = [10i32, 11, 12, 4, 5];
    let (dkv, dsc, dpos) = (dev(&kv), dev(&sc), dev(&pos));
    let update = |s: &St, first: &[i32], count: &[i32], lane: &[i32]| {
        let (f, c, l) = (dev(first), dev(count), dev(lane));
        ok(unsafe {
            ds_pending_update(st.raw(), p(&dkv), p(&dsc), p(&dpos), p(&f), p(&c), p(&l), first.len() as i32, p(&s.pkv),
                              p(&s.psc), p(&s.flag), p(&s.mkv), p(&s.msc), p(&s.bkv), p(&s.bsc), p(&s.bflag), p(&s.mstart),
                              d as i32, mem_rows as i32)
        });
        st.synchronize().unwrap();
    };
    update(&both, &[0, 3, 0], &[3, 2, 0], &[2, 0, 1]);
    update(&apart, &[0], &[3], &[2]);
    update(&apart, &[3], &[2], &[0]);
    let dl = |b: &DeviceBuffer<f32>| b.download().unwrap();
    let dli = |b: &DeviceBuffer<i32>| b.download().unwrap();
    assert_eq!(dli(&both.flag), vec![0, 0, 1], "lane 2 ends unpaired, lane 0 paired, lane 1 untouched");
    assert_eq!(dli(&both.mstart), vec![4, 0, 10]);
    assert_eq!(&dl(&both.pkv)[2 * d..], &kv[2 * d..3 * d], "lane 2's pending is its last row");
    for (a, b) in [(&both.pkv, &apart.pkv), (&both.psc, &apart.psc), (&both.mkv, &apart.mkv), (&both.msc, &apart.msc),
                   (&both.bkv, &apart.bkv), (&both.bsc, &apart.bsc)] {
        assert_eq!(dl(a), dl(b));
    }
    assert_eq!(dli(&both.flag), dli(&apart.flag));
    assert_eq!(dli(&both.bflag), dli(&apart.bflag));
    // roll lane 2 back to 12 (even: no pending) and lane 0 back to 5 (odd: position 4 = its row 0)
    let (dn, dlanes) = (dev(&[12i32, 5]), dev(&[2i32, 0]));
    ok(unsafe {
        ds_rollback_pending(st.raw(), p(&dn), p(&dlanes), 2, p(&both.mkv), p(&both.msc), p(&both.mstart), p(&both.bkv),
                            p(&both.bsc), p(&both.bflag), p(&both.pkv), p(&both.psc), p(&both.flag), d as i32, mem_rows as i32)
    });
    st.synchronize().unwrap();
    assert_eq!(dli(&both.flag), vec![1, 0, 0]);
    assert_eq!(&dl(&both.pkv)[..d], &kv[3 * d..4 * d], "lane 0's pending restored from its own memory");
    assert_eq!(&dl(&both.psc)[..d], &sc[3 * d..4 * d]);
}

// ------------------------------------------------------------------ tensor-core FP4 MoE
/// The tensor-core MoE kernels against the bm16 kernels they stand in for: same rounding
/// points, so outputs agree to a bf16 ulp or two of the summation-order difference; and a
/// pair's output must not depend on which pairs share its step.
#[test]
fn moe_mma_matches_bm16_and_is_row_invariant() {
    use tidelm_kernels::fp4;
    let Some(st) = setup() else { return };
    let mut rng = Rng(97);
    let (slots, inter, dim, t, topk) = (8usize, 256usize, 512usize, 20usize, 4usize);
    let p_all = t * topk;
    let bytes = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| (rng.next() & 0xff) as u8).collect() };
    let scales = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| 119 + (rng.next() % 6) as u8).collect() };
    let (w1, w3) = (bytes(&mut rng, slots * inter * dim / 2), bytes(&mut rng, slots * inter * dim / 2));
    let (s1, s3) = (scales(&mut rng, slots * inter * dim / 32), scales(&mut rng, slots * inter * dim / 32));
    let w2 = bytes(&mut rng, slots * dim * inter / 2);
    let s2 = scales(&mut rng, slots * dim * inter / 32);
    let x = rng.bf16_vec(t * dim, 1.0);
    // distinct experts per token
    let mut keys = Vec::new();
    for _ in 0..t {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < topk {
            let e = (rng.next() % slots as u64) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        keys.extend(picked);
    }
    let rw: Vec<f32> = (0..p_all).map(|_| 0.2 + (rng.next() % 1000) as f32 / 1000.0).collect();
    let (dw1, dw3, ds1, ds3, dw2, ds2, dx, drw) = (dev(&w1), dev(&w3), dev(&s1), dev(&s3), dev(&w2), dev(&s2), dev(&x), dev(&rw));
    let limit = 10.0f32;
    // `h_in`: feed the down kernel this h instead of the up kernel's
    let run = |keys: &[i32], tt: usize, mma: bool, h_in: Option<&[u16]>| -> (Vec<u16>, Vec<f32>) {
        let pairs = keys.len();
        let dk = dev(keys);
        let (bs, bp, br) = (DeviceBuffer::<i32>::zeroed(pairs).unwrap(), DeviceBuffer::<i32>::zeroed(pairs * 16).unwrap(),
                            DeviceBuffer::<i32>::zeroed(pairs * 16).unwrap());
        let h = DeviceBuffer::<u16>::zeroed(pairs * inter).unwrap();
        let parts = DeviceBuffer::<f32>::zeroed(pairs * dim).unwrap();
        ok(unsafe { fp4::fp4_moe_cuda_route_small(st.raw(), p(&dk), p(&bs), p(&bp), p(&br), pairs as i32, topk as i32) });
        let h_down = match h_in {
            Some(v) => dev(v),
            None => DeviceBuffer::<u16>::zeroed(1).unwrap(),
        };
        if mma {
            ok(unsafe {
                ds_moe_up_mma(st.raw(), p(&dx), dim as i64, p(&dw1), p(&ds1), p(&dw3), p(&ds3), p(&h), inter as i64, p(&drw),
                              p(&bs), p(&br), pairs as i32, inter as i32, dim as i32, limit, -1, 16)
            });
            let hd = if h_in.is_some() { &h_down } else { &h };
            ok(unsafe {
                ds_moe_down_mma(st.raw(), p(hd), inter as i64, p(&dw2), p(&ds2), p(&parts), dim as i64, p(&bs), p(&bp),
                                pairs as i32, dim as i32, inter as i32, topk as i32, tt as i32, -1, 0, 1, 16)
            });
        } else {
            ok(unsafe {
                fp4::fp4_moe_cuda_up_v2(st.raw(), p(&dx), p(&dw1), p(&ds1), p(&dw3), p(&ds3), p(&h), p(&drw), p(&bs), p(&br),
                                        dim as i64, inter as i64, limit, topk as i32, inter as i32, dim as i32, pairs as i32, -1)
            });
            let hd = if h_in.is_some() { &h_down } else { &h };
            ok(unsafe {
                fp4::fp4_moe_cuda_down_v2(st.raw(), p(hd), p(&dw2), p(&ds2), p(&parts), p(&bs), p(&bp), inter as i64,
                                          dim as i64, topk as i32, dim as i32, inter as i32, tt as i32, pairs as i32, -1, 0, 1)
            });
        }
        st.synchronize().unwrap();
        (h.download().unwrap(), parts.download().unwrap())
    };
    let (h_ref, parts_ref) = run(&keys, t, false, None);
    let (h_mma, parts_mma) = run(&keys, t, true, None);
    let (_, parts_mma_same_h) = run(&keys, t, true, Some(&h_ref));
    let close = |a: f32, b: f32, scale: f32| (a - b).abs() <= 2f32.powi(-6) * a.abs().max(b.abs()) + 1e-3 * scale;
    let hmax = h_ref.iter().map(|&v| f32_from_bf16(v).abs()).fold(0f32, f32::max);
    let bad_h = h_ref.iter().zip(&h_mma).filter(|(&a, &b)| !close(f32_from_bf16(a), f32_from_bf16(b), hmax)).count();
    assert!(hmax > 0.0 && bad_h == 0, "up: {bad_h} of {} values outside bf16 accumulation tolerance (max |h| {hmax})", h_ref.len());
    // down from the same h on both sides isolates the down kernel
    let pmax = parts_ref.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let bad_p = parts_ref.iter().zip(&parts_mma_same_h).filter(|(&a, &b)| !close(a, b, pmax)).count();
    assert!(pmax > 0.0 && bad_p == 0, "down: {bad_p} of {} values outside tolerance", parts_ref.len());
    // end to end, each side's own up feeding its down
    let bad_e2e = parts_ref.iter().zip(&parts_mma).filter(|(&a, &b)| !close(a, b, pmax)).count();
    assert!(bad_e2e == 0, "up + down: {bad_e2e} of {} values outside tolerance", parts_ref.len());
    // token 0 alone: its pairs (0..topk) get the same bits as in the full step
    let (h1, parts1) = run(&keys[..topk], 1, true, None);
    assert_eq!(&h1[..], &h_mma[..topk * inter], "up output of a pair depends on the other pairs");
    for k in 0..topk {
        // parts rows are (k, token): row k * ntok + 0
        assert_eq!(&parts1[k * dim..(k + 1) * dim], &parts_mma[(k * t) * dim..(k * t + 1) * dim], "down row k={k}");
    }
}

/// The host reference for ds_nucleus: f64 softmax of x / T over the whole row, sorted by
/// (value desc, id asc), kept while the mass before a token is < top_p, at most k tokens.
/// Returns (ids, renormalized probs, whole nucleus, the cut's margin |excl - top_p|).
fn ref_nucleus(x: &[f32], t: f32, top_p: f32, k: usize) -> (Vec<u32>, Vec<f64>, bool, f64) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = x.iter().map(|&v| (((v - m) / t) as f64).exp()).collect();
    let z: f64 = e.iter().sum();
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[b].partial_cmp(&x[a]).unwrap().then(a.cmp(&b)));
    let (mut ids, mut ps, mut cum, mut margin) = (Vec::new(), Vec::new(), 0f64, f64::INFINITY);
    let mut whole = false;
    for &i in &idx {
        if cum >= top_p as f64 {
            // the cut: the mass before this token, and before the last one kept
            margin = (cum - top_p as f64).min(top_p as f64 - (cum - ps.last().unwrap_or(&0.0)));
            whole = true;
            break;
        }
        if ids.len() == k {
            break;
        }
        ids.push(i as u32);
        ps.push(e[i] / z);
        cum += e[i] / z;
    }
    let s: f64 = ps.iter().sum();
    (ids, ps.iter().map(|p| p / s).collect(), whole, margin)
}

#[test]
fn nucleus_matches_the_sorted_softmax_reference() {
    let Some(st) = setup() else { return };
    let cap = unsafe { ds_nucleus_cap() } as usize;
    let mut rng = Rng(0x5eed_1234);
    // (rows of a, rows of b or none, N, K, temperatures, top_ps)
    let v = 129_280usize;
    struct Case {
        a: Vec<f32>,
        b: Option<Vec<f32>>,
        n: usize,
        k: usize,
        t: Vec<f32>,
        tp: Vec<f32>,
        what: &'static str,
    }
    let normal = |rng: &mut Rng, n: usize, s: f32| (0..n).map(|_| bf(rng.normal() * s)).collect::<Vec<f32>>();
    let mut cases = Vec::new();
    {
        // the target: sampled rows at several shapes, a greedy row, top_p 1
        let mut a = Vec::new();
        a.extend(normal(&mut rng, v, 3.0)); // ordinary
        let mut peak = normal(&mut rng, v, 1.0);
        peak[77_777] = 40.0;
        a.extend(peak); // a sure token
        a.extend(normal(&mut rng, v, 0.05)); // flat: the nucleus outgrows the cap
        a.extend(normal(&mut rng, v, 3.0)); // greedy
        a.extend(normal(&mut rng, v, 2.0)); // top_p 1
        let ties: Vec<f32> = (0..v).map(|_| (rng.normal() * 2.0).round() / 2.0).collect();
        a.extend(ties); // exact ties at every value, ordered by id
        let crowd: Vec<f32> = (0..v).map(|_| ((rng.normal() * 2.0).round() / 2.0).min(4.0)).collect();
        a.extend(crowd); // ~3,000 tokens tied at the top: cut short
        cases.push(Case { a, b: None, n: v, k: cap, t: vec![0.6, 0.6, 0.6, 0.0, 0.8, 0.25, 1.0],
                          tp: vec![0.95, 0.95, 0.95, 0.95, 1.0, 0.9, 0.9], what: "target" });
    }
    {
        // the drafter: logits + a markov bias, K = 512 (DRAFT_NUCLEUS_K)
        let a: Vec<f32> = (0..3).flat_map(|_| normal(&mut rng, v, 2.5)).collect();
        let b: Vec<f32> = (0..3).flat_map(|_| normal(&mut rng, v, 1.5)).collect();
        cases.push(Case { a, b: Some(b), n: v, k: 512, t: vec![0.6, 1.5, 0.0], tp: vec![0.95, 0.99, 0.95], what: "draft" });
    }
    {
        // a row length off the 16-byte path
        let a: Vec<f32> = (0..2).flat_map(|_| normal(&mut rng, 1001, 2.0)).collect();
        cases.push(Case { a, b: None, n: 1001, k: 64, t: vec![0.7, 0.3], tp: vec![0.9, 0.5], what: "unaligned" });
    }
    for c in &cases {
        let rows = c.t.len();
        let a16: Vec<u16> = c.a.iter().map(|&x| bf16_from_f32(x)).collect();
        let b16: Option<Vec<u16>> = c.b.as_ref().map(|b| b.iter().map(|&x| bf16_from_f32(x)).collect());
        let (da, db) = (dev(&a16), b16.as_ref().map(|b| dev(b)));
        let us: Vec<f32> = (0..rows).map(|_| rng.unif()).collect();
        let (dt, dtp, du) = (dev(&c.t), dev(&c.tp), dev(&us));
        let ids = DeviceBuffer::<i32>::zeroed(rows * c.k).unwrap();
        let probs = DeviceBuffer::<f32>::zeroed(rows * c.k).unwrap();
        let cnt = DeviceBuffer::<i32>::zeroed(rows).unwrap();
        let tok = DeviceBuffer::<i32>::zeroed(rows).unwrap();
        ok(unsafe {
            ds_nucleus(st.raw(), p(&da), c.n as i64, db.as_ref().map_or(null(), |b| p(b)), c.n as i64, rows as i32, c.n as i32, p(&dt),
                       p(&dtp), p(&du), c.k as i32, p(&ids), p(&probs), c.k as i64, p(&cnt), p(&tok))
        });
        st.synchronize().unwrap();
        let (ids, probs, cnt, tok) = (ids.download().unwrap(), probs.download().unwrap(), cnt.download().unwrap(), tok.download().unwrap());
        for r in 0..rows {
            let x: Vec<f32> = (0..c.n).map(|i| c.a[r * c.n + i] + c.b.as_ref().map_or(0.0, |b| b[r * c.n + i])).collect();
            let what = format!("{} row {r}", c.what);
            if c.t[r] <= 0.0 {
                let am = (0..c.n).fold(0, |b, i| if x[i] > x[b] { i } else { b });
                assert_eq!((cnt[r], ids[r * c.k], tok[r], probs[r * c.k]), (1, am as i32, am as i32, 1.0), "{what}: greedy");
                continue;
            }
            let (rid, rp, whole, margin) = ref_nucleus(&x, c.t[r], c.tp[r], c.k);
            let n = cnt[r].unsigned_abs() as usize;
            assert!(margin > 1e-6, "{what}: the test row's cut is too close to call ({margin})");
            assert_eq!(cnt[r] > 0, whole, "{what}: whole-nucleus flag (cnt {}, reference {} tokens)", cnt[r], rid.len());
            // whole: the nucleus itself; cut short: a prefix of it (all of it when K binds),
            // renormalized - a distribution to draw from either way
            let got: Vec<u32> = ids[r * c.k..r * c.k + n].iter().map(|&i| i as u32).collect();
            let q: Vec<f64> = probs[r * c.k..r * c.k + n].iter().map(|&x| x as f64).collect();
            if whole {
                assert_eq!(got, rid, "{what}: nucleus ids");
                for j in 0..n {
                    assert!((q[j] - rp[j]).abs() <= 1e-5 * rp[j] + 1e-9, "{what}: prob {j}: {} vs {}", q[j], rp[j]);
                }
            } else {
                assert!(n >= 1 && n <= rid.len(), "{what}: {n} tokens of a {}-token nucleus", rid.len());
                assert_eq!(got, rid[..n], "{what}: cut-short ids are the nucleus' first {n}");
                assert!(n == c.k || c.what != "draft" || rid.len() < c.k, "{what}: the drafter's K-cap");
            }
            let s: f64 = q.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "{what}: the distribution sums to {s}");
            // the draw: the first token whose running mass passes u
            let mut acc = 0.0;
            let want = (0..n).find(|&j| {
                acc += q[j];
                acc > us[r] as f64
            }).unwrap_or(n - 1);
            assert_eq!(tok[r], got[want] as i32, "{what}: draw at u = {}", us[r]);
            eprintln!("{what}: {n} tokens{}", if cnt[r] < 0 { " (cut short)" } else { "" });
        }
    }
}

/// engine/expert_topp.py::keep_mask on one row: shares w / sum, stable order by share
/// descending, kept while (running - share) < topp, the first min_k always.
fn ref_topp_keep(w: &[f32], topp: f32, min_k: usize) -> Vec<bool> {
    let s: f32 = w.iter().sum();
    let f: Vec<f32> = w.iter().map(|x| x / s).collect();
    let mut ord: Vec<usize> = (0..w.len()).collect();
    ord.sort_by(|&a, &b| f[b].partial_cmp(&f[a]).unwrap());
    let mut keep = vec![false; w.len()];
    let mut run = 0f32;
    for (j, &k) in ord.iter().enumerate() {
        run += f[k];
        keep[k] = j < min_k || (run - f[k]) < topp;
    }
    keep
}

#[test]
fn expert_topp_drops_the_low_share_tail_of_decode_rows() {
    let Some(st) = setup() else { return };
    let (t, k, e) = (64usize, 6usize, 384i32);
    let mut rng = Rng(0x70_9917);
    let mut w: Vec<f32> = (0..t * k).map(|_| 0.05 + rng.unif()).collect();
    // ties between picks, and one dominant pick
    w[k..2 * k].copy_from_slice(&[0.3, 0.3, 0.2, 0.2, 0.1, 0.1]);
    w[2 * k..3 * k].copy_from_slice(&[5.0, 0.1, 0.1, 0.1, 0.1, 0.1]);
    let idx: Vec<i32> = (0..t * k).map(|i| (i * 7 % 384) as i32).collect();
    let rows: Vec<i32> = (0..t).map(|r| (r % 5 != 4) as i32).collect();
    let (di, dw, dr) = (dev(&idx), dev(&w), dev(&rows));
    ok(unsafe { ds_expert_topp(st.raw(), p(&di), p(&dw), t as i32, k as i32, 0.9, 3, e, p(&dr)) });
    st.synchronize().unwrap();
    let (gi, gw) = (di.download().unwrap(), dw.download().unwrap());
    let mut dropped = 0;
    for r in 0..t {
        let keep = if rows[r] != 0 { ref_topp_keep(&w[r * k..(r + 1) * k], 0.9, 3) } else { vec![true; k] };
        for j in 0..k {
            let i = r * k + j;
            if keep[j] {
                assert_eq!((gi[i], gw[i]), (idx[i], w[i]), "row {r} pick {j}: kept picks keep their expert and weight");
            } else {
                assert_eq!((gi[i], gw[i]), (e, 0.0), "row {r} pick {j}: dropped");
                dropped += 1;
            }
        }
    }
    assert!(dropped > 0, "the test drops nothing");
    // row 2: the dominant pick holds > 0.9 alone, min_k still keeps three
    assert_eq!(gw[2 * k + 3..3 * k], [0.0, 0.0, 0.0]);
}

/// ds_route_large over a prefill-sized step: the tensor-core MoE through its blocks gives every
/// pair the bits it gets in a decode-sized step routed by route_small (40-pair slices), and the
/// blocks cover each kept pair once.
#[test]
fn route_large_blocks_give_each_pair_its_small_step_bits() {
    use tidelm_kernels::fp4;
    let Some(st) = setup() else { return };
    let mut rng = Rng(131);
    let (slots, inter, dim, topk) = (24usize, 256usize, 512usize, 4usize);
    let t = 300usize;
    let p_all = t * topk;
    let bytes = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| (rng.next() & 0xff) as u8).collect() };
    let scales = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| 119 + (rng.next() % 6) as u8).collect() };
    let (w1, w3) = (bytes(&mut rng, slots * inter * dim / 2), bytes(&mut rng, slots * inter * dim / 2));
    let (s1, s3) = (scales(&mut rng, slots * inter * dim / 32), scales(&mut rng, slots * inter * dim / 32));
    let w2 = bytes(&mut rng, slots * dim * inter / 2);
    let s2 = scales(&mut rng, slots * dim * inter / 32);
    let x = rng.bf16_vec(t * dim, 1.0);
    let mut keys = Vec::new();
    for tok in 0..t {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < topk {
            let e = (rng.next() % slots as u64) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        // a few filler pairs (slot -1) are dropped
        if tok % 37 == 5 {
            picked[1] = -1;
        }
        keys.extend(picked);
    }
    let rw: Vec<f32> = (0..p_all).map(|_| 0.2 + (rng.next() % 1000) as f32 / 1000.0).collect();
    let (dw1, dw3, ds1, ds3, dw2, ds2) = (dev(&w1), dev(&w3), dev(&s1), dev(&s3), dev(&w2), dev(&s2));
    // pairs [p0, p0 + n) of tokens [p0 / topk ..) through the mma MoE, routed small or large
    let run = |p0: usize, n: usize, large: bool, bm: usize| -> (Vec<u16>, Vec<f32>) {
        let tt = n / topk;
        let (dk, dx, drw) = (dev(&keys[p0..p0 + n]), dev(&x[p0 / topk * dim..(p0 / topk + tt) * dim]), dev(&rw[p0..p0 + n]));
        // exactly the bound's entries: an undersized bound shows as an illegal access here
        let blocks = if large { (unsafe { ds_route_blocks(n as i32, slots as i32, bm as i32) }) as usize } else { n };
        let (bs, bp, br) = (DeviceBuffer::<i32>::zeroed(blocks).unwrap(), DeviceBuffer::<i32>::zeroed(blocks * bm.max(16)).unwrap(),
                            DeviceBuffer::<i32>::zeroed(blocks * bm.max(16)).unwrap());
        let work = DeviceBuffer::<i32>::zeroed(3 * slots).unwrap();
        let h = DeviceBuffer::<u16>::zeroed(n * inter).unwrap();
        let parts = DeviceBuffer::<f32>::zeroed(n * dim).unwrap();
        if large {
            ok(unsafe { ds_route_large(st.raw(), p(&dk), n as i32, topk as i32, slots as i32, p(&work), p(&bs), p(&bp), p(&br), bm as i32) });
        } else {
            ok(unsafe { fp4::fp4_moe_cuda_route_small(st.raw(), p(&dk), p(&bs), p(&bp), p(&br), n as i32, topk as i32) });
        }
        ok(unsafe {
            ds_moe_up_mma(st.raw(), p(&dx), dim as i64, p(&dw1), p(&ds1), p(&dw3), p(&ds3), p(&h), inter as i64, p(&drw),
                          p(&bs), p(&br), blocks as i32, inter as i32, dim as i32, 10.0, -1, bm as i32)
        });
        ok(unsafe {
            ds_moe_down_mma(st.raw(), p(&h), inter as i64, p(&dw2), p(&ds2), p(&parts), dim as i64, p(&bs), p(&bp),
                            blocks as i32, dim as i32, inter as i32, topk as i32, tt as i32, -1, 0, 1, bm as i32)
        });
        st.synchronize().unwrap();
        // the blocks the kernels run (slot >= 0; route_small keeps slot -1 pairs in a block of
        // their own, which every kernel skips) name each kept pair exactly once
        let (bsv, bpv) = (bs.download().unwrap(), bp.download().unwrap());
        let mut seen = vec![0; n];
        for (b, &slot) in bsv.iter().enumerate() {
            if slot < 0 {
                continue;
            }
            for &q in bpv[b * bm..(b + 1) * bm].iter().filter(|&&q| q >= 0) {
                seen[q as usize] += 1;
            }
        }
        for (i, &c) in seen.iter().enumerate() {
            assert_eq!(c, (keys[p0 + i] >= 0) as i32, "pair {} covered {c} times", p0 + i);
        }
        (h.download().unwrap(), parts.download().unwrap())
    };
    let (h_all, parts_all) = run(0, p_all, true, 16);
    // prefill's 64-pair blocks: every weight decoded once for 64 pairs, the same bits
    let (h64, parts64) = run(0, p_all, true, 64);
    assert!(h64 == h_all && parts64 == parts_all, "64-pair blocks change the bits");
    // parts rows are (k, token) over the call's tokens: compare per pair against 10-token slices
    for c in 0..t / 10 {
        let (p0, n, tt) = (c * 10 * topk, 10 * topk, 10);
        let (h, parts) = run(p0, n, false, 16);
        for i in 0..n {
            if keys[p0 + i] < 0 {
                continue;
            }
            assert_eq!(&h[i * inter..(i + 1) * inter], &h_all[(p0 + i) * inter..(p0 + i + 1) * inter], "h of pair {}", p0 + i);
            let (tok, k) = (i / topk, i % topk);
            let (small, large) = ((k * tt + tok) * dim, (k * t + c * 10 + tok) * dim);
            assert_eq!(&parts[small..small + dim], &parts_all[large..large + dim], "parts of pair {}", p0 + i);
        }
    }
}

/// The prefill MoE (grouped GEMM over 64-pair blocks) against the decode-path tensor-core MoE
/// on the same pairs - within the bf16 accumulation tolerance (its dot products are bf16 x
/// bf16, the decode kernels' f16 x f16) - and to itself: a pair's bits do not depend on the
/// pairs sharing its call.
#[test]
fn moe_prefill_matches_the_decode_kernels_and_is_pair_invariant() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(151);
    let (slots, inter, dim, topk) = (24usize, 256usize, 512usize, 4usize);
    let t = 300usize;
    let p_all = t * topk;
    let bytes = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| (rng.next() & 0xff) as u8).collect() };
    let scales = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).map(|_| 119 + (rng.next() % 6) as u8).collect() };
    let (w1, w3) = (bytes(&mut rng, slots * inter * dim / 2), bytes(&mut rng, slots * inter * dim / 2));
    let (s1, s3) = (scales(&mut rng, slots * inter * dim / 32), scales(&mut rng, slots * inter * dim / 32));
    let w2 = bytes(&mut rng, slots * dim * inter / 2);
    let s2 = scales(&mut rng, slots * dim * inter / 32);
    let x = rng.bf16_vec(t * dim, 1.0);
    let mut keys = Vec::new();
    for _ in 0..t {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < topk {
            let e = (rng.next() % slots as u64) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        keys.extend(picked);
    }
    let rw: Vec<f32> = (0..p_all).map(|_| 0.2 + (rng.next() % 1000) as f32 / 1000.0).collect();
    let (dw1, dw3, ds1, ds3, dw2, ds2) = (dev(&w1), dev(&w3), dev(&s1), dev(&s3), dev(&w2), dev(&s2));
    // tokens [t0, t0 + tt): prefill kernels (64-pair blocks) or the decode ones (route_small)
    let run = |t0: usize, tt: usize, prefill: bool| -> (Vec<u16>, Vec<f32>) {
        let n = tt * topk;
        let (dk, dx, drw) = (dev(&keys[t0 * topk..(t0 + tt) * topk]), dev(&x[t0 * dim..(t0 + tt) * dim]), dev(&rw[t0 * topk..(t0 + tt) * topk]));
        let blocks = if prefill { (unsafe { ds_route_blocks(n as i32, slots as i32, 64) }) as usize } else { n };
        let (bs, bp, br) = (DeviceBuffer::<i32>::zeroed(blocks).unwrap(), DeviceBuffer::<i32>::zeroed(blocks * 64).unwrap(),
                            DeviceBuffer::<i32>::zeroed(blocks * 64).unwrap());
        let work = DeviceBuffer::<i32>::zeroed(3 * slots).unwrap();
        let h = DeviceBuffer::<u16>::zeroed(n * inter).unwrap();
        let parts = DeviceBuffer::<f32>::zeroed(n * dim).unwrap();
        if prefill {
            ok(unsafe { ds_route_large(st.raw(), p(&dk), n as i32, topk as i32, slots as i32, p(&work), p(&bs), p(&bp), p(&br), 64) });
            ok(unsafe {
                ds_moe_prefill_up(st.raw(), p(&dx), dim as i64, p(&dw1), p(&ds1), p(&dw3), p(&ds3), p(&h), inter as i64, p(&drw),
                                  p(&bs), p(&br), blocks as i32, inter as i32, dim as i32, 10.0, -1)
            });
            ok(unsafe {
                ds_moe_prefill_down(st.raw(), p(&h), inter as i64, p(&dw2), p(&ds2), p(&parts), dim as i64, p(&bs), p(&br),
                                    blocks as i32, dim as i32, inter as i32, topk as i32, tt as i32, -1, 0, 1)
            });
        } else {
            ok(unsafe { tidelm_kernels::fp4::fp4_moe_cuda_route_small(st.raw(), p(&dk), p(&bs), p(&bp), p(&br), n as i32, topk as i32) });
            ok(unsafe {
                ds_moe_up_mma(st.raw(), p(&dx), dim as i64, p(&dw1), p(&ds1), p(&dw3), p(&ds3), p(&h), inter as i64, p(&drw),
                              p(&bs), p(&br), n as i32, inter as i32, dim as i32, 10.0, -1, 16)
            });
            ok(unsafe {
                ds_moe_down_mma(st.raw(), p(&h), inter as i64, p(&dw2), p(&ds2), p(&parts), dim as i64, p(&bs), p(&bp), n as i32,
                                dim as i32, inter as i32, topk as i32, tt as i32, -1, 0, 1, 16)
            });
        }
        st.synchronize().unwrap();
        (h.download().unwrap(), parts.download().unwrap())
    };
    let (h_all, parts_all) = run(0, t, true);
    let close = |a: f32, b: f32, scale: f32| (a - b).abs() <= 2f32.powi(-6) * a.abs().max(b.abs()) + 1e-3 * scale;
    for c in 0..t / 10 {
        let (t0, tt) = (c * 10, 10);
        let (hd, pd) = run(t0, tt, false);
        let (hp, pp) = run(t0, tt, true);
        let hmax = hd.iter().map(|&v| f32_from_bf16(v).abs()).fold(0f32, f32::max);
        let pmax = pd.iter().map(|v| v.abs()).fold(0f32, f32::max);
        for i in 0..tt * topk {
            let pair = t0 * topk + i;
            // to itself: the same pair's bits in a 1,200-pair call and a 40-pair one
            assert_eq!(&hp[i * inter..(i + 1) * inter], &h_all[pair * inter..(pair + 1) * inter], "h of pair {pair}");
            let (tok, k) = (i / topk, i % topk);
            let (small, large) = ((k * tt + tok) * dim, (k * t + t0 + tok) * dim);
            assert_eq!(&pp[small..small + dim], &parts_all[large..large + dim], "parts of pair {pair}");
            // to the decode kernels: within bf16 accumulation
            for n in 0..inter {
                let (a, b) = (f32_from_bf16(hd[i * inter + n]), f32_from_bf16(hp[i * inter + n]));
                assert!(close(a, b, hmax), "h pair {pair} [{n}]: decode {a}, prefill {b}");
            }
        }
        for (j, (&a, &b)) in pd.iter().zip(&pp).enumerate() {
            assert!(close(a, b, pmax), "parts [{j}] of tokens {t0}..: decode {a}, prefill {b}");
        }
    }
}

#[test]
fn ds_hc_site_matches_six_launches() {
    let Some(st) = setup() else { return };
    let mut rng = Rng(0x517e_d541);
    let (h_dim, hc, n_mix, splits) = (5120usize, 4usize, 24usize, 16usize);
    let d_all = hc * h_dim;
    let fn_w: Vec<f32> = (0..n_mix * d_all).map(|_| rng.normal() * 0.02).collect();
    let scale: Vec<f32> = vec![0.12, 0.15, 0.08];
    let base: Vec<f32> = (0..n_mix).map(|_| rng.normal() * 0.2).collect();
    let w = rng.bf16_vec(h_dim, 0.8);
    let (dfn, dscale, dbase, dw) = (dev(&fn_w), dev(&scale), dev(&base), dev(&w));
    for m in [1usize, 4, 6, 12] {
        for with_y in [false, true] {
            let h0 = rng.bf16_vec(m * d_all, 0.5);
            let y0 = rng.bf16_vec(m * h_dim, 0.5);
            let ppost: Vec<f32> = (0..m * hc).map(|_| 0.5 + rng.unif()).collect();
            let pcomb: Vec<f32> = (0..m * hc * hc).map(|_| 0.1 + 0.3 * rng.unif()).collect();
            let use_pre: Vec<f32> = (0..m * hc).map(|_| 0.1 + 0.4 * rng.unif()).collect();
            let (dy, dpp, dpc, duse) = (dev(&y0), dev(&ppost), dev(&pcomb), dev(&use_pre));
            // Reference: 6 separate launches
            let rh = dev(&h0);
            let r_rsq = DeviceBuffer::<f32>::zeroed(m).unwrap();
            let r_part = DeviceBuffer::<f32>::zeroed(splits * m * n_mix).unwrap();
            let r_mix = DeviceBuffer::<f32>::zeroed(m * n_mix).unwrap();
            let r_pre = DeviceBuffer::<f32>::zeroed(m * hc).unwrap();
            let r_post = DeviceBuffer::<f32>::zeroed(m * hc).unwrap();
            let r_comb = DeviceBuffer::<f32>::zeroed(m * hc * hc).unwrap();
            let r_xn = DeviceBuffer::<u16>::zeroed(m * h_dim).unwrap();
            if with_y {
                ok(unsafe { ds_hc_post(st.raw(), p(&dy), p(&rh), p(&dpp), p(&dpc), p(&rh), m as i32, h_dim as i32) });
            }
            ok(unsafe { ds_row_rsqrt(st.raw(), p(&rh), d_all as i64, m as i32, d_all as i32, 1e-6, p(&r_rsq)) });
            ok(unsafe {
                ds_linear_f32w(st.raw(), p(&rh), d_all as i64, p(&dfn), m as i32, n_mix as i32, d_all as i32,
                               splits as i32, null(), n_mix as i64, p(&r_part))
            });
            ok(unsafe { ds_splits_reduce(st.raw(), p(&r_part), splits as i32, m as i32, n_mix as i32, null(), p(&r_mix), n_mix as i64) });
            ok(unsafe {
                ds_hc_sinkhorn(st.raw(), p(&r_mix), p(&r_rsq), p(&dscale), p(&dbase), m as i32, 20, 1e-6,
                               p(&r_pre), p(&r_post), p(&r_comb))
            });
            ok(unsafe { ds_hc_pre_norm(st.raw(), p(&rh), p(&duse), p(&dw), p(&r_xn), m as i32, h_dim as i32, hc as i32, 1e-6) });
            // Fused: 2 launches
            let fh = dev(&h0);
            let f_part = DeviceBuffer::<f32>::zeroed(splits * m * n_mix).unwrap();
            let f_pre = DeviceBuffer::<f32>::zeroed(m * hc).unwrap();
            let f_post = DeviceBuffer::<f32>::zeroed(m * hc).unwrap();
            let f_comb = DeviceBuffer::<f32>::zeroed(m * hc * hc).unwrap();
            let f_xn = DeviceBuffer::<u16>::zeroed(m * h_dim).unwrap();
            ok(unsafe {
                ds_hc_site(st.raw(), if with_y { p(&dy) } else { null() }, p(&fh), p(&dpp), p(&dpc), p(&dfn),
                           n_mix as i32, h_dim as i32, hc as i32, splits as i32, p(&f_part), p(&dscale), p(&dbase),
                           20, 1e-6, p(&duse), p(&f_pre), p(&f_post), p(&f_comb), p(&dw), p(&f_xn), m as i32, 1e-6)
            });
            st.synchronize().unwrap();
            assert_eq!(fh.download().unwrap(), rh.download().unwrap(), "h mismatch m={m} with_y={with_y}");
            assert_eq!(f_xn.download().unwrap(), r_xn.download().unwrap(), "xn mismatch m={m} with_y={with_y}");
            for (name, got, want) in [
                ("pre", f_pre.download().unwrap(), r_pre.download().unwrap()),
                ("post", f_post.download().unwrap(), r_post.download().unwrap()),
                ("comb", f_comb.download().unwrap(), r_comb.download().unwrap()),
            ] {
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() <= 2e-6, "{name}[{i}] m={m} with_y={with_y}: got {g}, want {w}");
                }
            }
        }
    }
}
