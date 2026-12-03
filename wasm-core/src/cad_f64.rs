//! Deterministic IEEE-754 Float64 Survey & CAD Geometry Kernel
//!
//! Intentionally uses pure IEEE-754 `f64` (no relaxed-SIMD!) so CAD measurements are bit-deterministic
//! across Chrome, Safari, Edge, and Node:
//!   1. Two-pass mean-centered Float64 3x3 Covariance + Cyclic Jacobi Eigensolver (PCA)
//!   2. Seeded `xoshiro128++` 160-trial MSAC/RANSAC + Huber-weighted IRLS Construction Plane Solver
//!   3. Karney / Krüger 6th-order Transverse Mercator on GRS80 (NAD83 / UTM Zone 10N <-> Geodetic)
//!   4. Binary Little-Endian 3DGS `.PLY` Builder (with declared local origin for sub-mm accuracy)

use std::f64::consts::PI;

// GRS80 ellipsoid constants for NAD83 / UTM Zone 10N (EPSG:26910)
const GRS80_A: f64 = 6_378_137.0;
const GRS80_INV_F: f64 = 298.257_222_101;
const GRS80_F: f64 = 1.0 / GRS80_INV_F;
const UTM10N_LON0_RAD: f64 = -123.0 * PI / 180.0;
const UTM_K0: f64 = 0.9996;
const UTM_FALSE_EASTING: f64 = 500_000.0;

#[inline]
fn atanh_f64(x: f64) -> f64 {
    0.5 * ((1.0 + x) / (1.0 - x)).ln()
}

/// Exact Karney / Krüger 6th-order Transverse Mercator Forward:
/// Geodetic `(lat_deg, lon_deg)` on GRS80 -> NAD83 / UTM Zone 10N `(easting, northing)` in meters.
/// Sub-millimeter accuracy across the full UTM zone!
/// Note: NAD83(2011) <-> WGS84 has a ~1-2 m tectonic datum shift handled separately from TM projection.
#[no_mangle]
pub extern "C" fn wgs84_to_utm10n_f64(lat_deg: f64, lon_deg: f64, out_en_ptr: *mut f64) {
    if out_en_ptr.is_null() {
        return;
    }
    let phi = lat_deg * (PI / 180.0);
    let lam = lon_deg * (PI / 180.0) - UTM10N_LON0_RAD;

    let n = GRS80_F / (2.0 - GRS80_F);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;

    let a_rect = (GRS80_A / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    let e = (GRS80_F * (2.0 - GRS80_F)).sqrt();

    let t = (phi.tan().asinh() - e * atanh_f64(e * phi.sin())).sinh();
    let xi_p = t.atan2(lam.cos());
    let eta_p = (lam.sin() / (t * t + lam.cos() * lam.cos()).sqrt()).asinh();

    // Krüger alpha_1..alpha_6 series coefficients
    let alpha = [
        0.5 * n - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4
            - (127.0 / 288.0) * n5 + (7891.0 / 37800.0) * n6,
        (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4
            + (281.0 / 630.0) * n5 - (1983433.0 / 1935360.0) * n6,
        (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4 + (15061.0 / 26880.0) * n5
            + (167603.0 / 181440.0) * n6,
        (49561.0 / 161280.0) * n4 - (179.0 / 168.0) * n5 + (6601661.0 / 7257600.0) * n6,
        (34729.0 / 80640.0) * n5 - (3418889.0 / 1995840.0) * n6,
        (212378941.0 / 319334400.0) * n6,
    ];

    let mut xi = xi_p;
    let mut eta = eta_p;
    for (j_idx, &aj) in alpha.iter().enumerate() {
        let m = 2.0 * ((j_idx + 1) as f64);
        xi += aj * (m * xi_p).sin() * (m * eta_p).cosh();
        eta += aj * (m * xi_p).cos() * (m * eta_p).sinh();
    }

    let easting = UTM_FALSE_EASTING + UTM_K0 * a_rect * eta;
    let northing = UTM_K0 * a_rect * xi;
    unsafe {
        *out_en_ptr = easting;
        *out_en_ptr.add(1) = northing;
    }
}

/// Exact Karney / Krüger 6th-order Transverse Mercator Inverse:
/// NAD83 / UTM Zone 10N `(easting, northing)` in meters -> Geodetic `(lat_deg, lon_deg)` on GRS80.
#[no_mangle]
pub extern "C" fn utm10n_to_wgs84_f64(easting: f64, northing: f64, out_latlon_ptr: *mut f64) {
    if out_latlon_ptr.is_null() {
        return;
    }
    let n = GRS80_F / (2.0 - GRS80_F);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;

    let a_rect = (GRS80_A / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    let xi = northing / (UTM_K0 * a_rect);
    let eta = (easting - UTM_FALSE_EASTING) / (UTM_K0 * a_rect);

    // Krüger beta_1..beta_6 inverse series coefficients
    let beta = [
        0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4
            - (81.0 / 512.0) * n5 + (96199.0 / 604800.0) * n6,
        (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4
            + (46.0 / 105.0) * n5 - (1118711.0 / 3870720.0) * n6,
        (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4 - (209.0 / 4480.0) * n5
            + (5569.0 / 90720.0) * n6,
        (4397.0 / 161280.0) * n4 - (11.0 / 504.0) * n5 - (830251.0 / 7257600.0) * n6,
        (4583.0 / 161280.0) * n5 - (108847.0 / 3991680.0) * n6,
        (20648693.0 / 638668800.0) * n6,
    ];

    let mut xi_p = xi;
    let mut eta_p = eta;
    for (j_idx, &bj) in beta.iter().enumerate() {
        let m = 2.0 * ((j_idx + 1) as f64);
        xi_p -= bj * (m * xi).sin() * (m * eta).cosh();
        eta_p -= bj * (m * xi).cos() * (m * eta).sinh();
    }

    let chi = (xi_p.sin() / eta_p.cosh()).asin();
    // Conformal latitude chi -> geodetic latitude phi via delta_1..delta_6
    let delta = [
        2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4
            + (26.0 / 45.0) * n5 - (2854.0 / 675.0) * n6,
        (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4
            + (2704.0 / 315.0) * n5 + (2323.0 / 945.0) * n6,
        (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4 - (1262.0 / 105.0) * n5
            + (73814.0 / 2835.0) * n6,
        (4279.0 / 630.0) * n4 - (332.0 / 35.0) * n5 - (399572.0 / 14175.0) * n6,
        (4174.0 / 315.0) * n5 - (144838.0 / 6237.0) * n6,
        (601676.0 / 22275.0) * n6,
    ];
    let mut phi = chi;
    for (j_idx, &dj) in delta.iter().enumerate() {
        let m = 2.0 * ((j_idx + 1) as f64);
        phi += dj * (m * chi).sin();
    }
    let lam = UTM10N_LON0_RAD + eta_p.sinh().atan2(xi_p.cos());

    unsafe {
        *out_latlon_ptr = phi * (180.0 / PI);
        *out_latlon_ptr.add(1) = lam * (180.0 / PI);
    }
}

/// Symmetric 3x3 Float64 Cyclic Jacobi Eigensolver -> eigenvalues descending & unit eigenvectors.
fn jacobi_3x3_f64(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let mut max_off = 0.0f64;
        for &(p, q) in &pairs {
            let apq = a[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() < 1e-15 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in 0..3 {
                let vp = v[row][p];
                let vq = v[row][q];
                v[row][p] = c * vp - s * vq;
                v[row][q] = s * vp + c * vq;
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let evals = [a[order[0]][order[0]], a[order[1]][order[1]], a[order[2]][order[2]]];
    let mut evecs = [[0.0f64; 3]; 3];
    for col in 0..3 {
        let k = order[col];
        let mut vec = [v[0][k], v[1][k], v[2][k]];
        let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt().max(1e-15);
        vec[0] /= len;
        vec[1] /= len;
        vec[2] /= len;
        evecs[col] = vec;
    }
    (evals, evecs)
}

/// Two-pass mean-centered Float64 3x3 PCA (zero catastrophic cancellation at UTM scale!).
/// `out_ptr` (15 x f64): `centroid[3], evals[3], evec0[3], evec1[3], evec2[3]`.
#[no_mangle]
pub extern "C" fn pca_3x3_f64(pts_ptr: *const f64, count: usize, out_ptr: *mut f64) -> i32 {
    if pts_ptr.is_null() || out_ptr.is_null() || count < 3 {
        return -1;
    }
    let pts = unsafe { std::slice::from_raw_parts(pts_ptr, count * 3) };
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for i in 0..count {
        cx += pts[i * 3];
        cy += pts[i * 3 + 1];
        cz += pts[i * 3 + 2];
    }
    let inv_n = 1.0 / (count as f64);
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c02 = 0.0;
    let mut c11 = 0.0;
    let mut c12 = 0.0;
    let mut c22 = 0.0;
    for i in 0..count {
        let dx = pts[i * 3] - cx;
        let dy = pts[i * 3 + 1] - cy;
        let dz = pts[i * 3 + 2] - cz;
        c00 += dx * dx;
        c01 += dx * dy;
        c02 += dx * dz;
        c11 += dy * dy;
        c12 += dy * dz;
        c22 += dz * dz;
    }
    let cov = [
        [c00 * inv_n, c01 * inv_n, c02 * inv_n],
        [c01 * inv_n, c11 * inv_n, c12 * inv_n],
        [c02 * inv_n, c12 * inv_n, c22 * inv_n],
    ];
    let (evals, evecs) = jacobi_3x3_f64(cov);
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, 15) };
    out[0] = cx; out[1] = cy; out[2] = cz;
    out[3] = evals[0]; out[4] = evals[1]; out[5] = evals[2];
    out[6..9].copy_from_slice(&evecs[0]);
    out[9..12].copy_from_slice(&evecs[1]);
    out[12..15].copy_from_slice(&evecs[2]);
    0
}

struct Xoshiro128PlusPlus([u32; 4]);

impl Xoshiro128PlusPlus {
    fn new(seed: u32) -> Self {
        let mut s = seed | 1;
        let mut st = [0u32; 4];
        for slot in &mut st {
            s = s.wrapping_add(0x9e37_79b9);
            let mut z = s;
            z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
            z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
            *slot = z ^ (z >> 16);
        }
        Self(st)
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let res = self.0[0].wrapping_add(self.0[3]).rotate_left(7).wrapping_add(self.0[0]);
        let t = self.0[1] << 9;
        self.0[2] ^= self.0[0];
        self.0[3] ^= self.0[1];
        self.0[1] ^= self.0[2];
        self.0[0] ^= self.0[3];
        self.0[2] ^= t;
        self.0[3] = self.0[3].rotate_left(11);
        res
    }
}

/// Deterministic Float64 MSAC/RANSAC + 6-Iteration Huber-Weighted IRLS Construction Plane Solver.
/// `out_ptr` (14 x f64): `origin[3], normal[3], u[3], v[3], rms, inlierCount`.
#[no_mangle]
pub extern "C" fn fit_plane_ransac_irls_f64(
    pts_ptr: *const f64,
    count: usize,
    inlier_tol: f64,
    trials: u32,
    seed: u32,
    out_ptr: *mut f64,
) -> i32 {
    if pts_ptr.is_null() || out_ptr.is_null() || count < 3 {
        return -1;
    }
    let pts = unsafe { std::slice::from_raw_parts(pts_ptr, count * 3) };
    let tol = inlier_tol.max(1e-4);
    let tol2 = tol * tol;
    let mut rng = Xoshiro128PlusPlus::new(seed);

    let mut best_loss = f64::INFINITY;
    let mut best_n = [0.0, 0.0, 1.0];
    let mut best_o = [pts[0], pts[1], pts[2]];

    let n_trials = trials.max(32).min(1024);
    for _ in 0..n_trials {
        let i0 = (rng.next_u32() as usize) % count;
        let i1 = (rng.next_u32() as usize) % count;
        let i2 = (rng.next_u32() as usize) % count;
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = [pts[i0 * 3], pts[i0 * 3 + 1], pts[i0 * 3 + 2]];
        let e1 = [pts[i1 * 3] - p0[0], pts[i1 * 3 + 1] - p0[1], pts[i1 * 3 + 2] - p0[2]];
        let e2 = [pts[i2 * 3] - p0[0], pts[i2 * 3 + 1] - p0[1], pts[i2 * 3 + 2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let clen = (cx * cx + cy * cy + cz * cz).sqrt();
        if clen < 1e-8 {
            continue;
        }
        let nx = cx / clen;
        let ny = cy / clen;
        let nz = cz / clen;

        // MSAC truncated quadratic loss (more accurate than hard inlier count!)
        let mut loss = 0.0;
        for k in 0..count {
            let d = (pts[k * 3] - p0[0]) * nx
                + (pts[k * 3 + 1] - p0[1]) * ny
                + (pts[k * 3 + 2] - p0[2]) * nz;
            let d2 = d * d;
            loss += if d2 < tol2 { d2 } else { tol2 };
        }
        if loss < best_loss {
            best_loss = loss;
            best_n = [nx, ny, nz];
            best_o = p0;
        }
    }

    // Huber-weighted IRLS refinement over inliers (6 iterations)
    let huber_k = tol * 0.5;
    let mut origin = best_o;
    let mut normal = best_n;

    for _ in 0..6 {
        let mut w_sum = 0.0;
        let mut wx = 0.0;
        let mut wy = 0.0;
        let mut wz = 0.0;
        for i in 0..count {
            let d = ((pts[i * 3] - origin[0]) * normal[0]
                + (pts[i * 3 + 1] - origin[1]) * normal[1]
                + (pts[i * 3 + 2] - origin[2]) * normal[2])
                .abs();
            if d > tol * 2.0 {
                continue;
            }
            let w = if d <= huber_k { 1.0 } else { huber_k / d };
            w_sum += w;
            wx += w * pts[i * 3];
            wy += w * pts[i * 3 + 1];
            wz += w * pts[i * 3 + 2];
        }
        if w_sum < 3.0 {
            break;
        }
        origin = [wx / w_sum, wy / w_sum, wz / w_sum];

        let mut c00 = 0.0;
        let mut c01 = 0.0;
        let mut c02 = 0.0;
        let mut c11 = 0.0;
        let mut c12 = 0.0;
        let mut c22 = 0.0;
        for i in 0..count {
            let dx = pts[i * 3] - origin[0];
            let dy = pts[i * 3 + 1] - origin[1];
            let dz = pts[i * 3 + 2] - origin[2];
            let d = (dx * normal[0] + dy * normal[1] + dz * normal[2]).abs();
            if d > tol * 2.0 {
                continue;
            }
            let w = if d <= huber_k { 1.0 } else { huber_k / d };
            c00 += w * dx * dx;
            c01 += w * dx * dy;
            c02 += w * dx * dz;
            c11 += w * dy * dy;
            c12 += w * dy * dz;
            c22 += w * dz * dz;
        }
        let (_, evecs) = jacobi_3x3_f64([[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]]);
        normal = evecs[2];
    }

    if normal[2] < 0.0 {
        normal[0] = -normal[0];
        normal[1] = -normal[1];
        normal[2] = -normal[2];
    }

    // Orthonormal tangent basis (u, v)
    let up = if normal[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let mut u = [
        up[1] * normal[2] - up[2] * normal[1],
        up[2] * normal[0] - up[0] * normal[2],
        up[0] * normal[1] - up[1] * normal[0],
    ];
    let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-12);
    u[0] /= ul; u[1] /= ul; u[2] /= ul;
    let v = [
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ];

    let mut inliers = 0usize;
    let mut sum_sq = 0.0;
    for i in 0..count {
        let d = (pts[i * 3] - origin[0]) * normal[0]
            + (pts[i * 3 + 1] - origin[1]) * normal[1]
            + (pts[i * 3 + 2] - origin[2]) * normal[2];
        if d.abs() <= tol {
            inliers += 1;
            sum_sq += d * d;
        }
    }
    let rms = if inliers > 0 { (sum_sq / (inliers as f64)).sqrt() } else { 0.0 };

    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, 14) };
    out[0..3].copy_from_slice(&origin);
    out[3..6].copy_from_slice(&normal);
    out[6..9].copy_from_slice(&u);
    out[9..12].copy_from_slice(&v);
    out[12] = rms;
    out[13] = inliers as f64;
    0
}

/// Fast `binary_little_endian` 3DGS `.PLY` builder (17 x f32 = 68 bytes/surfel) with declared UTM origin!
/// Returns pointer to newly allocated buffer (`out_len_ptr` receives byte length); caller frees with `wasm_free`.
#[no_mangle]
pub extern "C" fn build_3dgs_ply_binary(
    pts_ptr: *const f32,
    normals_ptr: *const f32,
    inten_ptr: *const f32,
    count: usize,
    origin_e: f64,
    origin_n: f64,
    origin_z: f64,
    out_len_ptr: *mut usize,
) -> *mut u8 {
    if pts_ptr.is_null() || normals_ptr.is_null() || inten_ptr.is_null() || out_len_ptr.is_null() || count == 0 {
        return std::ptr::null_mut();
    }
    let pts = unsafe { std::slice::from_raw_parts(pts_ptr, count * 3) };
    let norms = unsafe { std::slice::from_raw_parts(normals_ptr, count * 3) };
    let intens = unsafe { std::slice::from_raw_parts(inten_ptr, count) };

    let header = format!(
        "ply\nformat binary_little_endian 1.0\ncomment Surveyor Engine 3DGS Binary PLY (local f32 relative to NAD83 UTM 10N E={:.3} N={:.3} Z={:.3})\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n",
        origin_e, origin_n, origin_z, count
    );
    let h_bytes = header.as_bytes();
    let total_bytes = h_bytes.len() + count * 17 * 4;
    let out_ptr = crate::wasm_alloc(total_bytes);
    if out_ptr.is_null() {
        return std::ptr::null_mut();
    }

    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, total_bytes) };
    out[..h_bytes.len()].copy_from_slice(h_bytes);

    let sh_c0: f32 = 0.28209479;
    let log_disk: f32 = 0.18f32.ln();
    let log_thin: f32 = 0.004f32.ln();
    let logit_op: f32 = 2.2;
    let mut off = h_bytes.len();

    for i in 0..count {
        let x = pts[i * 3];
        let y = pts[i * 3 + 1];
        let z = pts[i * 3 + 2];
        let nx = norms[i * 3];
        let ny = norms[i * 3 + 1];
        let nz = norms[i * 3 + 2];
        let mut qw = 1.0 + nz;
        let mut qx = -ny;
        let mut qy = nx;
        let qz = 0.0f32;
        let ql = (qw * qw + qx * qx + qy * qy).sqrt();
        if ql < 1e-5 {
            qw = 0.0; qx = 1.0; qy = 0.0;
        } else {
            qw /= ql; qx /= ql; qy /= ql;
        }
        let inten = (intens[i] / 255.0).clamp(0.15, 1.0);
        let vals: [f32; 17] = [
            x, y, z, nx, ny, nz,
            (0.72 * inten - 0.5) / sh_c0,
            (0.62 * inten - 0.5) / sh_c0,
            (0.50 * inten - 0.5) / sh_c0,
            logit_op, log_disk, log_disk, log_thin,
            qw, qx, qy, qz,
        ];
        for v in vals {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
    }

    unsafe { *out_len_ptr = total_bytes; }
    out_ptr
}
