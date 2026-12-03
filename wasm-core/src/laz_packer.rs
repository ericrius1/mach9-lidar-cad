//! SIMD128-Accelerated Point Quantizer, 30-Bit Morton Encoder, Van der Corput Prefix-LOD Stratifier,
//! Binary LAS 1.2-1.4 Parser, and COPC (Cloud Optimized Point Cloud) Header/Hierarchy Parser.
//!
//! Uses `core::arch::wasm32` (`f32x4`, `u32x4`, `i32x4`) with automatic scalar fallback!
//! Crucially writes points in **bit-reversed Morton rank (Van der Corput order)** so any prefix `0..K`
//! drawn by Schütz Prefix LOD is a spatially stratified uniform sample across the batch!

#[cfg(target_feature = "simd128")]
use core::arch::wasm32::*;

#[inline]
fn asprs_to_cls3(cls: u8) -> u32 {
    match cls {
        2 => 1,
        5 => 2,
        6 => 3,
        11 => 4,
        14 => 5,
        17 => 6,
        _ => 0,
    }
}

#[inline]
fn expand_bits_10_scalar(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[cfg(target_feature = "simd128")]
#[inline]
unsafe fn expand_bits_10_x4(v: v128) -> v128 {
    let mut x = v128_and(v, u32x4_splat(0x3ff));
    x = v128_and(v128_or(x, u32x4_shl(x, 16)), u32x4_splat(0x0300_00ff));
    x = v128_and(v128_or(x, u32x4_shl(x, 8)), u32x4_splat(0x0300_f00f));
    x = v128_and(v128_or(x, u32x4_shl(x, 4)), u32x4_splat(0x030c_30c3));
    x = v128_and(v128_or(x, u32x4_shl(x, 2)), u32x4_splat(0x0924_9249));
    x
}

#[inline]
fn pack_an_upward(r: u8, g: u8, b: u8, asprs_cls: u8) -> u32 {
    let r5 = ((r as u32 * 31 + 127) / 255).min(31);
    let g5 = ((g as u32 * 31 + 127) / 255).min(31);
    let b5 = ((b as u32 * 31 + 127) / 255).min(31);
    // Upward octahedral normal (0, 0, 1) -> ox=0, oy=0 -> qx=16, qy=16 -> (16 | 16<<5) = 528
    let oct10 = 16u32 | (16u32 << 5);
    let cls3 = asprs_to_cls3(asprs_cls);
    r5 | (g5 << 5) | (b5 << 10) | (oct10 << 15) | (2u32 << 25) | (cls3 << 29)
}

/// Computes tight 3D AABB, 30-bit Morton codes (4 lanes at a time in SIMD128), sorts by Morton,
/// re-indexes in **bit-reversed Morton rank (Van der Corput order)** for uniform Prefix LOD,
/// and quantizes into 20-bit `(Phi, Plo)` + 32-bit `AN` SoA streams!
///
/// `out_bounds_ptr`: 6 x f32 `[minX, minY, minZ, extentX, extentY, extentZ]`.
#[no_mangle]
pub extern "C" fn pack_points_f32_simd(
    n: usize,
    xyz_ptr: *const f32,
    rgba_ptr: *const u8,
    inten_ptr: *const u8,
    out_bounds_ptr: *mut f32,
    out_phi_ptr: *mut u32,
    out_plo_ptr: *mut u32,
    out_an_ptr: *mut u32,
) -> u32 {
    if n == 0
        || xyz_ptr.is_null()
        || rgba_ptr.is_null()
        || inten_ptr.is_null()
        || out_bounds_ptr.is_null()
        || out_phi_ptr.is_null()
        || out_plo_ptr.is_null()
        || out_an_ptr.is_null()
    {
        return 0;
    }

    let xyz = unsafe { std::slice::from_raw_parts(xyz_ptr, n * 3) };
    let rgba = unsafe { std::slice::from_raw_parts(rgba_ptr, n * 4) };
    let inten = unsafe { std::slice::from_raw_parts(inten_ptr, n) };
    let out_bounds = unsafe { std::slice::from_raw_parts_mut(out_bounds_ptr, 6) };
    let out_phi = unsafe { std::slice::from_raw_parts_mut(out_phi_ptr, n) };
    let out_plo = unsafe { std::slice::from_raw_parts_mut(out_plo_ptr, n) };
    let out_an = unsafe { std::slice::from_raw_parts_mut(out_an_ptr, n) };

    // 1. Tight AABB scan
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for i in 0..n {
        let x = xyz[i * 3];
        let y = xyz[i * 3 + 1];
        let z = xyz[i * 3 + 2];
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
        if z < min_z { min_z = z; }
        if z > max_z { max_z = z; }
    }
    let ex = (max_x - min_x).max(0.05);
    let ey = (max_y - min_y).max(0.05);
    let ez = (max_z - min_z).max(0.05);
    out_bounds[0] = min_x;
    out_bounds[1] = min_y;
    out_bounds[2] = min_z;
    out_bounds[3] = ex;
    out_bounds[4] = ey;
    out_bounds[5] = ez;

    let inv_ex = 1.0 / ex;
    let inv_ey = 1.0 / ey;
    let inv_ez = 1.0 / ez;

    // 2. Compute 30-bit Morton keys (4 points/step in SIMD128!) paired with source index
    let mut keys: Vec<u64> = vec![0u64; n];
    let mut i = 0usize;

    #[cfg(target_feature = "simd128")]
    unsafe {
        let v_min_x = f32x4_splat(min_x);
        let v_min_y = f32x4_splat(min_y);
        let v_min_z = f32x4_splat(min_z);
        let v_sx = f32x4_splat(inv_ex * 1023.0);
        let v_sy = f32x4_splat(inv_ey * 1023.0);
        let v_sz = f32x4_splat(inv_ez * 1023.0);
        let v_zero = f32x4_splat(0.0);
        let v_max = f32x4_splat(1023.0);

        while i + 4 <= n {
            let b = i * 3;
            let px = f32x4(xyz[b], xyz[b + 3], xyz[b + 6], xyz[b + 9]);
            let py = f32x4(xyz[b + 1], xyz[b + 4], xyz[b + 7], xyz[b + 10]);
            let pz = f32x4(xyz[b + 2], xyz[b + 5], xyz[b + 8], xyz[b + 11]);

            let nx = f32x4_pmin(f32x4_pmax(f32x4_mul(f32x4_sub(px, v_min_x), v_sx), v_zero), v_max);
            let ny = f32x4_pmin(f32x4_pmax(f32x4_mul(f32x4_sub(py, v_min_y), v_sy), v_zero), v_max);
            let nz = f32x4_pmin(f32x4_pmax(f32x4_mul(f32x4_sub(pz, v_min_z), v_sz), v_zero), v_max);

            let mx = expand_bits_10_x4(u32x4_trunc_sat_f32x4(nx));
            let my = expand_bits_10_x4(u32x4_trunc_sat_f32x4(ny));
            let mz = expand_bits_10_x4(u32x4_trunc_sat_f32x4(nz));
            let morton = v128_or(v128_or(mx, u32x4_shl(my, 1)), u32x4_shl(mz, 2));

            let m0 = u32x4_extract_lane::<0>(morton) as u64;
            let m1 = u32x4_extract_lane::<1>(morton) as u64;
            let m2 = u32x4_extract_lane::<2>(morton) as u64;
            let m3 = u32x4_extract_lane::<3>(morton) as u64;

            keys[i] = (m0 << 32) | (i as u64);
            keys[i + 1] = (m1 << 32) | ((i + 1) as u64);
            keys[i + 2] = (m2 << 32) | ((i + 2) as u64);
            keys[i + 3] = (m3 << 32) | ((i + 3) as u64);
            i += 4;
        }
    }

    while i < n {
        let qx = ((xyz[i * 3] - min_x) * (inv_ex * 1023.0)).clamp(0.0, 1023.0) as u32;
        let qy = ((xyz[i * 3 + 1] - min_y) * (inv_ey * 1023.0)).clamp(0.0, 1023.0) as u32;
        let qz = ((xyz[i * 3 + 2] - min_z) * (inv_ez * 1023.0)).clamp(0.0, 1023.0) as u32;
        let m = expand_bits_10_scalar(qx)
            | (expand_bits_10_scalar(qy) << 1)
            | (expand_bits_10_scalar(qz) << 2);
        keys[i] = ((m as u64) << 32) | (i as u64);
        i += 1;
    }

    // 3. Global 30-bit Morton sort + global bit-reversed Van der Corput stratification across ALL `n` points!
    //    Ensures any Prefix LOD slice `0..K` (even for >8,192-point clouds or COPC nodes!) uniformly spans the entire volume!
    keys.sort_unstable();

    let q20_sx = inv_ex * 1_048_575.0;
    let q20_sy = inv_ey * 1_048_575.0;
    let q20_sz = inv_ez * 1_048_575.0;

    let pow2 = n.next_power_of_two();
    let shift = 32 - pow2.trailing_zeros();
    let mut dst = 0usize;
    for r in 0..pow2 {
        let src_rank = if shift == 32 { 0 } else { (r as u32).reverse_bits() >> shift } as usize;
        if src_rank >= n {
            continue;
        }
        let src_idx = (keys[src_rank] & 0xffff_ffff) as usize;

        let qx = (((xyz[src_idx * 3] - min_x) * q20_sx + 0.5).clamp(0.0, 1_048_575.0)) as u32;
        let qy = (((xyz[src_idx * 3 + 1] - min_y) * q20_sy + 0.5).clamp(0.0, 1_048_575.0)) as u32;
        let qz = (((xyz[src_idx * 3 + 2] - min_z) * q20_sz + 0.5).clamp(0.0, 1_048_575.0)) as u32;
        let uplight = ((inten[src_idx] as u32) >> 6) & 3;

        out_phi[dst] = ((qx >> 10) & 1023)
            | (((qy >> 10) & 1023) << 10)
            | (((qz >> 10) & 1023) << 20)
            | (uplight << 30);
        out_plo[dst] = (qx & 1023) | ((qy & 1023) << 10) | ((qz & 1023) << 20);
        let c4 = src_idx * 4;
        out_an[dst] = pack_an_upward(rgba[c4], rgba[c4 + 1], rgba[c4 + 2], rgba[c4 + 3]);
        dst += 1;
    }

    n as u32
}

// ---- Exact Little-Endian Readers ----
#[inline]
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
    ])
}
#[inline]
fn rd_f64(b: &[u8], o: usize) -> f64 {
    f64::from_le_bytes([
        b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
    ])
}

/// Parses an uncompressed LAS 1.2 / 1.3 / 1.4 binary buffer into local Float32 positions (exact f64
/// subtraction against LAS origin so UTM coordinates never collapse in f32!), RGBA + ASPRS class,
/// and 8-bit intensity!
///
/// `out_meta_f64` (6 x f64): `[originX, originY, originZ, minZ, maxZ, pointCount]`.
#[no_mangle]
pub extern "C" fn parse_las_to_local_f32(
    buf_ptr: *const u8,
    buf_len: usize,
    max_points: usize,
    out_meta_f64: *mut f64,
    out_xyz: *mut f32,
    out_rgba: *mut u8,
    out_inten: *mut u8,
) -> u32 {
    if buf_ptr.is_null() || buf_len < 227 || out_meta_f64.is_null() || out_xyz.is_null() || out_rgba.is_null() || out_inten.is_null() {
        return 0;
    }
    let buf = unsafe { std::slice::from_raw_parts(buf_ptr, buf_len) };
    if &buf[0..4] != b"LASF" {
        return 0;
    }

    let ver_minor = buf[25];
    let offset_to_data = rd_u32(buf, 96) as usize;
    let pdrf_raw = buf[104];
    // Bit 7 (0x80) indicates LAZ compressed data (handled in Phase 4 COPC/LAZ path)
    if (pdrf_raw & 0x80) != 0 {
        return 0;
    }
    let pdrf = pdrf_raw & 0x3f;
    let rec_len = rd_u16(buf, 105) as usize;
    let min_rec_len: usize = match pdrf {
        0 => 20, 1 => 28, 2 => 26, 3 => 34, 4 => 57, 5 => 63,
        6 => 30, 7 => 36, 8 => 38, 9 => 59, 10 => 67, _ => 20,
    };
    if rec_len < min_rec_len || offset_to_data >= buf_len {
        return 0;
    }

    let mut total_pts = rd_u32(buf, 107) as u64;
    if ver_minor >= 4 && buf_len >= 255 {
        let ext_pts = rd_u64(buf, 247);
        if ext_pts > 0 {
            total_pts = ext_pts;
        }
    }

    let sx = rd_f64(buf, 131);
    let sy = rd_f64(buf, 139);
    let sz = rd_f64(buf, 147);
    let ox = rd_f64(buf, 155);
    let oy = rd_f64(buf, 163);
    let oz = rd_f64(buf, 171);

    let max_x = rd_f64(buf, 179);
    let min_x = rd_f64(buf, 187);
    let max_y = rd_f64(buf, 195);
    let min_y = rd_f64(buf, 203);
    let max_z = rd_f64(buf, 211);
    let min_z = rd_f64(buf, 219);

    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let cz = min_z;

    let avail = (buf_len - offset_to_data) / rec_len;
    let n_total = (total_pts as usize).min(avail);
    let actual = n_total.min(max_points);
    if actual == 0 {
        return 0;
    }

    let rgb_off: Option<usize> = match pdrf {
        2 => Some(20),
        3 | 5 => Some(28),
        7 | 8 | 10 => Some(30),
        _ => None,
    };
    let cls_off: usize = if pdrf >= 6 { 16 } else { 15 };

    let xyz_out = unsafe { std::slice::from_raw_parts_mut(out_xyz, actual * 3) };
    let rgba_out = unsafe { std::slice::from_raw_parts_mut(out_rgba, actual * 4) };
    let inten_out = unsafe { std::slice::from_raw_parts_mut(out_inten, actual) };
    let meta = unsafe { std::slice::from_raw_parts_mut(out_meta_f64, 6) };

    let z_span = (max_z - min_z).max(1.0);
    for out_i in 0..actual {
        let src_i = (((out_i as u64) * (n_total as u64)) / (actual as u64)) as usize;
        let p_off = offset_to_data + src_i * rec_len;
        if p_off + rec_len > buf_len {
            break;
        }
        // Exact Float64 subtraction against centered origin before converting to local Float32!
        let wx = rd_i32(buf, p_off) as f64 * sx + ox;
        let wy = rd_i32(buf, p_off + 4) as f64 * sy + oy;
        let wz = rd_i32(buf, p_off + 8) as f64 * sz + oz;
        xyz_out[out_i * 3] = (wx - cx) as f32;
        xyz_out[out_i * 3 + 1] = (wy - cy) as f32;
        xyz_out[out_i * 3 + 2] = (wz - cz) as f32;

        let raw_int = rd_u16(buf, p_off + 12);
        let inten8 = if raw_int > 255 { (raw_int >> 8) as u8 } else { raw_int as u8 };
        inten_out[out_i] = inten8;

        let cls = if pdrf >= 6 {
            buf[p_off + cls_off]
        } else {
            buf[p_off + cls_off] & 0x1f
        };

        let (r, g, b) = if let Some(ro) = rgb_off {
            if p_off + ro + 6 <= buf_len {
                let rr = rd_u16(buf, p_off + ro);
                let gg = rd_u16(buf, p_off + ro + 2);
                let bb = rd_u16(buf, p_off + ro + 4);
                let to8 = |v: u16| if v > 255 { (v >> 8) as u8 } else { v as u8 };
                (to8(rr), to8(gg), to8(bb))
            } else {
                (inten8, inten8, inten8)
            }
        } else {
            let t = ((wz - min_z) / z_span).clamp(0.0, 1.0);
            (
                (55.0 + t * 185.0) as u8,
                (115.0 + (1.0 - (t - 0.5).abs() * 2.0) * 115.0) as u8,
                (215.0 - t * 145.0) as u8,
            )
        };

        rgba_out[out_i * 4] = r;
        rgba_out[out_i * 4 + 1] = g;
        rgba_out[out_i * 4 + 2] = b;
        rgba_out[out_i * 4 + 3] = cls;
    }

    meta[0] = cx;
    meta[1] = cy;
    meta[2] = cz;
    meta[3] = min_z;
    meta[4] = max_z;
    meta[5] = actual as f64;
    actual as u32
}

/// Parses a LAS 1.4 Header + first COPC Info VLR (375 B header + 54 B VLR header + 160 B `copc` payload = 589 B)
/// into `out_info_f64` (16 x f64):
///   0..2: center[3], 3: halfsize, 4: spacing,
///   5: root_hier_offset, 6: root_hier_size,
///   7..9: scale[3], 10..12: offset[3],
///   13: pdrf, 14: point_record_len, 15: total_points
/// Returns 0 on success, negative error code on invalid LAS/COPC.
#[no_mangle]
pub extern "C" fn copc_parse_header_vlr(
    buf_ptr: *const u8,
    buf_len: usize,
    out_info_f64: *mut f64,
) -> i32 {
    if buf_ptr.is_null() || out_info_f64.is_null() || buf_len < 375 {
        return -1;
    }
    let buf = unsafe { std::slice::from_raw_parts(buf_ptr, buf_len) };
    if &buf[0..4] != b"LASF" {
        return -2;
    }
    let header_size = rd_u16(buf, 94) as usize;
    let num_vlrs = rd_u32(buf, 100) as usize;
    let pdrf = (buf[104] & 0x3f) as f64;
    let rec_len = rd_u16(buf, 105) as f64;
    let sx = rd_f64(buf, 131);
    let sy = rd_f64(buf, 139);
    let sz = rd_f64(buf, 147);
    let ox = rd_f64(buf, 155);
    let oy = rd_f64(buf, 163);
    let oz = rd_f64(buf, 171);
    let total_pts = rd_u64(buf, 247) as f64;

    // Scan VLRs for user_id == "copc" and record_id == 1
    let mut off = header_size;
    for _ in 0..num_vlrs {
        if off + 54 > buf_len {
            break;
        }
        let user_id = &buf[off + 2..off + 18];
        let rec_id = rd_u16(buf, off + 18);
        let payload_len = rd_u16(buf, off + 20) as usize;
        let payload_off = off + 54;
        if user_id.starts_with(b"copc") && rec_id == 1 && payload_len >= 64 && payload_off + 64 <= buf_len {
            let out = unsafe { std::slice::from_raw_parts_mut(out_info_f64, 16) };
            out[0] = rd_f64(buf, payload_off + 0);   // center_x
            out[1] = rd_f64(buf, payload_off + 8);   // center_y
            out[2] = rd_f64(buf, payload_off + 16);  // center_z
            out[3] = rd_f64(buf, payload_off + 24);  // halfsize
            out[4] = rd_f64(buf, payload_off + 32);  // spacing
            out[5] = rd_u64(buf, payload_off + 40) as f64; // root_hier_offset
            out[6] = rd_u64(buf, payload_off + 48) as f64; // root_hier_size
            out[7] = sx;
            out[8] = sy;
            out[9] = sz;
            out[10] = ox;
            out[11] = oy;
            out[12] = oz;
            out[13] = pdrf;
            out[14] = rec_len;
            out[15] = total_pts;
            return 0;
        }
        off = payload_off + payload_len;
    }
    -3
}

/// Parses a COPC 32-byte-per-entry hierarchy page into flat `i32` tuples of 8 words:
/// `[level, x, y, z, offset_lo, offset_hi, byte_size, point_count]`.
#[no_mangle]
pub extern "C" fn copc_parse_hierarchy_page(
    page_ptr: *const u8,
    page_len: usize,
    out_entries_ptr: *mut i32,
    max_entries: usize,
) -> u32 {
    if page_ptr.is_null() || out_entries_ptr.is_null() || page_len < 32 {
        return 0;
    }
    let count = (page_len / 32).min(max_entries);
    let page = unsafe { std::slice::from_raw_parts(page_ptr, count * 32) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_entries_ptr, count * 8) };
    for i in 0..count {
        let o = i * 32;
        out[i * 8 + 0] = rd_i32(page, o + 0);  // level
        out[i * 8 + 1] = rd_i32(page, o + 4);  // x
        out[i * 8 + 2] = rd_i32(page, o + 8);  // y
        out[i * 8 + 3] = rd_i32(page, o + 12); // z
        let off64 = rd_u64(page, o + 16);
        out[i * 8 + 4] = (off64 & 0xffff_ffff) as i32;
        out[i * 8 + 5] = (off64 >> 32) as i32;
        out[i * 8 + 6] = rd_i32(page, o + 24); // byte_size
        out[i * 8 + 7] = rd_i32(page, o + 28); // point_count (-1 => child hierarchy page!)
    }
    count as u32
}

/// Scans LAS 1.4 header VLRs for the `laszip encoded` VLR (`record_id == 22204`) required to
/// decompress COPC octree LAZ chunks! Writes `[payload_offset, payload_len]` into `out_off_len`.
/// Returns 0 on success, negative on not found / invalid header.
#[no_mangle]
pub extern "C" fn copc_extract_laszip_vlr(
    buf_ptr: *const u8,
    buf_len: usize,
    out_off_len_ptr: *mut u32,
) -> i32 {
    if buf_ptr.is_null() || out_off_len_ptr.is_null() || buf_len < 375 {
        return -1;
    }
    let buf = unsafe { std::slice::from_raw_parts(buf_ptr, buf_len) };
    if &buf[0..4] != b"LASF" {
        return -2;
    }
    let header_size = rd_u16(buf, 94) as usize;
    let num_vlrs = rd_u32(buf, 100) as usize;
    let mut off = header_size;
    for _ in 0..num_vlrs {
        if off + 54 > buf_len {
            break;
        }
        let user_id = &buf[off + 2..off + 18];
        let rec_id = rd_u16(buf, off + 18);
        let payload_len = rd_u16(buf, off + 20) as usize;
        let payload_off = off + 54;
        if user_id.starts_with(b"laszip encoded") && rec_id == 22204 && payload_off + payload_len <= buf_len {
            let out = unsafe { std::slice::from_raw_parts_mut(out_off_len_ptr, 2) };
            out[0] = payload_off as u32;
            out[1] = payload_len as u32;
            return 0;
        }
        off = payload_off + payload_len;
    }
    -3
}

/// Decompresses ONE raw COPC 1.0 LAZ v1.4 octree node chunk (no chunk table!) directly in pure Rust
/// WASM using `laz` (`LayeredPointRecordDecompressor` / `SequentialPointRecordDecompressor`), applies
/// exact IEEE-754 Float64 camera-relative origin subtraction `(i32 * scale + offset) - origin`, and
/// outputs local Float32 XYZ + RGBA (with ASPRS class in A) + 8-bit intensity!
///
/// `params_f64` (11 x f64): `[sx, sy, sz, ox, oy, oz, originX, originY, originZ, minZ, maxZ]`
/// Returns decoded point count on success, 0 on error.
#[no_mangle]
pub extern "C" fn copc_decode_laz_chunk_to_local_f32(
    chunk_ptr: *const u8,
    chunk_len: usize,
    vlr_ptr: *const u8,
    vlr_len: usize,
    point_count: usize,
    pdrf: u32,
    rec_len: usize,
    params_f64_ptr: *const f64,
    out_xyz_ptr: *mut f32,
    out_rgba_ptr: *mut u8,
    out_inten_ptr: *mut u8,
) -> u32 {
    if chunk_ptr.is_null()
        || vlr_ptr.is_null()
        || params_f64_ptr.is_null()
        || out_xyz_ptr.is_null()
        || out_rgba_ptr.is_null()
        || out_inten_ptr.is_null()
        || chunk_len == 0
        || vlr_len < 34
        || point_count == 0
        || rec_len < 20
        || rec_len > 512
    {
        return 0;
    }

    let chunk = unsafe { std::slice::from_raw_parts(chunk_ptr, chunk_len) };
    let vlr_bytes = unsafe { std::slice::from_raw_parts(vlr_ptr, vlr_len) };
    let params = unsafe { std::slice::from_raw_parts(params_f64_ptr, 11) };
    let xyz_out = unsafe { std::slice::from_raw_parts_mut(out_xyz_ptr, point_count * 3) };
    let rgba_out = unsafe { std::slice::from_raw_parts_mut(out_rgba_ptr, point_count * 4) };
    let inten_out = unsafe { std::slice::from_raw_parts_mut(out_inten_ptr, point_count) };

    use laz::record::RecordDecompressor;
    let Ok(vlr) = laz::LazVlr::read_from(&mut std::io::Cursor::new(vlr_bytes)) else {
        return 0;
    };
    // P1-12 safety: verify LASzip VLR item byte size matches header rec_len so `laz` can never panic!
    let vlr_rec_len = vlr.items_size() as usize;
    if vlr_rec_len < 20 || vlr_rec_len > 512 || vlr_rec_len > rec_len {
        return 0;
    }

    let sx = params[0];
    let sy = params[1];
    let sz = params[2];
    let ox = params[3];
    let oy = params[4];
    let oz = params[5];
    let orig_x = params[6];
    let orig_y = params[7];
    let orig_z = params[8];
    let min_z = params[9];
    let z_span = (params[10] - min_z).max(1.0);

    let rgb_off: Option<usize> = match pdrf & 0x3f {
        2 => Some(20),
        3 | 5 => Some(28),
        7 | 8 | 10 => Some(30),
        _ => None,
    };
    let cls_off: usize = if (pdrf & 0x3f) >= 6 { 16 } else { 15 };

    let is_layered = rd_u16(vlr_bytes, 0) == 3; // LASzip VLR byte 0..2: 3 = LayeredChunked (LAS 1.4 / COPC 1.0)
    let mut decomp: Box<dyn RecordDecompressor<std::io::Cursor<&[u8]>>> =
        if is_layered {
            let mut d = laz::record::LayeredPointRecordDecompressor::new(std::io::Cursor::new(chunk));
            if d.set_fields_from(vlr.items()).is_err() {
                return 0;
            }
            Box::new(d)
        } else {
            let mut d = laz::record::SequentialPointRecordDecompressor::new(std::io::Cursor::new(chunk));
            if d.set_fields_from(vlr.items()).is_err() {
                return 0;
            }
            Box::new(d)
        };

    let mut rec = vec![0u8; rec_len];
    let mut decoded = 0usize;
    for i in 0..point_count {
        if decomp.decompress_next(&mut rec).is_err() {
            break;
        }
        let wx = rd_i32(&rec, 0) as f64 * sx + ox;
        let wy = rd_i32(&rec, 4) as f64 * sy + oy;
        let wz = rd_i32(&rec, 8) as f64 * sz + oz;
        xyz_out[i * 3] = (wx - orig_x) as f32;
        xyz_out[i * 3 + 1] = (wy - orig_y) as f32;
        xyz_out[i * 3 + 2] = (wz - orig_z) as f32;

        let raw_int = rd_u16(&rec, 12);
        let inten8 = if raw_int > 255 { (raw_int >> 8) as u8 } else { raw_int as u8 };
        inten_out[i] = inten8;

        let cls = if (pdrf & 0x3f) >= 6 {
            rec[cls_off]
        } else {
            rec[cls_off] & 0x1f
        };

        let (r, g, b) = if let Some(ro) = rgb_off {
            if ro + 6 <= rec_len {
                let rr = rd_u16(&rec, ro);
                let gg = rd_u16(&rec, ro + 2);
                let bb = rd_u16(&rec, ro + 4);
                let to8 = |v: u16| if v > 255 { (v >> 8) as u8 } else { v as u8 };
                (to8(rr), to8(gg), to8(bb))
            } else {
                (inten8, inten8, inten8)
            }
        } else {
            let t = ((wz - min_z) / z_span).clamp(0.0, 1.0);
            (
                (55.0 + t * 185.0) as u8,
                (115.0 + (1.0 - (t - 0.5).abs() * 2.0) * 115.0) as u8,
                (215.0 - t * 145.0) as u8,
            )
        };
        rgba_out[i * 4] = r;
        rgba_out[i * 4 + 1] = g;
        rgba_out[i * 4 + 2] = b;
        rgba_out[i * 4 + 3] = cls;
        decoded += 1;
    }

    decoded as u32
}
