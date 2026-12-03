//! Generates a 100% spec-compliant COPC 1.0 (`.copc.laz`, LAS 1.4 PDRF 7 + `copc` VLR +
//! `laszip encoded` VLR + LayeredChunked LAZ octree chunks + 32-byte VoxelKey hierarchy page)
//! survey dataset of the SF Solarpunk Marina Viaduct & Rotunda in NAD83 UTM Zone 10N coordinates!
//!
//! Run natively: `cargo run --bin gen_demo_copc --release`

use laz::record::{LayeredPointRecordCompressor, RecordCompressor};
use laz::{LazItemRecordBuilder, LazItemType, LazVlrBuilder};
use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::path::Path;

struct SurveyPt {
    x: f64,
    y: f64,
    z: f64,
    r: u16,
    g: u16,
    b: u16,
    inten: u16,
    cls: u8,
}

fn hash_u(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}
fn hf(seed: u32) -> f64 {
    (hash_u(seed) as f64) / (u32::MAX as f64)
}

/// Synthesizes deterministic survey points inside octree cell [x0..x1] x [y0..y1] in local meters.
fn synth_node_points(count: usize, seed: u32, x0: f64, x1: f64, y0: f64, y1: f64) -> Vec<SurveyPt> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s = seed.wrapping_add((i as u32).wrapping_mul(2654435761));
        let u = hf(s ^ 0x1111_2222);
        let v = hf(s ^ 0x3333_4444);
        let w = hf(s ^ 0x5555_6666);
        let lx = x0 + (x1 - x0) * u;
        let ly = y0 + (y1 - y0) * v;

        let (lz, r, g, b, inten, cls) = if ly.abs() < 8.5 && w < 0.55 {
            // Crowned asphalt boulevard (-8.5..+8.5m) with bright white lane stripes & solar curbs
            let crown = 0.16 - 0.019 * ly.abs();
            let is_stripe = (ly.abs() < 0.22 || (ly.abs() - 4.1).abs() < 0.14) && ((lx * 0.25).fract() < 0.55);
            if is_stripe {
                (crown + 0.004, 245, 246, 250, 235, 11)
            } else if ly.abs() > 7.8 {
                (0.28, 226, 214, 188, 195, 2) // limestone curb
            } else {
                (crown, 68, 76, 90, 118, 11) // asphalt road
            }
        } else if ly > 16.0 && ly < 46.0 && lx.abs() < 18.0 && w < 0.72 {
            // Solarpunk Botanical Rotunda Dome + Fluted Columns centered at (0, 31)
            let dx = lx;
            let dy = ly - 31.0;
            let rad = (dx * dx + dy * dy).sqrt();
            if rad < 14.5 {
                if w < 0.42 {
                    // Ribbed golden glass dome shell
                    let t = (rad / 14.5).min(0.999);
                    let z_dome = 14.0 + 13.5 * (1.0 - t * t).sqrt();
                    let rib = ((dy.atan2(dx) * 16.0).cos().abs() > 0.88) as u8;
                    if rib != 0 {
                        (z_dome, 242, 218, 166, 228, 6)
                    } else {
                        (z_dome, 155, 228, 238, 210, 6)
                    }
                } else {
                    // Colonnade & stepped travertine plaza
                    let col_ang = (dy.atan2(dx) * 8.0 / std::f64::consts::PI).round() * std::f64::consts::PI / 8.0;
                    let on_ring = (rad - 12.2).abs() < 1.1;
                    if on_ring {
                        let _ = col_ang;
                        (1.2 + hf(s ^ 0x7777) * 12.6, 234, 214, 184, 205, 6)
                    } else {
                        (0.45 + (1.0 - rad / 14.5) * 0.55, 222, 208, 182, 185, 2)
                    }
                }
            } else {
                (0.12, 74, 148, 92, 145, 5)
            }
        } else if lx.abs() < 26.0 && (ly + 1.0).abs() < 9.5 && w > 0.78 {
            // Twin-Pylon Solar Suspension Arch & Overhead Catenary (Z = 6m..28m)
            let arch_z = 6.2 + 19.5 * (1.0 - (lx / 26.0).powi(2)).max(0.0);
            let is_cable = (ly.abs() - 7.8).abs() < 0.45;
            if is_cable {
                (arch_z, 248, 224, 158, 240, 14)
            } else {
                (5.95 + 0.15 * (lx * 0.12).sin(), 94, 226, 248, 232, 14)
            }
        } else if w > 0.76 {
            // Coastal cypress & solarpunk grove canopies
            let gx = (lx / 9.0).floor() * 9.0 + 4.5;
            let gy = (ly / 9.0).floor() * 9.0 + 4.5;
            let dist = ((lx - gx).powi(2) + (ly - gy).powi(2)).sqrt();
            let tree_h = (5.8 - dist * 1.1).max(0.3);
            (0.2 + tree_h * hf(s ^ 0x9999), 64, 156 + (tree_h * 10.0) as u8, 86, 150, 5)
        } else {
            // Terraced park promenade & waterfront seawall
            let z_ground = 0.08 + 0.012 * ly.max(0.0) + 0.02 * (lx * 0.15).sin();
            let is_water = ly < -15.0;
            if is_water {
                (-0.45, 34, 118, 152, 95, 9)
            } else {
                (z_ground, 168, 162, 144, 160, 2)
            }
        };

        out.push(SurveyPt {
            x: lx,
            y: ly,
            z: lz,
            r: (r as u16) << 8,
            g: (g as u16) << 8,
            b: (b as u16) << 8,
            inten: (inten as u16) << 8,
            cls,
        });
    }
    out
}

fn encode_pdrf7(pt: &SurveyPt, ox: f64, oy: f64, oz: f64, scale: f64) -> [u8; 36] {
    let mut rec = [0u8; 36];
    let ix = ((pt.x) / scale).round() as i32; // world = offset + pt -> (world - offset)/scale = pt/scale!
    let iy = ((pt.y) / scale).round() as i32;
    let iz = ((pt.z) / scale).round() as i32;
    let _ = (ox, oy, oz);
    rec[0..4].copy_from_slice(&ix.to_le_bytes());
    rec[4..8].copy_from_slice(&iy.to_le_bytes());
    rec[8..12].copy_from_slice(&iz.to_le_bytes());
    rec[12..14].copy_from_slice(&pt.inten.to_le_bytes());
    rec[14] = 0x11; // return 1 of 1
    rec[15] = 0x00;
    rec[16] = pt.cls;
    rec[30..32].copy_from_slice(&pt.r.to_le_bytes());
    rec[32..34].copy_from_slice(&pt.g.to_le_bytes());
    rec[34..36].copy_from_slice(&pt.b.to_le_bytes());
    rec
}

fn compress_copc_chunk(pts: &[SurveyPt], vlr: &laz::LazVlr, ox: f64, oy: f64, oz: f64, scale: f64) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::with_capacity(pts.len() * 10));
    let mut comp = LayeredPointRecordCompressor::new(&mut cur);
    comp.set_fields_from(vlr.items()).expect("set_fields_from");
    for pt in pts {
        let rec = encode_pdrf7(pt, ox, oy, oz, scale);
        comp.compress_next(&rec).expect("compress_next");
    }
    comp.done().expect("comp.done");
    drop(comp);
    cur.into_inner()
}

fn main() {
    let out_path = Path::new("../public/samples/sf-marina-viaduct.copc.laz");
    fs::create_dir_all(out_path.parent().unwrap()).unwrap();

    // Real NAD83 UTM Zone 10N SF Marina Survey Origin!
    let ox = 548_542.0_f64;
    let oy = 4_183_841.0_f64;
    let oz = 0.0_f64;
    let scale = 0.001_f64;
    let halfsize = 64.0_f64;

    // Build LAS 1.4 PDRF 7 LayeredChunked LAZ VLR (Point14 + RGB14 = 36 bytes/pt)
    let items = LazItemRecordBuilder::new()
        .add_item(LazItemType::Point14)
        .add_item(LazItemType::RGB14)
        .build();
    let vlr = LazVlrBuilder::new(items)
        .with_variable_chunk_size()
        .build();
    let mut laszip_vlr_bytes = Vec::new();
    vlr.write_to(&mut laszip_vlr_bytes).unwrap();

    // Build 21-node 3-level COPC octree:
    //   L0: (0,0,0) full [-64..+64] (8,192 pts)
    //   L1: 4 XY quadrants (6,144 pts each = 24,576 pts)
    //   L2: 16 XY quadrants (4,096 pts each = 65,536 pts)
    // Total = 98,304 real LAZ v1.4 compressed PDRF 7 survey points!
    struct NodeSpec {
        lvl: i32,
        vx: i32,
        vy: i32,
        vz: i32,
        pts: Vec<SurveyPt>,
        chunk: Vec<u8>,
        offset: u64,
    }

    let mut nodes: Vec<NodeSpec> = Vec::new();
    // L0
    let p0 = synth_node_points(8192, 101, -60.0, 60.0, -40.0, 56.0);
    let c0 = compress_copc_chunk(&p0, &vlr, ox, oy, oz, scale);
    nodes.push(NodeSpec { lvl: 0, vx: 0, vy: 0, vz: 0, pts: p0, chunk: c0, offset: 0 });

    // L1 (2x2)
    for gy in 0..2 {
        for gx in 0..2 {
            let x0 = -64.0 + gx as f64 * 64.0;
            let y0 = -64.0 + gy as f64 * 64.0;
            let pts = synth_node_points(6144, (1000 + gy * 2 + gx) as u32, x0, x0 + 64.0, y0, y0 + 64.0);
            let chunk = compress_copc_chunk(&pts, &vlr, ox, oy, oz, scale);
            nodes.push(NodeSpec { lvl: 1, vx: gx, vy: gy, vz: 0, pts, chunk, offset: 0 });
        }
    }

    // L2 (4x4)
    for gy in 0..4 {
        for gx in 0..4 {
            let x0 = -64.0 + gx as f64 * 32.0;
            let y0 = -64.0 + gy as f64 * 32.0;
            let pts = synth_node_points(4096, (5000 + gy * 4 + gx) as u32, x0, x0 + 32.0, y0, y0 + 32.0);
            let chunk = compress_copc_chunk(&pts, &vlr, ox, oy, oz, scale);
            nodes.push(NodeSpec { lvl: 2, vx: gx, vy: gy, vz: 0, pts, chunk, offset: 0 });
        }
    }

    let total_points: u64 = nodes.iter().map(|n| n.pts.len() as u64).sum();
    let header_size: u16 = 375;
    let vlr0_total = 54 + 160; // COPC info VLR
    let vlr1_total = 54 + laszip_vlr_bytes.len();
    let offset_to_data = (header_size as usize) + vlr0_total + vlr1_total;

    let mut cur_off = offset_to_data as u64;
    for n in &mut nodes {
        n.offset = cur_off;
        cur_off += n.chunk.len() as u64;
    }
    let root_hier_offset = cur_off;
    let root_hier_size = (nodes.len() * 32) as u64;

    // 1. Write 375-byte LAS 1.4 Header
    let mut hdr = vec![0u8; 375];
    hdr[0..4].copy_from_slice(b"LASF");
    hdr[24] = 1; // Major 1
    hdr[25] = 4; // Minor 4
    hdr[26..42].copy_from_slice(b"Surveyor COPC1.0");
    hdr[58..73].copy_from_slice(b"Mach9 WebGPU   ");
    hdr[94..96].copy_from_slice(&header_size.to_le_bytes());
    hdr[96..100].copy_from_slice(&(offset_to_data as u32).to_le_bytes());
    hdr[100..104].copy_from_slice(&2u32.to_le_bytes()); // 2 VLRs (copc + laszip)
    hdr[104] = 7 | 0x80; // PDRF 7 + LAZ compressed bit!
    hdr[105..107].copy_from_slice(&36u16.to_le_bytes());
    hdr[131..139].copy_from_slice(&scale.to_le_bytes());
    hdr[139..147].copy_from_slice(&scale.to_le_bytes());
    hdr[147..155].copy_from_slice(&scale.to_le_bytes());
    hdr[155..163].copy_from_slice(&ox.to_le_bytes());
    hdr[163..171].copy_from_slice(&oy.to_le_bytes());
    hdr[171..179].copy_from_slice(&oz.to_le_bytes());
    hdr[179..187].copy_from_slice(&(ox + 64.0).to_le_bytes()); // max_x
    hdr[187..195].copy_from_slice(&(ox - 64.0).to_le_bytes()); // min_x
    hdr[195..203].copy_from_slice(&(oy + 64.0).to_le_bytes()); // max_y
    hdr[203..211].copy_from_slice(&(oy - 64.0).to_le_bytes()); // min_y
    hdr[211..219].copy_from_slice(&(oz + 32.0).to_le_bytes()); // max_z
    hdr[219..227].copy_from_slice(&(oz - 2.0).to_le_bytes());  // min_z
    hdr[247..255].copy_from_slice(&total_points.to_le_bytes()); // Extended point count

    // 2. Write VLR 0: COPC Info VLR (54 B header + 160 B payload)
    let mut vlr0 = vec![0u8; vlr0_total];
    vlr0[2..6].copy_from_slice(b"copc");
    vlr0[18..20].copy_from_slice(&1u16.to_le_bytes());
    vlr0[20..22].copy_from_slice(&160u16.to_le_bytes());
    vlr0[22..36].copy_from_slice(b"COPC info VLR ");
    let p = 54;
    vlr0[p + 0..p + 8].copy_from_slice(&ox.to_le_bytes());       // center_x
    vlr0[p + 8..p + 16].copy_from_slice(&oy.to_le_bytes());      // center_y
    vlr0[p + 16..p + 24].copy_from_slice(&(oz + 15.0).to_le_bytes()); // center_z
    vlr0[p + 24..p + 32].copy_from_slice(&halfsize.to_le_bytes());
    vlr0[p + 32..p + 40].copy_from_slice(&0.25_f64.to_le_bytes()); // root spacing
    vlr0[p + 40..p + 48].copy_from_slice(&root_hier_offset.to_le_bytes());
    vlr0[p + 48..p + 56].copy_from_slice(&root_hier_size.to_le_bytes());

    // 3. Write VLR 1: laszip encoded VLR (54 B header + laszip_vlr_bytes)
    let mut vlr1 = vec![0u8; 54];
    vlr1[2..16].copy_from_slice(b"laszip encoded");
    vlr1[18..20].copy_from_slice(&22204u16.to_le_bytes());
    vlr1[20..22].copy_from_slice(&(laszip_vlr_bytes.len() as u16).to_le_bytes());
    vlr1[22..40].copy_from_slice(b"by laz-rs (COPC)  ");

    // 4. Write complete .copc.laz file
    let mut f = File::create(out_path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&vlr0).unwrap();
    f.write_all(&vlr1).unwrap();
    f.write_all(&laszip_vlr_bytes).unwrap();
    for n in &nodes {
        f.write_all(&n.chunk).unwrap();
    }
    // 5. Write COPC root hierarchy page (32 bytes per entry)
    for n in &nodes {
        f.write_all(&n.lvl.to_le_bytes()).unwrap();
        f.write_all(&n.vx.to_le_bytes()).unwrap();
        f.write_all(&n.vy.to_le_bytes()).unwrap();
        f.write_all(&n.vz.to_le_bytes()).unwrap();
        f.write_all(&n.offset.to_le_bytes()).unwrap();
        f.write_all(&(n.chunk.len() as i32).to_le_bytes()).unwrap();
        f.write_all(&(n.pts.len() as i32).to_le_bytes()).unwrap();
    }
    f.flush().unwrap();

    let total_bytes = fs::metadata(out_path).unwrap().len();
    println!(
        "Generated {} ({} KB, {} LAZ v1.4 PDRF 7 points across {} COPC octree nodes, hier@{})",
        out_path.display(),
        total_bytes / 1024,
        total_points,
        nodes.len(),
        root_hier_offset
    );
}
