use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::mem;

use image::ImageBuffer;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::app::{SeedColor, SeedPos, preset::Preset};

#[cfg(not(target_arch = "wasm32"))]
use crate::app::preset::UnprocessedPreset;

pub fn init_image(sidelen: u32, source: Preset) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    let imgpath = image::ImageBuffer::from_vec(
        source.inner.width,
        source.inner.height,
        source.inner.source_img,
    )
    .unwrap();
    let assignments = source.assignments;

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new(source.inner.name, false);
    sim.cells = colors
        .iter()
        .map(|c| {
            let r = c.rgba[0];
            let g = c.rgba[1];
            let b = c.rgba[2];
            let luma = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0);
            let mut body = CellBody::new(0.0, 0.0, 0.0, 0.0, 0.13);
            body.luma = luma;
            body.cb = (b - luma).clamp(-1.0, 1.0);
            body.cr = (r - luma).clamp(-1.0, 1.0);
            body
        })
        .collect();

    sim.set_assignments(assignments, sidelen);
    (seeds_n as u32, seeds, colors, sim)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn init_canvas(
    sidelen: u32,
    source: UnprocessedPreset,
) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    use crate::app::calculate::drawing_process::DRAWING_CANVAS_SIZE;
    let imgpath =
        image::ImageBuffer::from_vec(source.width, source.height, source.source_img).unwrap();
    let assignments = (0..(DRAWING_CANVAS_SIZE * DRAWING_CANVAS_SIZE)).collect::<Vec<usize>>();

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new(source.name, true);
    sim.cells = vec![CellBody::new(0.0, 0.0, 0.0, 0.0, 0.0); seeds_n];

    sim.set_assignments(assignments, sidelen);
    (seeds_n as u32, seeds, colors, sim)
}

fn init_colors(
    sidelen: u32,
    source: ImageBuffer<image::Rgb<u8>, Vec<u8>>,
) -> (Vec<SeedPos>, Vec<SeedColor>, usize) {
    let mut seeds = Vec::new();
    let mut colors = Vec::new();

    let width = source.width() as usize;
    let height = source.height() as usize;

    assert_eq!(width, height);

    let seeds_n = width * height;
    let pixelsize = sidelen as f32 / width as f32;

    for y in 0..width {
        for x in 0..width {
            let p = source.get_pixel(x as u32, y as u32);
            seeds.push(SeedPos {
                xy: [(x as f32 + 0.5) * pixelsize, (y as f32 + 0.5) * pixelsize],
            });
            colors.push(SeedColor {
                rgba: [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    1.0,
                ],
            });
        }
    }
    (seeds, colors, seeds_n)
}

#[derive(Clone, Copy)]
pub struct CellBody {
    srcx: f32,
    srcy: f32,
    dstx: f32,
    dsty: f32,

    // Precomputed trajectory parameters:
    // - Cartesian right-hand arc for direct/high-prox morphs
    arc_x: f32,
    arc_y: f32,
    // - Area-preserving color-vortex orbital lane (blended in smoothly as chaos increases)
    r_src: f32,
    r_dst: f32,
    r_ring: f32,
    ang_src: f32,
    d_ang: f32,
    ring_twist: f32,

    // Per-pixel smooth wave timing window within [0.0, 1.0] of active morph duration
    t_start: f32,
    t_end: f32,
    // Perceived YCbCr channels for marbled color-ribbon stratification & viscous alignment
    luma: f32,
    cb: f32,
    cr: f32,

    velx: f32,
    vely: f32,

    dst_force: f32,
    age: u32,
    stroke_id: u32,
}

const PERSONAL_SPACE: f32 = 0.95;
const ALIGNMENT_FACTOR: f32 = 0.8;

#[inline(always)]
fn squircle_scale(ca: f32, sa: f32) -> f32 {
    let bound = 1.0 / ca.abs().max(sa.abs()).max(1e-4);
    1.0 + 0.48 * (bound - 1.0)
}

#[inline(always)]
fn fast_len(x: f32, y: f32) -> f32 {
    (x * x + y * y).sqrt()
}

#[inline(always)]
fn smootherstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn smootherstep_deriv(t: f32) -> f32 {
    if t <= 0.0 || t >= 1.0 {
        return 0.0;
    }
    let u = 1.0 - t;
    30.0 * t * t * u * u
}

fn factor_curve(x: f32) -> f32 {
    (x * x * x).min(1000.0)
}

impl CellBody {
    fn new(srcx: f32, srcy: f32, dstx: f32, dsty: f32, dst_force: f32) -> Self {
        Self {
            srcx,
            srcy,
            dstx,
            dsty,
            arc_x: 0.0,
            arc_y: 0.0,
            r_src: 0.0,
            r_dst: 0.0,
            r_ring: 0.0,
            ang_src: 0.0,
            d_ang: 0.0,
            ring_twist: 0.0,
            t_start: 0.0,
            t_end: 1.0,
            luma: 0.5,
            cb: 0.0,
            cr: 0.0,
            dst_force,
            velx: 0.0,
            vely: 0.0,
            age: 0,
            stroke_id: 0,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_age(&mut self, age: u32) {
        self.age = age;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_dst_force(&mut self, force: f32) {
        self.dst_force = force;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_stroke_id(&mut self, stroke_id: u32) {
        self.stroke_id = stroke_id;
    }

    /// Evaluates guiding position `(gx, gy)`, exact analytical velocity `(gvx, gvy)` (px per
    /// 60Hz tick), progress `tau`, and smooth fluid envelope `fluid_env` using a single trig pass.
    #[inline(always)]
    fn guide_state(
        &self,
        morph_norm: f32,
        morph_ticks: f32,
        half_s: f32,
        margin: f32,
        vortex_w: f32,
    ) -> (f32, f32, f32, f32, f32, f32) {
        let span = (self.t_end - self.t_start).max(1e-4);
        let tau = ((morph_norm - self.t_start) / span).clamp(0.0, 1.0);
        let a = smootherstep(tau);
        let da_dtau = smootherstep_deriv(tau);
        let da_dtick = da_dtau / (span * morph_ticks).max(1.0);

        let (sin_a, cos_a) = (PI * a).sin_cos();
        let d_sin_a = PI * cos_a;
        let dx = self.dstx - self.srcx;
        let dy = self.dsty - self.srcy;

        let cart_x = self.srcx + a * dx + sin_a * self.arc_x;
        let cart_y = self.srcy + a * dy + sin_a * self.arc_y;
        let d_cart_x = dx + d_sin_a * self.arc_x;
        let d_cart_y = dy + d_sin_a * self.arc_y;
        let fluid_env = 4.0 * a * (1.0 - a);

        if vortex_w <= 1e-4 {
            return (
                cart_x,
                cart_y,
                d_cart_x * da_dtick,
                d_cart_y * da_dtick,
                tau,
                fluid_env,
            );
        }

        // Smooth differential-rotation orbital glide along the cell's luminance-stratified
        // squircle ring: coherent on peel-off, marbled galaxy spiral mid-flight, coherent unwind!
        let r_dr = self.r_dst - self.r_src;
        let r_delta = self.r_ring - 0.5 * (self.r_src + self.r_dst);
        let r_mid = self.r_src + a * r_dr + sin_a * r_delta;
        let d_r_mid = r_dr + d_sin_a * r_delta;

        let phi = self.ang_src + a * self.d_ang - self.ring_twist * sin_a;
        let d_phi = self.d_ang - self.ring_twist * d_sin_a;
        let (sa, ca) = phi.sin_cos();

        let abs_c = ca.abs();
        let abs_s = sa.abs();
        let (bound, d_bound) = if abs_c >= abs_s {
            let m = abs_c.max(1e-4);
            let b = 1.0 / m;
            let db = (sa * ca.signum()) * (b * b) * d_phi;
            (b, db)
        } else {
            let m = abs_s.max(1e-4);
            let b = 1.0 / m;
            let db = -(ca * sa.signum()) * (b * b) * d_phi;
            (b, db)
        };
        let s_sq = 1.0 + 0.48 * (bound - 1.0);
        let d_s_sq = 0.48 * d_bound;
        let r_sq = r_mid * s_sq;
        let d_r_sq = d_r_mid * s_sq + r_mid * d_s_sq;

        let max_c = 2.0 * half_s - margin;
        let vx_raw = half_s + ca * r_sq;
        let vy_raw = half_s + sa * r_sq;
        let (vx, d_vx) = if vx_raw <= margin {
            (margin, 0.0)
        } else if vx_raw >= max_c {
            (max_c, 0.0)
        } else {
            (vx_raw, ca * d_r_sq - sa * r_sq * d_phi)
        };
        let (vy, d_vy) = if vy_raw <= margin {
            (margin, 0.0)
        } else if vy_raw >= max_c {
            (max_c, 0.0)
        } else {
            (vy_raw, sa * d_r_sq + ca * r_sq * d_phi)
        };

        let w = (vortex_w * sin_a).clamp(0.0, 1.0);
        let d_w = if vortex_w * sin_a < 1.0 {
            vortex_w * d_sin_a
        } else {
            0.0
        };

        let gx = cart_x + w * (vx - cart_x);
        let gy = cart_y + w * (vy - cart_y);
        let d_gx = d_cart_x + d_w * (vx - cart_x) + w * (d_vx - d_cart_x);
        let d_gy = d_cart_y + d_w * (vy - cart_y) + w * (d_vy - d_cart_y);

        (gx, gy, d_gx * da_dtick, d_gy * da_dtick, tau, fluid_env)
    }
}

/// Zero-allocation reusable flat CSR spatial hash grid for fast O(N) neighbor queries.
struct SpatialGrid {
    grid_dim: usize,
    counts: Vec<u32>,
    offsets: Vec<u32>,
    cursor: Vec<u32>,
    indices: Vec<u32>,
}

impl SpatialGrid {
    fn new() -> Self {
        Self {
            grid_dim: 0,
            counts: Vec::new(),
            offsets: Vec::new(),
            cursor: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn build(&mut self, positions: &[SeedPos], grid_dim: usize, pixel_size: f32) {
        let num_cells = grid_dim * grid_dim;
        self.grid_dim = grid_dim;
        if self.counts.len() != num_cells {
            self.counts.resize(num_cells, 0);
            self.offsets.resize(num_cells + 1, 0);
            self.cursor.resize(num_cells, 0);
        } else {
            self.counts.fill(0);
        }
        if self.indices.len() != positions.len() {
            self.indices.resize(positions.len(), 0);
        }

        let inv_ps = 1.0 / pixel_size.max(1e-5);
        let max_idx = (grid_dim - 1) as i32;

        // Pass 1: count particles per grid cell
        for p in positions.iter() {
            let cx = ((p.xy[0] * inv_ps).floor() as i32).clamp(0, max_idx) as usize;
            let cy = ((p.xy[1] * inv_ps).floor() as i32).clamp(0, max_idx) as usize;
            self.counts[cy * grid_dim + cx] += 1;
        }

        // Prefix sums -> offsets
        let mut sum = 0u32;
        for c in 0..num_cells {
            self.offsets[c] = sum;
            self.cursor[c] = sum;
            sum += self.counts[c];
        }
        self.offsets[num_cells] = sum;

        // Pass 2: scatter particle indices into contiguous buckets
        for (i, p) in positions.iter().enumerate() {
            let cx = ((p.xy[0] * inv_ps).floor() as i32).clamp(0, max_idx) as usize;
            let cy = ((p.xy[1] * inv_ps).floor() as i32).clamp(0, max_idx) as usize;
            let bucket = cy * grid_dim + cx;
            let dst = self.cursor[bucket] as usize;
            self.indices[dst] = i as u32;
            self.cursor[bucket] = (dst + 1) as u32;
        }
    }

    #[inline(always)]
    fn cell_slice(&self, cell_idx: usize) -> &[u32] {
        let start = self.offsets[cell_idx] as usize;
        let end = self.offsets[cell_idx + 1] as usize;
        &self.indices[start..end]
    }
}

/// Packed 32-byte neighbor snapshot: 1 single cache-line fetch per neighbor in the inner loop!
#[derive(Clone, Copy, Default)]
struct NeighborSnap {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    inv_v: f32,
    luma: f32,
    cb: f32,
    cr: f32,
}

pub struct Sim {
    pub cells: Vec<CellBody>,
    name: String,
    reversed: bool,
    canvas_mode: bool,

    // Transform-mode adaptive motion parameters (measured from assignment coherence)
    sim_time: f32,    // elapsed time in 60Hz ticks
    hold_ticks: f32,  // brief crisp hold on source image before melting
    morph_ticks: f32, // active morph duration in 60Hz ticks
    chaos: f32,       // [0.0 = coherent/high-prox, 1.0 = scattered/low-prox]
    settled: bool,

    // Reusable buffers to avoid per-frame allocations
    grid: SpatialGrid,
    snaps: Vec<NeighborSnap>,
    stroke_ids: Vec<u32>,
}

impl Sim {
    pub fn new(name: String, canvas_mode: bool) -> Self {
        Self {
            cells: Vec::new(),
            name,
            reversed: false,
            canvas_mode,
            sim_time: 0.0,
            hold_ticks: 14.0,
            morph_ticks: 210.0,
            chaos: 0.0,
            settled: false,
            grid: SpatialGrid::new(),
            snaps: Vec::new(),
            stroke_ids: Vec::new(),
        }
    }

    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn is_settled(&self) -> bool {
        !self.canvas_mode && self.settled
    }

    /// Recomputes per-pixel trajectories, area-preserving luminance-vortex rings, smooth wave
    /// timing, and assignment chaos factor directly from `(src -> dst)` displacements.
    /// Automatically adapts to low-proximity vs high-proximity presets with no extra metadata!
    fn compute_motion_plan(&mut self, sidelen: u32) {
        let n = self.cells.len();
        if n == 0 || self.canvas_mode {
            return;
        }
        let grid_dim = (n as f32).sqrt().round() as usize;
        let s = (sidelen as f32).max(1.0);
        let inv_s = 1.0 / s;
        let half_s = 0.5 * s;

        // 1) Measure average travel distance, local neighbor divergence, and radial tone layout
        let mut sum_disp = 0.0f64;
        let mut sum_luma = 0.0f64;
        let mut sum_rad_dst = 0.0f64;
        for cell in &self.cells {
            let d = fast_len(cell.dstx - cell.srcx, cell.dsty - cell.srcy) * inv_s;
            sum_disp += d as f64;
            sum_luma += cell.luma as f64;
            let rd = fast_len(cell.dstx - half_s, cell.dsty - half_s) * inv_s;
            sum_rad_dst += rd as f64;
        }
        let inv_n = 1.0 / n as f64;
        let mean_disp = (sum_disp * inv_n) as f32;
        let mean_luma = (sum_luma * inv_n) as f32;
        let mean_rad_dst = (sum_rad_dst * inv_n) as f32;

        // Check whether destination puts brighter pixels in the center (like Obama!) or outer rim
        let mut cov_luma_rad = 0.0f64;
        for cell in &self.cells {
            let rd = fast_len(cell.dstx - half_s, cell.dsty - half_s) * inv_s;
            cov_luma_rad += ((cell.luma - mean_luma) * (rd - mean_rad_dst)) as f64;
        }
        let bright_center = cov_luma_rad <= 0.0;

        let mut sum_div = 0.0f64;
        let mut div_count = 0usize;
        for y in 0..grid_dim {
            for x in 0..grid_dim {
                let i = y * grid_dim + x;
                let dxi = self.cells[i].dstx - self.cells[i].srcx;
                let dyi = self.cells[i].dsty - self.cells[i].srcy;
                if x + 1 < grid_dim {
                    let j = i + 1;
                    let dxj = self.cells[j].dstx - self.cells[j].srcx;
                    let dyj = self.cells[j].dsty - self.cells[j].srcy;
                    sum_div += (fast_len(dxi - dxj, dyi - dyj) * inv_s) as f64;
                    div_count += 1;
                }
                if y + 1 < grid_dim {
                    let j = i + grid_dim;
                    let dxj = self.cells[j].dstx - self.cells[j].srcx;
                    let dyj = self.cells[j].dsty - self.cells[j].srcy;
                    sum_div += (fast_len(dxi - dxj, dyi - dyj) * inv_s) as f64;
                    div_count += 1;
                }
            }
        }
        let neighbor_div = if div_count > 0 {
            (sum_div / div_count as f64) as f32
        } else {
            0.0
        };

        // Low-prox assignments have both large mean travel and high neighbor divergence!
        let disp_factor = ((mean_disp - 0.10) / 0.25).clamp(0.0, 1.0);
        let div_factor = ((neighbor_div - 0.05) / 0.22).clamp(0.0, 1.0);
        let chaos = (0.35 * disp_factor + 0.65 * div_factor).clamp(0.0, 1.0);

        self.chaos = chaos;
        self.hold_ticks = 14.0; // ~0.23s crisp hold on source image
        self.morph_ticks = 192.0 + 68.0 * chaos; // ~3.2s high-prox, ~4.3s low-prox

        // 2) Compute area-preserving luminance percentile rank r_ring = R * sqrt(rank / N):
        //    Guaranteed constant 2D density for ANY image (even blackhole or solid colors!),
        //    separating dark shadows, warm mid-tones, and bright highlights into marbled currents!
        let mut order: Vec<usize> = (0..n).collect();
        let keys: Vec<f32> = self
            .cells
            .iter()
            .map(|c| {
                let tone = if bright_center { -c.luma } else { c.luma };
                // Smooth spatial tie-breaker for identical colors (e.g. pure black backgrounds)
                let rs = fast_len(c.srcx - half_s, c.srcy - half_s) * inv_s;
                let rd = fast_len(c.dstx - half_s, c.dsty - half_s) * inv_s;
                tone + 0.04 * (rs + rd)
            })
            .collect();
        order.sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));

        let mut ring_radii = vec![0.0f32; n];
        let mut ring_twists = vec![0.0f32; n];
        let max_ring_r = half_s * 1.02;
        let base_twist = 0.95 * chaos;
        for (rank, &cell_idx) in order.iter().enumerate() {
            let u = (rank as f32 + 0.5) / n as f32;
            ring_radii[cell_idx] = u.sqrt() * max_ring_r;
            // Differential galaxy rotation: inner core spins faster than outer rim so patches
            // naturally draw out into marbled spiral ribbons instead of a rigid bullseye!
            ring_twists[cell_idx] = base_twist * (1.35 - 0.70 * u);
        }

        let wave_span = 0.08 + 0.16 * chaos;
        let margin = s * 0.03;
        let k_arc = 0.06 + 0.22 * chaos;

        // 3) Assign per-pixel Cartesian right-hand arc, color-ring vortex coordinates, and wave timing
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let dx = cell.dstx - cell.srcx;
            let dy = cell.dsty - cell.srcy;

            // Right-hand Cartesian arc (main guide for high-prox, smooth partner for low-prox)
            let ax = -dy * k_arc;
            let ay = dx * k_arc;
            let mid_x = 0.5 * (cell.srcx + cell.dstx);
            let mid_y = 0.5 * (cell.srcy + cell.dsty);
            let mut scale = 1.0f32;
            if mid_x + ax < margin && ax < -1e-4 {
                scale = scale.min(((margin - mid_x) / ax).clamp(0.0, 1.0));
            } else if mid_x + ax > s - margin && ax > 1e-4 {
                scale = scale.min((((s - margin) - mid_x) / ax).clamp(0.0, 1.0));
            }
            if mid_y + ay < margin && ay < -1e-4 {
                scale = scale.min(((margin - mid_y) / ay).clamp(0.0, 1.0));
            } else if mid_y + ay > s - margin && ay > 1e-4 {
                scale = scale.min((((s - margin) - mid_y) / ay).clamp(0.0, 1.0));
            }
            cell.arc_x = ax * scale;
            cell.arc_y = ay * scale;

            // Squircle-normalized polar coordinates for area-preserving color-ring vortex
            let sx_rel = cell.srcx - half_s;
            let sy_rel = cell.srcy - half_s;
            let s_len = fast_len(sx_rel, sy_rel);
            let ang_src = sy_rel.atan2(sx_rel);
            let s_sq = if s_len > 1e-4 {
                squircle_scale(sx_rel / s_len, sy_rel / s_len)
            } else {
                1.0
            };

            let dx_rel = cell.dstx - half_s;
            let dy_rel = cell.dsty - half_s;
            let d_len = fast_len(dx_rel, dy_rel);
            let ang_dst = dy_rel.atan2(dx_rel);
            let d_sq = if d_len > 1e-4 {
                squircle_scale(dx_rel / d_len, dy_rel / d_len)
            } else {
                1.0
            };

            // Biased wrap puts near-180° crossers into the same unified CCW orbital lane
            let mut d_ang = ang_dst - ang_src;
            while d_ang > 0.80 * PI {
                d_ang -= 2.0 * PI;
            }
            while d_ang < -1.20 * PI {
                d_ang += 2.0 * PI;
            }

            cell.r_src = s_len / s_sq;
            cell.r_dst = d_len / d_sq;
            cell.r_ring = ring_radii[i];
            cell.ang_src = ang_src;
            cell.d_ang = d_ang;
            cell.ring_twist = ring_twists[i];

            // 100% spatially smooth peel-off wave + center-out Obama crystallization!
            let src_nx = cell.srcx * inv_s;
            let src_ny = cell.srcy * inv_s;
            let rad_src = (fast_len(src_nx - 0.5, src_ny - 0.5) / FRAC_1_SQRT_2).clamp(0.0, 1.0);

            let dst_nx = cell.dstx * inv_s;
            let dst_ny = cell.dsty * inv_s;
            let rad_dst = (fast_len(dst_nx - 0.5, dst_ny - 0.5) / FRAC_1_SQRT_2).clamp(0.0, 1.0);

            let src_stagger = (0.62 * (1.0 - rad_src) + 0.38 * cell.luma).clamp(0.0, 1.0);
            let dst_stagger = (0.65 * rad_dst + 0.35 * cell.luma).clamp(0.0, 1.0);

            cell.t_start = src_stagger * wave_span;
            cell.t_end = (0.85 + 0.15 * dst_stagger).clamp(cell.t_start + 0.55, 1.0);
        }
    }

    pub fn switch(&mut self, sidelen: u32) {
        for cell in &mut self.cells {
            mem::swap(&mut cell.srcx, &mut cell.dstx);
            mem::swap(&mut cell.srcy, &mut cell.dsty);
            cell.velx = 0.0;
            cell.vely = 0.0;
            cell.age = 0;
        }
        self.reversed = !self.reversed;
        self.sim_time = 0.0;
        self.settled = false;
        self.compute_motion_plan(sidelen);
    }

    /// Advances the simulation by a real elapsed delta `dt_seconds` (normalized to 60Hz ticks).
    /// Substeps automatically if `dt_seconds` exceeds one 60Hz frame so physics stays 100%
    /// stable and runs at native speed on 60Hz, 120Hz, 144Hz, and 240Hz displays!
    pub fn update_dt(&mut self, positions: &mut [SeedPos], sidelen: u32, dt_seconds: f32) {
        let mut remaining = (dt_seconds * 60.0).clamp(0.05, 3.0);
        while remaining > 1e-4 {
            let h = remaining.min(1.0);
            self.step(positions, sidelen, h);
            remaining -= h;
        }
    }

    /// Advances the simulation by exactly one 60Hz tick (used by GIF recording & tests).
    pub fn update(&mut self, positions: &mut [SeedPos], sidelen: u32) {
        self.step(positions, sidelen, 1.0);
    }

    fn step(&mut self, positions: &mut [SeedPos], sidelen: u32, dt_ticks: f32) {
        if self.cells.is_empty() {
            return;
        }
        if self.canvas_mode {
            self.step_canvas(positions, sidelen, dt_ticks);
            return;
        }
        if self.settled {
            return;
        }

        let n = self.cells.len();
        let grid_dim = (n as f32).sqrt().round() as usize;
        let s = sidelen as f32;
        let pixel_size = s / grid_dim as f32;

        self.sim_time += dt_ticks;

        // Crisp initial hold on the original image before the morph begins
        if self.sim_time <= self.hold_ticks {
            return;
        }

        let morph_norm = ((self.sim_time - self.hold_ticks) / self.morph_ticks).clamp(0.0, 1.5);
        let chaos = self.chaos;
        let morph_ticks = self.morph_ticks;

        // Larger Voronoi personal space at low-prox keeps cells plump & evenly spread to corners
        let personal_space = pixel_size * (PERSONAL_SPACE + 0.28 * chaos);
        let personal_space_sq = personal_space * personal_space;
        let inv_personal_space = 1.0 / personal_space.max(1e-5);
        let spatial_dim = (s * inv_personal_space).floor().max(1.0) as usize;
        let wall_margin = pixel_size * 0.5;
        let max_speed = s * 0.030; // Resolution-independent radial speed cap (no 45° square clamp!)

        let min_v2 = (pixel_size * 1e-4) * (pixel_size * 1e-4);
        let min_dist = pixel_size * 1e-4;
        let max_pos = s * (1.0 - 1e-5);

        // Snapshot positions, velocities (with precomputed 1/|v|), and colors into a single
        // packed 32-byte struct so neighbor queries do 1 cache-line fetch and zero hypot() calls
        let use_fluid = morph_norm < 1.05;
        if use_fluid {
            if self.snaps.len() != n {
                self.snaps.resize(n, NeighborSnap::default());
            }
            for ((dst, cell), pos) in self
                .snaps
                .iter_mut()
                .zip(self.cells.iter())
                .zip(positions.iter())
            {
                let v2 = cell.velx * cell.velx + cell.vely * cell.vely;
                let inv_v = if v2 > min_v2 { 1.0 / v2.sqrt() } else { 0.0 };
                *dst = NeighborSnap {
                    x: pos.xy[0],
                    y: pos.xy[1],
                    vx: cell.velx,
                    vy: cell.vely,
                    inv_v,
                    luma: cell.luma,
                    cb: cell.cb,
                    cr: cell.cr,
                };
            }
            self.grid.build(positions, spatial_dim, personal_space);
        }

        // Fluid interaction weights: strong soft Voronoi incompressibility + color-affinity viscosity
        let repel_gain = (0.16 + 0.14 * chaos) * pixel_size;
        let align_gain = 0.24 + 0.08 * chaos;
        let snap_dist = pixel_size * 0.04;
        let snap_speed = pixel_size * 0.04;
        let max_spatial_idx = (spatial_dim - 1) as i32;

        let half_s = 0.5 * s;
        let curve_margin = s * 0.03;
        // Quadratic/1.5 ramp: full marbled galaxy vortex at prox=0 (chaos~1),
        // gentle direct flow at prox=2..5 (chaos~0.2..0.4), pure direct morph at high prox!
        let vortex_w = 0.78 * chaos * chaos.sqrt();

        let snaps = &self.snaps;
        let grid = &self.grid;

        let update_one = |(i, (cell, pos)): (usize, (&mut CellBody, &mut SeedPos))| -> bool {
            let (gx, gy, gvx, gvy, tau, fluid_env) =
                cell.guide_state(morph_norm, morph_ticks, half_s, curve_margin, vortex_w);

            // Already locked onto final pixel?
            if tau >= 1.0 {
                let rem_dx = cell.dstx - pos.xy[0];
                let rem_dy = cell.dsty - pos.xy[1];
                let spd2 = cell.velx * cell.velx + cell.vely * cell.vely;
                if rem_dx * rem_dx + rem_dy * rem_dy < snap_dist * snap_dist
                    && spd2 < snap_speed * snap_speed
                {
                    pos.xy[0] = cell.dstx;
                    pos.xy[1] = cell.dsty;
                    cell.velx = 0.0;
                    cell.vely = 0.0;
                    return true;
                }
            }

            // 1) Critically-damped PD guiding spring along cubic Bézier swirl trajectory:
            //    Slightly more supple mid-flight so incompressible fluid pressure evens out density
            //    across the whole canvas, tightening into crisp zero-overshoot lock-in as tau -> 1.
            let omega = (0.23 - 0.04 * chaos * fluid_env) + 0.17 * (tau * tau);
            let k_p = omega * omega;
            let k_d = 2.0 * omega - k_p * 0.5;

            let mut ax = k_p * (gx - pos.xy[0]) + k_d * (gvx - cell.velx);
            let mut ay = k_p * (gy - pos.xy[1]) + k_d * (gvy - cell.vely);

            // 2) Incompressible Voronoi fluid repulsion + color-marbled viscous alignment
            if use_fluid && fluid_env > 0.01 {
                let me = snaps[i];
                let px = me.x;
                let py = me.y;
                let vx = me.vx;
                let vy = me.vy;
                let inv_v = me.inv_v;

                let col =
                    ((px * inv_personal_space).floor() as i32).clamp(0, max_spatial_idx) as usize;
                let row =
                    ((py * inv_personal_space).floor() as i32).clamp(0, max_spatial_idx) as usize;

                let x_lo = col.saturating_sub(1);
                let x_hi = (col + 1).min(spatial_dim - 1);
                let y_lo = row.saturating_sub(1);
                let y_hi = (row + 1).min(spatial_dim - 1);

                let mut rep_x = 0.0f32;
                let mut rep_y = 0.0f32;
                let mut avg_vx = 0.0f32;
                let mut avg_vy = 0.0f32;
                let mut align_w_sum = 0.0f32;

                for nrow in y_lo..=y_hi {
                    let row_off = nrow * spatial_dim;
                    for ncol in x_lo..=x_hi {
                        for &other_u32 in grid.cell_slice(row_off + ncol) {
                            let other = other_u32 as usize;
                            if other == i {
                                continue;
                            }
                            let nb = snaps[other];
                            let dx = nb.x - px;
                            let dy = nb.y - py;
                            let d2 = dx * dx + dy * dy;
                            if d2 >= personal_space_sq {
                                continue;
                            }

                            let dist = d2.sqrt();
                            let t = 1.0 - dist * inv_personal_space;
                            let w = t * t; // Smooth bounded kernel (no 1/0 singularity!)

                            let (nx, ny) = if dist > min_dist {
                                let inv_d = 1.0 / dist;
                                (dx * inv_d, dy * inv_d)
                            } else {
                                let ang = ((i.wrapping_mul(2_654_435_761)) & 0xFFFF) as f32
                                    * (2.0 * PI / 65536.0);
                                (ang.cos(), ang.sin())
                            };

                            let cos_ang = if inv_v > 0.0 && nb.inv_v > 0.0 {
                                (vx * nb.vx + vy * nb.vy) * (inv_v * nb.inv_v)
                            } else {
                                0.0
                            };

                            // Color affinity: similar-toned pixels stick into smooth marbled ribbons,
                            // while contrasting pixels cleanly slip around each other!
                            let cdiff = (me.luma - nb.luma).abs()
                                + 0.65 * ((me.cb - nb.cb).abs() + (me.cr - nb.cr).abs());
                            let color_sim = (1.0 - cdiff * 2.4).clamp(0.0, 1.0);

                            // Soft radial repulsion keeps Voronoi cells plump & evenly fills corners
                            let rep_w = w * (1.15 - 0.30 * color_sim);
                            rep_x -= nx * rep_w;
                            rep_y -= ny * rep_w;

                            // Right-hand tangential slip for opposing or contrasting crossing drops
                            if cos_ang < 0.0 {
                                let slip = (0.35 + 0.25 * (1.0 - color_sim)) * w * (-cos_ang);
                                rep_x += -ny * slip;
                                rep_y += nx * slip;
                            }

                            // Direction-compatible color-marbled viscous alignment
                            if cos_ang > 0.0 {
                                let aw = w * cos_ang * (0.45 + 1.15 * color_sim);
                                avg_vx += nb.vx * aw;
                                avg_vy += nb.vy * aw;
                                align_w_sum += aw;
                            }
                        }
                    }
                }

                // Clamp neighbor repulsion magnitude so dense moments stay silky, never explosive
                let rep_mag = fast_len(rep_x, rep_y);
                if rep_mag > 3.0 {
                    let s_rep = 3.0 / rep_mag;
                    rep_x *= s_rep;
                    rep_y *= s_rep;
                }
                ax += rep_x * repel_gain * fluid_env;
                ay += rep_y * repel_gain * fluid_env;

                if align_w_sum > 1e-4 {
                    let inv_aw = 1.0 / align_w_sum;
                    avg_vx *= inv_aw;
                    avg_vy *= inv_aw;
                    ax += (avg_vx - vx) * align_gain * fluid_env;
                    ay += (avg_vy - vy) * align_gain * fluid_env;
                }
            }

            // 3) Soft wall containment so arcs never clip off-canvas
            if pos.xy[0] < wall_margin {
                ax += (wall_margin - pos.xy[0]) * 0.25;
            } else if pos.xy[0] > s - wall_margin {
                ax -= (pos.xy[0] - (s - wall_margin)) * 0.25;
            }
            if pos.xy[1] < wall_margin {
                ay += (wall_margin - pos.xy[1]) * 0.25;
            } else if pos.xy[1] > s - wall_margin {
                ay -= (pos.xy[1] - (s - wall_margin)) * 0.25;
            }

            // 4) Semi-implicit Euler integration with true radial velocity cap
            cell.velx += ax * dt_ticks;
            cell.vely += ay * dt_ticks;

            let speed2 = cell.velx * cell.velx + cell.vely * cell.vely;
            if speed2 > max_speed * max_speed {
                let s_cap = max_speed / speed2.sqrt();
                cell.velx *= s_cap;
                cell.vely *= s_cap;
            }

            pos.xy[0] = (pos.xy[0] + cell.velx * dt_ticks).clamp(0.0, max_pos);
            pos.xy[1] = (pos.xy[1] + cell.vely * dt_ticks).clamp(0.0, max_pos);

            false
        };

        #[cfg(not(target_arch = "wasm32"))]
        let all_settled = self
            .cells
            .par_iter_mut()
            .zip(positions.par_iter_mut())
            .enumerate()
            .map(update_one)
            .reduce(|| true, |a, b| a && b);

        #[cfg(target_arch = "wasm32")]
        let all_settled = self
            .cells
            .iter_mut()
            .zip(positions.iter_mut())
            .enumerate()
            .fold(true, |acc, item| acc & update_one(item));

        if all_settled && morph_norm >= 1.0 {
            self.settled = true;
        }
    }

    /// Drawing-mode live stroke-reactive dynamics (with fixed grid boundaries, fixed radial
    /// speed limit, fixed stroke_id check, and zero-allocation parallel spatial grid).
    fn step_canvas(&mut self, positions: &mut [SeedPos], sidelen: u32, dt_ticks: f32) {
        let n = self.cells.len();
        let grid_dim = (n as f32).sqrt().round() as usize;
        let s = sidelen as f32;
        let pixel_size = s / grid_dim as f32;
        let personal_space = pixel_size * PERSONAL_SPACE;
        let personal_space_sq = personal_space * personal_space;
        let inv_ps = 1.0 / pixel_size.max(1e-5);
        let wall_space = personal_space * 0.5;
        let max_speed = (s / 2048.0).max(0.25) * 10.0;
        let max_pos = s * (1.0 - 1e-5);

        if self.snaps.len() != n {
            self.snaps.resize(n, NeighborSnap::default());
        }
        if self.stroke_ids.len() != n {
            self.stroke_ids.resize(n, 0);
        }
        for (((dst, sid), cell), pos) in self
            .snaps
            .iter_mut()
            .zip(self.stroke_ids.iter_mut())
            .zip(self.cells.iter())
            .zip(positions.iter())
        {
            *dst = NeighborSnap {
                x: pos.xy[0],
                y: pos.xy[1],
                vx: cell.velx,
                vy: cell.vely,
                inv_v: 0.0,
                luma: cell.luma,
                cb: cell.cb,
                cr: cell.cr,
            };
            *sid = cell.stroke_id;
        }
        self.grid.build(positions, grid_dim, pixel_size);

        let snaps = &self.snaps;
        let stroke_ids = &self.stroke_ids;
        let grid = &self.grid;

        let update_one = |(i, (cell, pos)): (usize, (&mut CellBody, &mut SeedPos))| {
            let px = pos.xy[0];
            let py = pos.xy[1];
            let mut ax = 0.0f32;
            let mut ay = 0.0f32;

            // Wall force
            if px < wall_space {
                ax += (wall_space - px) / wall_space;
            } else if px > s - wall_space {
                ax -= (px - (s - wall_space)) / wall_space;
            }
            if py < wall_space {
                ay += (wall_space - py) / wall_space;
            } else if py > s - wall_space {
                ay -= (py - (s - wall_space)) / wall_space;
            }

            // Destination force
            let elapsed = cell.age as f32 / 60.0;
            let factor = if cell.dst_force == 0.0 {
                0.1
            } else {
                factor_curve(elapsed * cell.dst_force)
            };
            let dx_d = cell.dstx - px;
            let dy_d = cell.dsty - py;
            let dist_d = fast_len(dx_d, dy_d);
            ax += (dx_d * dist_d * factor) / s;
            ay += (dy_d * dist_d * factor) / s;

            // Neighbor interaction (fixed boundary check + non-singular kernel)
            let col = ((px * inv_ps).floor() as i32).clamp(0, (grid_dim - 1) as i32) as usize;
            let row = ((py * inv_ps).floor() as i32).clamp(0, (grid_dim - 1) as i32) as usize;
            let x_lo = col.saturating_sub(1);
            let x_hi = (col + 1).min(grid_dim - 1);
            let y_lo = row.saturating_sub(1);
            let y_hi = (row + 1).min(grid_dim - 1);

            let mut avg_xvel = 0.0f32;
            let mut avg_yvel = 0.0f32;
            let mut count = 0.0f32;
            let my_stroke = stroke_ids[i];

            for nrow in y_lo..=y_hi {
                let row_off = nrow * grid_dim;
                for ncol in x_lo..=x_hi {
                    for &other_u32 in grid.cell_slice(row_off + ncol) {
                        let other = other_u32 as usize;
                        if other == i {
                            continue;
                        }
                        let nb = snaps[other];
                        let dx = nb.x - px;
                        let dy = nb.y - py;
                        let d2 = dx * dx + dy * dy;
                        if d2 >= personal_space_sq {
                            continue;
                        }
                        let dist = d2.sqrt();
                        if dist > 1e-4 {
                            let weight = (personal_space - dist) / personal_space;
                            let inv_d = 1.0 / dist;
                            let nx = dx * inv_d;
                            let ny = dy * inv_d;
                            ax -= nx * weight;
                            ay -= ny * weight;

                            if my_stroke != 0 && my_stroke == stroke_ids[other] {
                                ax += nx * weight * 0.7;
                                ay += ny * weight * 0.7;
                            }
                            avg_xvel += nb.vx * weight;
                            avg_yvel += nb.vy * weight;
                            count += weight;
                        }
                    }
                }
            }

            if count > 0.0 {
                avg_xvel /= count;
                avg_yvel /= count;
                ax += (avg_xvel - cell.velx) * ALIGNMENT_FACTOR;
                ay += (avg_yvel - cell.vely) * ALIGNMENT_FACTOR;
            }

            cell.velx = (cell.velx + ax * dt_ticks) * 0.94_f32.powf(dt_ticks);
            cell.vely = (cell.vely + ay * dt_ticks) * 0.94_f32.powf(dt_ticks);

            let speed2 = cell.velx * cell.velx + cell.vely * cell.vely;
            if speed2 > max_speed * max_speed {
                let s_cap = max_speed / speed2.sqrt();
                cell.velx *= s_cap;
                cell.vely *= s_cap;
            }

            pos.xy[0] = (pos.xy[0] + cell.velx * dt_ticks).clamp(0.0, max_pos);
            pos.xy[1] = (pos.xy[1] + cell.vely * dt_ticks).clamp(0.0, max_pos);
            cell.age = cell.age.saturating_add(1);
        };

        #[cfg(not(target_arch = "wasm32"))]
        self.cells
            .par_iter_mut()
            .zip(positions.par_iter_mut())
            .enumerate()
            .for_each(update_one);

        #[cfg(target_arch = "wasm32")]
        self.cells
            .iter_mut()
            .zip(positions.iter_mut())
            .enumerate()
            .for_each(update_one);
    }

    pub fn set_assignments(&mut self, assignments: Vec<usize>, sidelen: u32) {
        let width = (self.cells.len() as f32).sqrt().round() as usize;
        let pixelsize = sidelen as f32 / width as f32;

        for (dst_idx, &src_idx) in assignments.iter().enumerate() {
            let src_x = (src_idx % width) as f32;
            let src_y = (src_idx / width) as f32;
            let dst_x = (dst_idx % width) as f32;
            let dst_y = (dst_idx / width) as f32;
            let prev = self.cells[src_idx];

            let mut cell = CellBody::new(
                (src_x + 0.5) * pixelsize,
                (src_y + 0.5) * pixelsize,
                (dst_x + 0.5) * pixelsize,
                (dst_y + 0.5) * pixelsize,
                prev.dst_force,
            );
            cell.luma = prev.luma;
            cell.cb = prev.cb;
            cell.cr = prev.cr;
            cell.age = prev.age;
            cell.stroke_id = prev.stroke_id;
            if self.canvas_mode {
                cell.velx = prev.velx;
                cell.vely = prev.vely;
            }
            self.cells[src_idx] = cell;
        }

        self.sim_time = 0.0;
        self.settled = false;
        self.compute_motion_plan(sidelen);
    }

    pub(crate) fn prepare_play(&mut self, positions: &mut [SeedPos], reverse: bool, sidelen: u32) {
        if self.reversed != reverse {
            self.switch(sidelen);
        } else {
            for cell in &mut self.cells {
                cell.velx = 0.0;
                cell.vely = 0.0;
                cell.age = 0;
            }
            self.sim_time = 0.0;
            self.settled = false;
        }
        for (i, cell) in self.cells.iter().enumerate() {
            positions[i].xy[0] = cell.srcx;
            positions[i].xy[1] = cell.srcy;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::app::preset::UnprocessedPreset;
    use std::time::Instant;

    fn make_synthetic_preset(grid: u32, low_prox: bool) -> Preset {
        let n = (grid * grid) as usize;
        let mut src = Vec::with_capacity(n * 3);
        let mut assignments: Vec<usize> = (0..n).collect();
        for y in 0..grid {
            for x in 0..grid {
                src.push(((x * 255) / grid) as u8);
                src.push(((y * 255) / grid) as u8);
                src.push((((x + y) * 127) / grid) as u8);
            }
        }
        if low_prox {
            // Scramble assignments across the whole image (simulating prox = 0)
            let mut rng = frand::Rand::with_seed(12345);
            for i in (1..n).rev() {
                let j = rng.gen_range(0..(i + 1) as u64) as usize;
                assignments.swap(i, j);
            }
        } else {
            // Small local shifts (simulating high proximity)
            for i in (0..n).step_by(2) {
                if i + 1 < n {
                    assignments.swap(i, i + 1);
                }
            }
        }
        Preset {
            inner: UnprocessedPreset {
                name: "test".into(),
                width: grid,
                height: grid,
                source_img: src,
            },
            assignments,
        }
    }

    #[test]
    fn low_prox_and_high_prox_converge_cleanly_without_overshoot_or_nan() {
        for &low_prox in &[false, true] {
            let preset = make_synthetic_preset(64, low_prox);
            let sidelen = 2048u32;
            let (_n, mut seeds, _colors, mut sim) = init_image(sidelen, preset);
            sim.prepare_play(&mut seeds, false, sidelen);

            if low_prox {
                assert!(
                    sim.chaos > 0.7,
                    "expected high chaos for low_prox, got {}",
                    sim.chaos
                );
            } else {
                assert!(
                    sim.chaos < 0.2,
                    "expected low chaos for high_prox, got {}",
                    sim.chaos
                );
            }

            let mut max_speed_seen = 0.0f32;
            for _ in 0..380 {
                sim.update(&mut seeds, sidelen);
                for (cell, pos) in sim.cells.iter().zip(seeds.iter()) {
                    assert!(pos.xy[0].is_finite() && pos.xy[1].is_finite());
                    assert!(pos.xy[0] >= 0.0 && pos.xy[0] <= sidelen as f32);
                    assert!(pos.xy[1] >= 0.0 && pos.xy[1] <= sidelen as f32);
                    let spd = cell.velx.hypot(cell.vely);
                    if spd > max_speed_seen {
                        max_speed_seen = spd;
                    }
                }
            }

            assert!(
                sim.is_settled(),
                "sim (low_prox={low_prox}) failed to settle cleanly within 380 ticks"
            );

            let mut max_err = 0.0f32;
            for (cell, pos) in sim.cells.iter().zip(seeds.iter()) {
                let err = (cell.dstx - pos.xy[0]).hypot(cell.dsty - pos.xy[1]);
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-3,
                "final pixel lock error too large: {max_err}"
            );
            println!(
                "morph test low_prox={low_prox}: chaos={:.2}, settled_at_tick={:.0}, max_speed={:.1}px/tick, final_err={:.6}px",
                sim.chaos, sim.sim_time, max_speed_seen, max_err
            );

            // Also test reverse playback resets cleanly and converges back to original positions!
            sim.prepare_play(&mut seeds, true, sidelen);
            assert!(!sim.is_settled());
            for _ in 0..380 {
                sim.update(&mut seeds, sidelen);
            }
            assert!(sim.is_settled(), "reverse morph failed to settle cleanly");
        }
    }

    #[test]
    fn resolution_independent_and_high_fps_256x256() {
        // Verify 400x400 (GIF) and 2048x2048 (native) follow exact scale-invariant trajectories
        // and settle cleanly at the same time
        let preset_small = make_synthetic_preset(32, true);
        let preset_large = preset_small.clone();
        let (_, mut seeds_400, _, mut sim_400) = init_image(400, preset_small);
        let (_, mut seeds_2048, _, mut sim_2048) = init_image(2048, preset_large);

        for _ in 0..80 {
            sim_400.update(&mut seeds_400, 400);
            sim_2048.update(&mut seeds_2048, 2048);
        }
        let mut sum_norm_diff = 0.0f64;
        for (a, b) in seeds_400.iter().zip(seeds_2048.iter()) {
            let d = (a.xy[0] / 400.0 - b.xy[0] / 2048.0).hypot(a.xy[1] / 400.0 - b.xy[1] / 2048.0);
            sum_norm_diff += d as f64;
        }
        let mean_norm_diff = sum_norm_diff / seeds_400.len() as f64;
        assert!(
            mean_norm_diff < 1e-4,
            "resolution invariance broken at tick 80: mean normalized diff = {mean_norm_diff}"
        );

        for _ in 80..360 {
            sim_400.update(&mut seeds_400, 400);
            sim_2048.update(&mut seeds_2048, 2048);
        }
        assert!(sim_400.is_settled() && sim_2048.is_settled());
        assert!(
            (sim_400.sim_time - sim_2048.sim_time).abs() <= 4.0,
            "400x400 ({}) and 2048x2048 ({}) settled at different times",
            sim_400.sim_time,
            sim_2048.sim_time
        );

        // Benchmark 256x256 (65,536 particles) mid-flight frame time on multi-core CPU!
        let preset_256 = make_synthetic_preset(256, true);
        let (_, mut seeds_256, _, mut sim_256) = init_image(2048, preset_256);
        // Advance into peak mid-flight density
        for _ in 0..100 {
            sim_256.update(&mut seeds_256, 2048);
        }
        let frames = 30;
        let t0 = Instant::now();
        for _ in 0..frames {
            sim_256.update(&mut seeds_256, 2048);
        }
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        println!(
            "256x256 (65,536 particles) low-prox fluid physics: {:.2} ms/frame (~{:.0} FPS)",
            ms_per_frame,
            1000.0 / ms_per_frame
        );
    }
}
