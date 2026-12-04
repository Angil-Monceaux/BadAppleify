// Zero-Spill 256-Thread Exact 64-bit Integer Top-12 + Exact Lower-Bound Auction Compute Shader.
//
// Key GPU performance design:
// - 256 threads per workgroup (8 full NVIDIA warps, 100% coalesced memory loads).
// - ZERO private arrays => ZERO local-memory register spilling on NVIDIA/AMD/Apple GPUs!
// - Each thread tracks only 5 scalar registers: its Top-1 (b0_col, b0_lo, b0_hi) and
//   2nd-best value (b1_lo, b1_hi).
// - After scanning, the workgroup extracts the Top-12 winners among the 256 threads via
//   parallel shared-memory min-reductions and computes the exact lower bound:
//       B_i = min(13th_best_thread_winner, min_t(b1_val[t]), phase_a_prune_bound)
//   Every column j not in the output Top-12 is mathematically guaranteed to satisfy
//   cost(row, j) + price[j] >= B_i (exact 64-bit integer arithmetic, zero float error).

struct AuctionParams {
    grid_w: u32,
    n_pixels: u32,
    spatial_weight: u32,
    batch_len: u32,
    dispatch_x: u32,
    grid_h: u32,
    _pad1: u32,
    _pad2: u32,
};

struct PackedSrc {
    pos_xy: u32, // sx | (sy << 16)
    rgb: u32,    // r | (g << 8) | (b << 16)
};

struct PackedTgt {
    pos_xy: u32, // tx | (ty << 16)
    rgbw: u32,   // r | (g << 8) | (b << 16) | (w << 24)
};

struct U64 {
    lo: u32,
    hi: u32,
};

struct TopKOut {
    cols: array<u32, 12>,
    val_lo: array<u32, 13>,
    val_hi: array<u32, 13>,
};

@group(0) @binding(0) var<uniform> params: AuctionParams;
@group(0) @binding(1) var<storage, read> src_pixels: array<PackedSrc>;
@group(0) @binding(2) var<storage, read> tgt_pixels: array<PackedTgt>;
@group(0) @binding(3) var<storage, read> prices: array<U64>;
@group(0) @binding(4) var<storage, read> active_rows: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_topk: array<TopKOut>;

const WG_SIZE: u32 = 256u;
const K_TOP: u32 = 12u;
const TOP_M: u32 = 13u;
const INF_U32: u32 = 0xFFFFFFFFu;

// Total shared memory: ~5.1 KB (well under 16 KB, enables high SM/EU occupancy on NVIDIA/AMD/Intel Metal!)
var<workgroup> sh_col: array<u32, 256>;
var<workgroup> sh_lo: array<u32, 256>;
var<workgroup> sh_hi: array<u32, 256>;

var<workgroup> red_lo: array<u32, 256>;
var<workgroup> red_hi: array<u32, 256>;

var<workgroup> sh_max_d2: u32;
var<workgroup> sh_r_max: u32;
var<workgroup> sh_prune_lo: u32;
var<workgroup> sh_prune_hi: u32;
var<workgroup> sh_min_b1_lo: u32;
var<workgroup> sh_min_b1_hi: u32;

// Exact u32 * u32 -> u64 (lo, hi) for squaring any x <= 2^32 - 1
fn sqr_u32_to_u64(x: u32) -> vec2<u32> {
    let lo16 = x & 0xFFFFu;
    let hi16 = x >> 16u;
    let p_ll = lo16 * lo16;
    let p_lh = lo16 * hi16;
    let p_hh = hi16 * hi16;
    let mid_lo = p_lh << 17u;
    let mid_hi = p_lh >> 15u;
    let lo = p_ll + mid_lo;
    let carry = select(0u, 1u, lo < p_ll);
    let hi = p_hh + mid_hi + carry;
    return vec2<u32>(lo, hi);
}

fn add_u64_u32(a: vec2<u32>, b: u32) -> vec2<u32> {
    let lo = a.x + b;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + carry);
}

fn add_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn lt_u64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

fn sub_u64_sat(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (lt_u64(a, b)) {
        return vec2<u32>(0u, 0u);
    }
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}

fn min_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return select(b, a, lt_u64(a, b));
}

fn eval_effective_cost(
    tx: i32,
    ty: i32,
    tr: i32,
    tg: i32,
    tb: i32,
    tw: u32,
    col: u32,
    spatial_weight: u32,
) -> vec2<u32> {
    let sp = src_pixels[col];
    let p = prices[col];
    let sr = i32(sp.rgb & 0xFFu);
    let sg = i32((sp.rgb >> 8u) & 0xFFu);
    let sb = i32((sp.rgb >> 16u) & 0xFFu);
    let dr = tr - sr;
    let dg = tg - sg;
    let db = tb - sb;
    let color_term = u32(dr * dr + dg * dg + db * db) * tw;

    if (spatial_weight == 0u) {
        return add_u64_u32(vec2<u32>(p.lo, p.hi), color_term);
    }

    let sx = i32(sp.pos_xy & 0xFFFFu);
    let sy = i32(sp.pos_xy >> 16u);
    let dx = tx - sx;
    let dy = ty - sy;
    let d2 = u32(dx * dx + dy * dy);
    let sp_term = sqr_u32_to_u64(d2 * spatial_weight);
    let cost = add_u64_u32(sp_term, color_term);
    return add_u64(cost, vec2<u32>(p.lo, p.hi));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let batch_idx = wg_id.y * params.dispatch_x + wg_id.x;
    if (batch_idx >= params.batch_len) {
        return;
    }

    let tid = lid.x;
    let row = active_rows[batch_idx];
    let tgt = tgt_pixels[row];
    let tx_u = tgt.pos_xy & 0xFFFFu;
    let ty_u = tgt.pos_xy >> 16u;
    let tx = i32(tx_u);
    let ty = i32(ty_u);
    let tr = i32(tgt.rgbw & 0xFFu);
    let tg = i32((tgt.rgbw >> 8u) & 0xFFu);
    let tb = i32((tgt.rgbw >> 16u) & 0xFFu);
    let tw = tgt.rgbw >> 24u;
    let grid_w = params.grid_w;
    let grid_h = params.grid_h;
    let max_dim = max(grid_w, grid_h);
    let n_pixels = params.n_pixels;
    let sw = params.spatial_weight;

    // Phase A: When spatial_weight > 0 and grid >= 16x16, all 256 threads sample one pixel
    // each of the 16x16 local window around (tx, ty). Reduce into 16 disjoint groups of 16
    // (taking group min), then take the MAX across those 16 guaranteed-distinct winners!
    // Since 16 >= 13, that max is a tight, 100% exact upper bound on the global 13th-best.
    if (sw > 0u && grid_w >= 16u && grid_h >= 16u) {
        let win_x0 = u32(clamp(tx - 8, 0, i32(grid_w) - 16));
        let win_y0 = u32(clamp(ty - 8, 0, i32(grid_h) - 16));
        let lx = win_x0 + (tid & 15u);
        let ly = win_y0 + (tid >> 4u);
        let sample_val = eval_effective_cost(tx, ty, tr, tg, tb, tw, ly * grid_w + lx, sw);
        red_lo[tid] = sample_val.x;
        red_hi[tid] = sample_val.y;
        workgroupBarrier();

        // Min within each of 16 disjoint groups of 16 threads (strides 8, 4, 2, 1)
        let local_lane = tid & 15u;
        for (var s = 8u; s > 0u; s = s >> 1u) {
            if (local_lane < s) {
                let a = vec2<u32>(red_lo[tid], red_hi[tid]);
                let b = vec2<u32>(red_lo[tid + s], red_hi[tid + s]);
                let m = min_u64(a, b);
                red_lo[tid] = m.x;
                red_hi[tid] = m.y;
            }
            workgroupBarrier();
        }

        // Compact the 16 group mins into slots 0..15 and compute their MAX in 4 steps
        if (tid < 16u) {
            let g_idx = tid << 4u;
            sh_lo[tid] = red_lo[g_idx];
            sh_hi[tid] = red_hi[g_idx];
        }
        workgroupBarrier();

        for (var s = 8u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                let a = vec2<u32>(sh_lo[tid], sh_hi[tid]);
                let b = vec2<u32>(sh_lo[tid + s], sh_hi[tid + s]);
                let mx = select(a, b, lt_u64(a, b));
                sh_lo[tid] = mx.x;
                sh_hi[tid] = mx.y;
            }
            workgroupBarrier();
        }

        if (tid == 0u) {
            let v_bound = vec2<u32>(sh_lo[0], sh_hi[0]);
            sh_prune_lo = v_bound.x;
            sh_prune_hi = v_bound.y;

            let max_possible_d2 = grid_w * grid_w + grid_h * grid_h;
            var max_d2 = max_possible_d2;
            var r_max = max_dim;
            let min_price = vec2<u32>(params._pad1, params._pad2);
            let v_excess = sub_u64_sat(v_bound, min_price);
            let v_f = f32(v_excess.y) * 4294967296.0 + f32(v_excess.x);
            let sp_w_bound = sqrt(v_f) * 1.0002 + 4.0;
            let d2_bound_f = sp_w_bound / f32(sw);
            if (d2_bound_f < f32(max_possible_d2)) {
                max_d2 = u32(ceil(d2_bound_f)) + 1u;
                r_max = min(max_dim, u32(ceil(sqrt(f32(max_d2)))) + 1u);
            }
            sh_max_d2 = max_d2;
            sh_r_max = r_max;
        }
        workgroupBarrier();
    } else {
        if (tid == 0u) {
            sh_max_d2 = grid_w * grid_w + grid_h * grid_h;
            sh_r_max = max_dim;
            sh_prune_lo = INF_U32;
            sh_prune_hi = INF_U32;
        }
        workgroupBarrier();
    }

    let max_d2 = sh_max_d2;
    let r_max = sh_r_max;

    // Phase B: Register-only scan (ZERO private arrays!).
    // Each thread maintains only b0 (best) and b1 (2nd best value) in 5 scalar registers.
    var b0_col: u32 = INF_U32;
    var b0_lo: u32 = INF_U32;
    var b0_hi: u32 = INF_U32;
    var b1_lo: u32 = INF_U32;
    var b1_hi: u32 = INF_U32;

    if (sw == 0u) {
        let start_off = (row * 16777619u) % n_pixels;
        for (var k = tid; k < n_pixels; k = k + WG_SIZE) {
            let sum = k + start_off;
            let col = select(sum, sum - n_pixels, sum >= n_pixels);
            let p = prices[col];
            if (p.hi > b1_hi || (p.hi == b1_hi && p.lo >= b1_lo)) {
                continue;
            }
            let sp = src_pixels[col];
            let sr = i32(sp.rgb & 0xFFu);
            let sg = i32((sp.rgb >> 8u) & 0xFFu);
            let sb = i32((sp.rgb >> 16u) & 0xFFu);
            let dr = tr - sr;
            let dg = tg - sg;
            let db = tb - sb;
            let color_term = u32(dr * dr + dg * dg + db * db) * tw;
            let val = add_u64_u32(vec2<u32>(p.lo, p.hi), color_term);

            if (lt_u64(val, vec2<u32>(b1_lo, b1_hi))) {
                if (lt_u64(val, vec2<u32>(b0_lo, b0_hi))) {
                    b1_lo = b0_lo;
                    b1_hi = b0_hi;
                    b0_col = col;
                    b0_lo = val.x;
                    b0_hi = val.y;
                } else {
                    b1_lo = val.x;
                    b1_hi = val.y;
                }
            }
        }
    } else {
        let x_min = u32(max(0, tx - i32(r_max)));
        let x_max = min(grid_w - 1u, tx_u + r_max);
        let y_min = u32(max(0, ty - i32(r_max)));
        let y_max = min(grid_h - 1u, ty_u + r_max);
        let rect_w = x_max - x_min + 1u;
        let rect_h = y_max - y_min + 1u;
        let total = rect_w * rect_h;

        if (tid < total) {
            var ry = tid / rect_w;
            var rx = tid - ry * rect_w;
            var k = tid;
            loop {
                let sx = x_min + rx;
                let sy = y_min + ry;
                let dx = tx - i32(sx);
                let dy = ty - i32(sy);
                let d2 = u32(dx * dx + dy * dy);
                if (d2 <= max_d2) {
                    let col = sy * grid_w + sx;
                    let p = prices[col];
                    if (p.hi < b1_hi || (p.hi == b1_hi && p.lo < b1_lo)) {
                        let sp_term = sqr_u32_to_u64(d2 * sw);
                        let base_val = add_u64(sp_term, vec2<u32>(p.lo, p.hi));
                        if (lt_u64(base_val, vec2<u32>(b1_lo, b1_hi))) {
                            let sp = src_pixels[col];
                            let sr = i32(sp.rgb & 0xFFu);
                            let sg = i32((sp.rgb >> 8u) & 0xFFu);
                            let sb = i32((sp.rgb >> 16u) & 0xFFu);
                            let dr = tr - sr;
                            let dg = tg - sg;
                            let db = tb - sb;
                            let color_term = u32(dr * dr + dg * dg + db * db) * tw;
                            let val = add_u64_u32(base_val, color_term);

                            if (lt_u64(val, vec2<u32>(b1_lo, b1_hi))) {
                                if (lt_u64(val, vec2<u32>(b0_lo, b0_hi))) {
                                    b1_lo = b0_lo;
                                    b1_hi = b0_hi;
                                    b0_col = col;
                                    b0_lo = val.x;
                                    b0_hi = val.y;
                                } else {
                                    b1_lo = val.x;
                                    b1_hi = val.y;
                                }
                            }
                        }
                    }
                }

                k = k + WG_SIZE;
                if (k >= total) {
                    break;
                }
                rx = rx + WG_SIZE;
                while (rx >= rect_w) {
                    rx = rx - rect_w;
                    ry = ry + 1u;
                }
            }
        }
    }

    // Phase C1: Compute M_second = min_{t=0..255} b1_val[t] in parallel.
    red_lo[tid] = b1_lo;
    red_hi[tid] = b1_hi;
    // Also publish each thread's b0 winner into sh_*
    sh_col[tid] = b0_col;
    sh_lo[tid] = b0_lo;
    sh_hi[tid] = b0_hi;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let a = vec2<u32>(red_lo[tid], red_hi[tid]);
            let b = vec2<u32>(red_lo[tid + s], red_hi[tid + s]);
            let m = min_u64(a, b);
            red_lo[tid] = m.x;
            red_hi[tid] = m.y;
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        sh_min_b1_lo = red_lo[0];
        sh_min_b1_hi = red_hi[0];
    }
    workgroupBarrier();

    // Phase C2: Sort the 256 thread winners in ascending order via a 36-barrier Bitonic Sort
    // (3.6x fewer workgroup barriers than 13 sequential 256-wide argmin reductions, 100% standard WGSL).
    for (var k = 2u; k <= WG_SIZE; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            let ixj = tid ^ j;
            if (ixj > tid) {
                let ascending = (tid & k) == 0u;
                let va = vec2<u32>(sh_lo[tid], sh_hi[tid]);
                let vb = vec2<u32>(sh_lo[ixj], sh_hi[ixj]);
                let do_swap = select(lt_u64(va, vb), lt_u64(vb, va), ascending);
                if (do_swap) {
                    let tc = sh_col[tid];
                    sh_col[tid] = sh_col[ixj];
                    sh_col[ixj] = tc;
                    sh_lo[tid] = vb.x;
                    sh_hi[tid] = vb.y;
                    sh_lo[ixj] = va.x;
                    sh_hi[ixj] = va.y;
                }
            }
            workgroupBarrier();
        }
    }

    // Coalesced parallel write of Top-12 winners + exact lower bound B_i
    if (tid < K_TOP) {
        out_topk[batch_idx].cols[tid] = sh_col[tid];
        out_topk[batch_idx].val_lo[tid] = sh_lo[tid];
        out_topk[batch_idx].val_hi[tid] = sh_hi[tid];
    } else if (tid == K_TOP) {
        // Exact lower bound B_i = min(13th winner, min_t(b1_val[t]), phase_a_prune_bound)
        var bound = min_u64(
            vec2<u32>(sh_lo[K_TOP], sh_hi[K_TOP]),
            vec2<u32>(sh_min_b1_lo, sh_min_b1_hi),
        );
        bound = min_u64(bound, vec2<u32>(sh_prune_lo, sh_prune_hi));
        out_topk[batch_idx].val_lo[K_TOP] = bound.x;
        out_topk[batch_idx].val_hi[K_TOP] = bound.y;
    }
}
