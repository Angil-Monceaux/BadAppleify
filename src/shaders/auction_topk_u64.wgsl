// Native 64-Bit RTX (`SHADER_INT64`) Exact Top-12 + Exact Lower-Bound Auction Compute Shader.
//
// Native 64-bit integer optimizations over generic WebGPU `auction_topk.wgsl`:
// - Native 64-bit hardware `u64` arithmetic (zero `vec2<u32>` software carry emulation!).
// - Passes exact `min_price` in params so Phase A subtracts `min_price` from `v_bound`, keeping
//   the exact search radius `r_max` razor-tight even as dual prices climb!
// - Compact 36-barrier parallel Bitonic Sort on native `u64` (~5.1 KB shared memory -> max SM occupancy).

struct AuctionParams {
    grid_w: u32,
    n_pixels: u32,
    spatial_weight: u32,
    batch_len: u32,
    dispatch_x: u32,
    grid_h: u32,
    min_price_lo: u32,
    min_price_hi: u32,
};

struct PackedSrc {
    pos_xy: u32, // sx | (sy << 16)
    rgb: u32,    // r | (g << 8) | (b << 16)
};

struct PackedTgt {
    pos_xy: u32, // tx | (ty << 16)
    rgbw: u32,   // r | (g << 8) | (b << 16) | (w << 24)
};

struct TopKOut {
    cols: array<u32, 12>,
    val_lo: array<u32, 13>,
    val_hi: array<u32, 13>,
};

@group(0) @binding(0) var<uniform> params: AuctionParams;
@group(0) @binding(1) var<storage, read> src_pixels: array<PackedSrc>;
@group(0) @binding(2) var<storage, read> tgt_pixels: array<PackedTgt>;
@group(0) @binding(3) var<storage, read> prices: array<u64>;
@group(0) @binding(4) var<storage, read> active_rows: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_topk: array<TopKOut>;

const WG_SIZE: u32 = 256u;
const K_TOP: u32 = 12u;
const INF_U32: u32 = 0xFFFFFFFFu;
const INF_U64: u64 = 0xFFFFFFFFFFFFFFFFlu;

var<workgroup> sh_col: array<u32, 256>;
var<workgroup> sh_val: array<u64, 256>;
var<workgroup> red_val: array<u64, 256>;

var<workgroup> sh_max_d2: u32;
var<workgroup> sh_r_max: u32;
var<workgroup> sh_prune_val: u64;
var<workgroup> sh_min_b1: u64;

fn min_u64(a: u64, b: u64) -> u64 {
    return select(b, a, a < b);
}

fn max_u64(a: u64, b: u64) -> u64 {
    return select(a, b, a < b);
}

fn eval_effective_cost(
    tx: i32,
    ty: i32,
    tr: i32,
    tg: i32,
    tb: i32,
    tw: u32,
    col: u32,
    sw: u32,
) -> u64 {
    let sp = src_pixels[col];
    let p = prices[col];
    let sr = i32(sp.rgb & 0xFFu);
    let sg = i32((sp.rgb >> 8u) & 0xFFu);
    let sb = i32((sp.rgb >> 16u) & 0xFFu);
    let dr = tr - sr;
    let dg = tg - sg;
    let db = tb - sb;
    let color_term = u64(u32(dr * dr + dg * dg + db * db) * tw);

    if (sw == 0u) {
        return p + color_term;
    }

    let sx = i32(sp.pos_xy & 0xFFFFu);
    let sy = i32(sp.pos_xy >> 16u);
    let dx = tx - sx;
    let dy = ty - sy;
    let sw_d2 = u64(u32(dx * dx + dy * dy)) * u64(sw);
    return sw_d2 * sw_d2 + color_term + p;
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

    // Phase A: Sample 16x16 local window, take max of 16 disjoint group mins -> exact upper bound
    // on global 13th-best, then subtract `min_price` to compute razor-tight search radius `r_max`!
    if (sw > 0u && grid_w >= 16u && grid_h >= 16u) {
        let win_x0 = u32(clamp(tx - 8, 0, i32(grid_w) - 16));
        let win_y0 = u32(clamp(ty - 8, 0, i32(grid_h) - 16));
        let lx = win_x0 + (tid & 15u);
        let ly = win_y0 + (tid >> 4u);
        red_val[tid] = eval_effective_cost(tx, ty, tr, tg, tb, tw, ly * grid_w + lx, sw);
        workgroupBarrier();

        let local_lane = tid & 15u;
        for (var s = 8u; s > 0u; s = s >> 1u) {
            if (local_lane < s) {
                red_val[tid] = min_u64(red_val[tid], red_val[tid + s]);
            }
            workgroupBarrier();
        }

        if (tid < 16u) {
            sh_val[tid] = red_val[tid << 4u];
        }
        workgroupBarrier();

        for (var s = 8u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                sh_val[tid] = max_u64(sh_val[tid], sh_val[tid + s]);
            }
            workgroupBarrier();
        }

        if (tid == 0u) {
            let v_bound = sh_val[0];
            sh_prune_val = v_bound;

            let min_p = u64(params.min_price_hi) * 4294967296lu + u64(params.min_price_lo);
            let budget = select(0lu, v_bound - min_p, v_bound > min_p);

            let max_possible_d2 = grid_w * grid_w + grid_h * grid_h;
            var max_d2 = max_possible_d2;
            var r_max = max_dim;
            let sp_w_bound = sqrt(f32(budget)) * 1.001 + 4.0;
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
            sh_prune_val = INF_U64;
        }
        workgroupBarrier();
    }

    let max_d2 = sh_max_d2;
    let r_max = sh_r_max;

    // Phase B: Register-only native u64 scan.
    var b0_col: u32 = INF_U32;
    var b0_val: u64 = INF_U64;
    var b1_val: u64 = INF_U64;

    if (sw == 0u) {
        let start_off = (row * 16777619u) % n_pixels;
        for (var k = tid; k < n_pixels; k = k + WG_SIZE) {
            let sum = k + start_off;
            let col = select(sum, sum - n_pixels, sum >= n_pixels);
            let p = prices[col];
            if (p >= b1_val) {
                continue;
            }
            let sp = src_pixels[col];
            let sr = i32(sp.rgb & 0xFFu);
            let sg = i32((sp.rgb >> 8u) & 0xFFu);
            let sb = i32((sp.rgb >> 16u) & 0xFFu);
            let dr = tr - sr;
            let dg = tg - sg;
            let db = tb - sb;
            let val = p + u64(u32(dr * dr + dg * dg + db * db) * tw);

            if (val < b1_val) {
                if (val < b0_val) {
                    b1_val = b0_val;
                    b0_col = col;
                    b0_val = val;
                } else {
                    b1_val = val;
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
                    if (p < b1_val) {
                        let sw_d2 = u64(d2) * u64(sw);
                        let base_val = sw_d2 * sw_d2 + p;
                        if (base_val < b1_val) {
                            let sp = src_pixels[col];
                            let sr = i32(sp.rgb & 0xFFu);
                            let sg = i32((sp.rgb >> 8u) & 0xFFu);
                            let sb = i32((sp.rgb >> 16u) & 0xFFu);
                            let dr = tr - sr;
                            let dg = tg - sg;
                            let db = tb - sb;
                            let val = base_val + u64(u32(dr * dr + dg * dg + db * db) * tw);

                            if (val < b1_val) {
                                if (val < b0_val) {
                                    b1_val = b0_val;
                                    b0_col = col;
                                    b0_val = val;
                                } else {
                                    b1_val = val;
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

    // Phase C1: Parallel min reduction of b1_val
    red_val[tid] = b1_val;
    sh_col[tid] = b0_col;
    sh_val[tid] = b0_val;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red_val[tid] = min_u64(red_val[tid], red_val[tid + s]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        sh_min_b1 = red_val[0];
    }
    workgroupBarrier();

    // Phase C2: 36-barrier parallel Bitonic Sort on native u64
    for (var k = 2u; k <= WG_SIZE; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            let ixj = tid ^ j;
            if (ixj > tid) {
                let ascending = (tid & k) == 0u;
                let va = sh_val[tid];
                let vb = sh_val[ixj];
                let do_swap = select(va < vb, vb < va, ascending);
                if (do_swap) {
                    let tc = sh_col[tid];
                    sh_col[tid] = sh_col[ixj];
                    sh_col[ixj] = tc;
                    sh_val[tid] = vb;
                    sh_val[ixj] = va;
                }
            }
            workgroupBarrier();
        }
    }

    // Coalesced parallel write of Top-12 winners + exact lower bound B_i
    if (tid < K_TOP) {
        let v = sh_val[tid];
        out_topk[batch_idx].cols[tid] = sh_col[tid];
        out_topk[batch_idx].val_lo[tid] = u32(v & 0xFFFFFFFFlu);
        out_topk[batch_idx].val_hi[tid] = u32(v >> 32u);
    } else if (tid == K_TOP) {
        var bound = min_u64(sh_val[K_TOP], sh_min_b1);
        bound = min_u64(bound, sh_prune_val);
        out_topk[batch_idx].val_lo[K_TOP] = u32(bound & 0xFFFFFFFFlu);
        out_topk[batch_idx].val_hi[K_TOP] = u32(bound >> 32u);
    }
}
