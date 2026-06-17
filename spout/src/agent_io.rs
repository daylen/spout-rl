//! Shared RL-agent I/O: the canonical observation builder and action decoder
//! used by both the headless harness and the in-process live-play agent mode.
//!
//! Keeping this in the library (rather than duplicated per binary) guarantees
//! the observation a deployed policy sees is byte-for-byte the one it was
//! trained on. The format mirrors `spout_gym/src/sim.rs::Env::observe`.

use crate::game_params::GameParams;

pub const OBS_SIZE: usize = 84;
pub const OBS_SCALE: i32 = 2;
pub const OBS_BELOW: i32 = 48;
pub const NUM_SCALARS: usize = 9;
/// Decisions are made every Nth game frame; the action is held in between.
pub const FRAME_SKIP: u32 = 4;
/// Particle struct is position[2] + velocity[2] + ttl + subframe = 6 f32.
pub const PARTICLE_STRIDE: usize = 6;

/// Decode a discrete action into `(thrust, rotate)` matching the training env.
/// 0 noop, 1 thrust, 2 left, 3 right, 4 thrust+left, 5 thrust+right.
pub fn decode_action(action: u8) -> (f32, f32) {
    match action {
        1 => (1.0, 0.0),
        2 => (0.0, 1.0),
        3 => (0.0, -1.0),
        4 => (1.0, 1.0),
        5 => (1.0, -1.0),
        _ => (0.0, 0.0),
    }
}

/// Snapshot of play state needed to build an observation.
pub struct PlayView {
    pub ship_pos: [f32; 2],
    pub ship_vel: [f32; 2],
    pub ship_orientation: f32,
    pub viewport_offset: i32,
    pub progress_height: i32,
    /// Seconds remaining on the level timer.
    pub timer_remaining: f32,
}

/// Build the 2×84×84 image (`img`, len 2*OBS_SIZE*OBS_SIZE) and 9 scalars
/// (`sca`) from current game state.
///
/// `terrain` is the composite-tile buffer (`level_width * terrain_rows` cells,
/// row-major from `terrain_offset`); `particles` is the raw particle buffer as
/// f32 (PARTICLE_STRIDE per particle: x, y, vx, vy, ttl, _).
#[allow(clippy::too_many_arguments)]
pub fn build_observation(
    terrain: &[i32],
    terrain_offset: i32,
    terrain_rows: i32,
    particles: &[f32],
    view: &PlayView,
    params: &GameParams,
    img: &mut [f32],
    sca: &mut [f32],
) {
    let s = OBS_SIZE;
    let w = params.level_width as i32;
    let span = s as i32 * OBS_SCALE;
    let x0 = view.ship_pos[0].floor() as i32 - span / 2;
    let y0 = view.ship_pos[1].floor() as i32 - OBS_BELOW;
    let inv_area = 1.0 / (OBS_SCALE * OBS_SCALE) as f32;

    let solid_at = |x: i32, y: i32| -> bool {
        if x < 0 || x >= w || y < 0 {
            return true; // out-of-bounds sides / floor read as walls
        }
        let row = y - terrain_offset;
        if row < 0 || row >= terrain_rows {
            return false; // outside the active window: unknown -> empty
        }
        terrain[(row * w + x) as usize] > 0
    };

    // Channel 0: terrain occupancy (fraction of each OBS_SCALE^2 block solid).
    for py in 0..s {
        let wy_base = y0 + ((s - 1 - py) as i32) * OBS_SCALE;
        for px in 0..s {
            let wx_base = x0 + px as i32 * OBS_SCALE;
            let mut acc = 0.0f32;
            for dy in 0..OBS_SCALE {
                for dx in 0..OBS_SCALE {
                    if solid_at(wx_base + dx, wy_base + dy) {
                        acc += 1.0;
                    }
                }
            }
            img[py * s + px] = acc * inv_area;
        }
    }

    // Channel 1: live particle density.
    let ch1 = &mut img[s * s..2 * s * s];
    ch1.iter_mut().for_each(|v| *v = 0.0);
    let norm = 1.0 / (OBS_SCALE * OBS_SCALE) as f32 / 2.0;
    for p in particles.chunks_exact(PARTICLE_STRIDE) {
        let ttl = p[4];
        if ttl <= 0.0 {
            continue;
        }
        let wx = p[0].floor() as i32 - x0;
        let wy = p[1].floor() as i32 - y0;
        if wx < 0 || wy < 0 {
            continue;
        }
        let px = (wx / OBS_SCALE) as i64;
        let py = s as i64 - 1 - (wy / OBS_SCALE) as i64;
        if px >= s as i64 || py < 0 || py >= s as i64 {
            continue;
        }
        let v = &mut ch1[(py as usize) * s + px as usize];
        *v = (*v + norm).min(1.0);
    }

    // Scalars (must match sim.rs::observe order).
    let limit = params.level_params.level_time_limit_seconds;
    let lh = params.level_height as f32;
    sca[0] = view.ship_vel[0] / params.ship_params.max_speed;
    sca[1] = view.ship_vel[1] / params.ship_params.max_speed;
    sca[2] = view.ship_orientation.sin();
    sca[3] = view.ship_orientation.cos();
    sca[4] = view.ship_pos[0] / params.level_width as f32;
    sca[5] = (view.ship_pos[1] - view.viewport_offset as f32) / params.viewport_height as f32;
    sca[6] = (view.timer_remaining / limit).min(3.0);
    sca[7] = (view.progress_height % params.level_height as i32) as f32 / lh;
    sca[8] = (view.progress_height as f32 - view.ship_pos[1]) / params.viewport_height as f32;
}
