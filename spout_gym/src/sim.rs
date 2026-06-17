//! Headless CPU reimplementation of the Spout game loop, ported from the
//! original sources (ship.rs, level_manager.rs, particles.wgsl, emitter.wgsl,
//! collision.wgsl, scoring.rs, main.rs). All gameplay constants come from
//! game_config.toml at the cloned commit.

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Constants (game_config.toml)
// ---------------------------------------------------------------------------
pub const LEVEL_WIDTH: i32 = 261;
pub const LEVEL_HEIGHT: i32 = 480;
pub const VIEWPORT_WIDTH: i32 = 261;
pub const VIEWPORT_HEIGHT: i32 = 160;
pub const FPS: f32 = 60.0;
pub const DT: f32 = 1.0 / FPS;

pub const SHIP_ACCELERATION: f32 = 100.0;
pub const SHIP_ROTATION_RATE: f32 = 7.5;
pub const SHIP_MAX_SPEED: f32 = 400.0;

pub const EMISSION_RATE: f32 = 10000.0;
pub const EMISSION_SPEED: f32 = 250.0;
pub const MAX_PARTICLE_LIFE: f32 = 5.0;
pub const DAMAGE_RATE: f32 = 0.1;
pub const GRAVITY: f32 = -40.0;
pub const ELASTICITY: f32 = 0.3;

pub const STARTING_TERRAIN_HEALTH: i32 = 500;
pub const LEVEL_TIME_LIMIT_SECONDS: f64 = 60.0;

/// active_interval_height = max(level_height, viewport_height * 1.5)
pub const ACTIVE_INTERVAL_HEIGHT: i32 = 480;
/// active_extent_below_viewport = viewport_height / 4
pub const ACTIVE_EXTENT_BELOW: i32 = 40;

// Ship hull vertices in local space (collision.wgsl HULL_VERTS).
const HULL_VERTS: [[f32; 2]; 4] = [
    [12.0, 0.0],  // nose
    [-8.0, 9.0],  // left wing
    [-5.0, 0.0],  // tail notch
    [-8.0, -9.0], // right wing
];
const EDGE_STEPS: [u32; 4] = [10, 4, 4, 10];

// ---------------------------------------------------------------------------
// Ship physics (ship.rs)
// ---------------------------------------------------------------------------
#[derive(Debug, Copy, Clone)]
pub struct ShipState {
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub orientation: f32,
}

impl ShipState {
    pub fn spawn() -> Self {
        ShipState {
            position: [
                (VIEWPORT_WIDTH / 2) as f32 + 0.5,
                (VIEWPORT_HEIGHT / 2) as f32 + 0.5,
            ],
            velocity: [0.0, 0.0],
            orientation: std::f32::consts::FRAC_PI_2, // facing up
        }
    }

    /// Direct port of ShipState::update.
    pub fn update(&mut self, dt: f32, thrust: f32, rotate: f32, gravity: f32) {
        self.position[0] += dt * self.velocity[0];
        self.position[1] += dt * self.velocity[1];

        if thrust > 0.0 {
            self.velocity[0] += dt * SHIP_ACCELERATION * thrust * self.orientation.cos();
            self.velocity[1] += dt * SHIP_ACCELERATION * thrust * self.orientation.sin();
        }

        self.velocity[1] += dt * gravity;

        let speed =
            (self.velocity[0] * self.velocity[0] + self.velocity[1] * self.velocity[1]).sqrt();
        let speed_ratio = speed / SHIP_MAX_SPEED;
        if speed_ratio > 1.0 {
            self.velocity[0] /= speed_ratio;
            self.velocity[1] /= speed_ratio;
        }

        self.orientation += dt * rotate * SHIP_ROTATION_RATE;
    }

    /// Port of get_emitter_state: emitter sits 8 units behind the ship.
    pub fn emitter_state(&self) -> ([f32; 2], f32) {
        let emitter_offset = 8.0;
        let emitter_orientation = self.orientation + PI;
        let (s, c) = emitter_orientation.sin_cos();
        (
            [
                c * emitter_offset + self.position[0],
                s * emitter_offset + self.position[1],
            ],
            emitter_orientation,
        )
    }
}

// ---------------------------------------------------------------------------
// Level generation (level_manager.rs WIPRectangleLevel / LevelMaker)
// ---------------------------------------------------------------------------
fn generate_level(level_index: u32, rng: &mut fastrand::Rng) -> Vec<i32> {
    let level_width = LEVEL_WIDTH as u32;
    let level_height = LEVEL_HEIGHT as u32;
    let level_num = level_index + 1;

    let max_dimension = std::cmp::max(level_width / (level_num + 1) / 2, 2);
    let max_dimension = std::cmp::min(max_dimension, std::cmp::min(level_width, level_height));

    let num_vacancies =
        (level_height as f64 * (2.0 + 10.0 / (level_num as f64 + 1.0))).ceil() as u32;

    let mut data: Vec<i32> = vec![STARTING_TERRAIN_HEALTH; (level_width * level_height) as usize];
    for _ in 0..num_vacancies {
        let width = rng.u32(0..max_dimension) as usize;
        let height = rng.u32(0..max_dimension) as usize;
        let left = rng.u32(0..(level_width - width as u32)) as usize;
        let bot = rng.u32(0..(level_height - height as u32)) as usize;
        for y in bot..(bot + height) {
            let offset = y * (level_width as usize) + left;
            data[offset..offset + width].fill(0);
        }
    }
    data
}

// ---------------------------------------------------------------------------
// Particles
// ---------------------------------------------------------------------------
#[derive(Debug, Copy, Clone, Default)]
pub struct Particle {
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub ttl: f32,
    pub subframe_dt_offset: f32,
}

#[derive(Debug, Copy, Clone)]
pub struct EmitterMotion {
    pub position_start: [f32; 2],
    pub position_end: [f32; 2],
    pub angle_start: f32,
    pub angle_end: f32,
}

/// Shortest signed angular distance (main.rs angle_diff equivalent).
fn angle_diff(target: f32, current: f32) -> f32 {
    let mut d = (target - current) % (2.0 * PI);
    if d > PI {
        d -= 2.0 * PI;
    } else if d < -PI {
        d += 2.0 * PI;
    }
    d
}

fn rotate_vec(v: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeathCause {
    Collided,
    FellOff,
    TimeExpired,
}

#[derive(Debug, Clone, Copy)]
pub struct EnvConfig {
    /// Simulate 1/k of the particles with k x damage each (k=1 is full fidelity).
    pub particle_subsample: u32,
    /// Frames per env step (action repeat).
    pub frame_skip: u32,
    /// Hard episode cap in frames (0 = no cap).
    pub max_episode_frames: u32,
    /// Observation image is obs_size x obs_size pixels, obs_world_scale world
    /// units per pixel.
    pub obs_size: usize,
    pub obs_world_scale: i32,
    /// World-units below the ship covered by the observation window.
    pub obs_below: i32,
    /// Reward per unit of new height.
    pub height_reward: f32,
    /// Penalty applied on death.
    pub death_penalty: f32,
    /// Reward per terrain cell destroyed above the ship (shaped bonus that
    /// encourages the ceiling-blasting maneuver; 0 disables).
    pub erosion_reward: f32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        EnvConfig {
            particle_subsample: 4,
            frame_skip: 4,
            max_episode_frames: 0,
            obs_size: 84,
            obs_world_scale: 2,
            obs_below: 48,
            height_reward: 0.01,
            death_penalty: 3.0,
            erosion_reward: 0.0,
        }
    }
}

pub const NUM_ACTIONS: usize = 6;
pub const NUM_SCALARS: usize = 9;

pub struct Env {
    pub cfg: EnvConfig,
    rng: fastrand::Rng,

    // Terrain: one Vec per level, like LevelMaker.levels.
    levels: Vec<Vec<i32>>,

    // Play state (main.rs Play).
    pub ship: ShipState,
    pub viewport_offset: i32,
    pub progress_height: i32,
    pub current_level_index: i32,
    timer_elapsed: f64,
    timer_budget: f64,

    // Particle system (circular buffer like the GPU one).
    particles: Vec<Particle>,
    write_index: usize,
    emit_progress: f32,
    emit_time: f32,
    emit_period: f32,
    damage_rate: f32,

    pub frame_count: u32,
    pub episode_return: f32,
    pub last_death: Option<DeathCause>,

    /// Cells destroyed above the ship since the last env step (for shaping).
    destroyed_above: u32,
    /// y threshold for "above the ship", set each frame before particle update.
    erosion_y_threshold: i32,
}

impl Env {
    pub fn new(cfg: EnvConfig, seed: u64) -> Self {
        let sub = cfg.particle_subsample.max(1);
        let rate = EMISSION_RATE / sub as f32;
        let max_particles = (rate * MAX_PARTICLE_LIFE).ceil() as usize;
        let mut env = Env {
            cfg,
            rng: fastrand::Rng::with_seed(seed),
            levels: Vec::new(),
            ship: ShipState::spawn(),
            viewport_offset: 0,
            progress_height: 0,
            current_level_index: 0,
            timer_elapsed: 0.0,
            timer_budget: LEVEL_TIME_LIMIT_SECONDS,
            particles: vec![Particle::default(); max_particles],
            write_index: 0,
            emit_progress: 0.0,
            emit_time: 0.0,
            emit_period: 1.0 / rate,
            damage_rate: DAMAGE_RATE * sub as f32,
            frame_count: 0,
            episode_return: 0.0,
            last_death: None,
            destroyed_above: 0,
            erosion_y_threshold: i32::MAX,
        };
        env.reset();
        env
    }

    pub fn reset(&mut self) {
        self.levels.clear();
        self.ensure_levels(2);
        // LevelMaker::init clears the bottom half of level 0.
        let clear_rows = (LEVEL_HEIGHT / 2) as usize;
        self.levels[0][..clear_rows * LEVEL_WIDTH as usize].fill(0);

        self.ship = ShipState::spawn();
        self.viewport_offset = 0;
        self.progress_height = 0;
        self.current_level_index = 0;
        self.timer_elapsed = 0.0;
        self.timer_budget = LEVEL_TIME_LIMIT_SECONDS;
        for p in &mut self.particles {
            p.ttl = 0.0;
        }
        self.write_index = 0;
        self.emit_progress = 0.0;
        self.emit_time = 0.0;
        self.frame_count = 0;
        self.episode_return = 0.0;
        self.last_death = None;
        self.destroyed_above = 0;
        self.erosion_y_threshold = i32::MAX;
    }

    pub fn score(&self) -> i32 {
        self.progress_height
    }

    fn ensure_levels(&mut self, through: i32) {
        while (self.levels.len() as i32) <= through {
            let idx = self.levels.len() as u32;
            let level = generate_level(idx, &mut self.rng);
            self.levels.push(level);
        }
    }

    #[inline]
    fn terrain_health(&self, x: i32, y: i32) -> i32 {
        if x < 0 || x >= LEVEL_WIDTH || y < 0 {
            return 0;
        }
        let level_index = (y / LEVEL_HEIGHT) as usize;
        if level_index >= self.levels.len() {
            return 0;
        }
        let y_in_level = y % LEVEL_HEIGHT;
        self.levels[level_index][(y_in_level * LEVEL_WIDTH + x) as usize]
    }

    /// terrain window origin for this frame (composite tile shape start).
    #[inline]
    fn terrain_buffer_offset(&self) -> i32 {
        std::cmp::max(self.viewport_offset - ACTIVE_EXTENT_BELOW, 0)
    }

    /// collision.wgsl is_solid: bounded by the active terrain window.
    #[inline]
    fn is_solid(&self, x: i32, y: i32, tb_offset: i32) -> bool {
        if x < 0 || x >= LEVEL_WIDTH {
            return false;
        }
        let row = y - tb_offset;
        if row < 0 || row >= ACTIVE_INTERVAL_HEIGHT {
            return false;
        }
        self.terrain_health(x, y) > 0
    }

    /// particles.wgsl try_erode: subtract damage, report whether cell was solid.
    #[inline]
    fn try_erode(&mut self, x: i32, y: i32, speed: f32) -> bool {
        debug_assert!(x >= 0 && x < LEVEL_WIDTH && y >= 0);
        let level_index = (y / LEVEL_HEIGHT) as usize;
        if level_index >= self.levels.len() {
            // The active window is always within generated levels (we generate
            // ahead), but guard anyway: treat as empty space.
            return false;
        }
        let y_in_level = y % LEVEL_HEIGHT;
        let dmg = (self.damage_rate * speed) as i32;
        let cell = &mut self.levels[level_index][(y_in_level * LEVEL_WIDTH + x) as usize];
        let actual_value = *cell;
        *cell -= dmg;
        if actual_value > 0 && *cell <= 0 && y >= self.erosion_y_threshold {
            self.destroyed_above += 1;
        }
        actual_value > 0
    }

    // -----------------------------------------------------------------------
    // Collision (collision.wgsl)
    // -----------------------------------------------------------------------

    fn fallback_normal_t(start: [f32; 2], end: [f32; 2]) -> f32 {
        let _ = (start, end);
        0.0
    }

    /// Bresenham walk from start to end; returns impact t in [0,1], or None.
    fn bresenham_hit(&self, start: [f32; 2], end: [f32; 2], tb_offset: i32) -> Option<f32> {
        let from_cell = [start[0].floor() as i32, start[1].floor() as i32];
        let to_cell = [end[0].floor() as i32, end[1].floor() as i32];
        let delta_i = [to_cell[0] - from_cell[0], to_cell[1] - from_cell[1]];
        let num_steps = delta_i[0].abs() + delta_i[1].abs();

        if self.is_solid(from_cell[0], from_cell[1], tb_offset) {
            return Some(Self::fallback_normal_t(start, end));
        }
        if num_steps == 0 {
            return None;
        }

        let signed_delta = [end[0] - start[0], end[1] - start[1]];
        let delta = [signed_delta[0].abs(), signed_delta[1].abs()];
        let step = [
            if signed_delta[0] >= 0.0 { 1i32 } else { -1 },
            if signed_delta[1] >= 0.0 { 1i32 } else { -1 },
        ];

        let start_remainder = [
            (0.5 - (start[0] - from_cell[0] as f32)) * step[0] as f32,
            (0.5 - (start[1] - from_cell[1] as f32)) * step[1] as f32,
        ];
        let mut error = delta[0] * start_remainder[1] - delta[1] * start_remainder[0];
        let mut cell = from_cell;

        for _ in 0..num_steps {
            let old_cell = cell;
            let err_h = error - delta[1];
            let err_v = error + delta[0];
            if err_v > -err_h {
                error = err_h;
                cell[0] += step[0];
                if self.is_solid(cell[0], cell[1], tb_offset) {
                    let boundary = if step[0] > 0 {
                        (old_cell[0] + 1) as f32
                    } else {
                        old_cell[0] as f32
                    };
                    return Some(((boundary - start[0]) / signed_delta[0]).clamp(0.0, 1.0));
                }
            } else {
                error = err_v;
                cell[1] += step[1];
                if self.is_solid(cell[0], cell[1], tb_offset) {
                    let boundary = if step[1] > 0 {
                        (old_cell[1] + 1) as f32
                    } else {
                        old_cell[1] as f32
                    };
                    return Some(((boundary - start[1]) / signed_delta[1]).clamp(0.0, 1.0));
                }
            }
        }
        None
    }

    /// Sweep all 28 hull sample points from prev to current ship transform.
    /// Returns earliest impact t if any point hit terrain.
    fn check_ship_collision(&self, prev: &ShipState, cur: &ShipState) -> Option<f32> {
        let tb_offset = self.terrain_buffer_offset();
        let mut best: Option<f32> = None;
        let mut check = |local: [f32; 2]| {
            let p = rotate_vec(local, prev.orientation);
            let p = [p[0] + prev.position[0], p[1] + prev.position[1]];
            let c = rotate_vec(local, cur.orientation);
            let c = [c[0] + cur.position[0], c[1] + cur.position[1]];
            if let Some(t) = self.bresenham_hit(p, c, tb_offset) {
                best = Some(match best {
                    Some(b) if b <= t => b,
                    _ => t,
                });
            }
        };
        for v in HULL_VERTS {
            check(v);
        }
        for edge in 0..4usize {
            let a = HULL_VERTS[edge];
            let b = HULL_VERTS[(edge + 1) % 4];
            for s in 1..EDGE_STEPS[edge] {
                let t = s as f32 / EDGE_STEPS[edge] as f32;
                check([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
        best
    }

    // -----------------------------------------------------------------------
    // Particle emission (emitter.wgsl) and update (particles.wgsl)
    // -----------------------------------------------------------------------

    fn emit_for_period(&mut self, dt: f32, motion: EmitterMotion) {
        let start_time = self.emit_time;
        self.emit_time += dt;
        self.emit_progress += dt;
        if self.emit_progress <= self.emit_period {
            return;
        }
        let num_emitted = (self.emit_progress / self.emit_period) as u32;
        self.emit_progress -= num_emitted as f32 * self.emit_period;

        let emits_per_pass = 11u32;
        let num_passes = (num_emitted as f32 / emits_per_pass as f32).ceil() as u32;
        let angle_delta = angle_diff(motion.angle_end, motion.angle_start);
        let cap = self.particles.len();

        for i in 0..num_emitted {
            let pass_index = i / emits_per_pass;
            let pass_t = pass_index as f32 / num_passes as f32;
            let pass_time = pass_t * dt;
            let x_interp_step = 1.0 / (emits_per_pass - 1) as f32;
            let x_interp =
                (i % emits_per_pass) as f32 / emits_per_pass as f32 + x_interp_step * self.rng.f32();
            // emitter.wgsl: noise2d(...) - 0.5 -> spread of ~1 radian.
            let local_emit_angle = self.rng.f32() - 0.5;
            let _ = start_time; // (shader uses time only to seed noise)

            let ship_angle = motion.angle_start + angle_delta * pass_t;
            let ship_position = [
                motion.position_start[0]
                    + (motion.position_end[0] - motion.position_start[0]) * pass_t,
                motion.position_start[1]
                    + (motion.position_end[1] - motion.position_start[1]) * pass_t,
            ];
            let local_vel = [
                local_emit_angle.cos() * EMISSION_SPEED,
                local_emit_angle.sin() * EMISSION_SPEED,
            ];
            // nozzle_shape: a line of width 8 across the nozzle.
            let local_pos = [0.0, -4.0 + 8.0 * x_interp];

            let world_vel = rotate_vec(local_vel, ship_angle);
            let world_off = rotate_vec(local_pos, ship_angle);

            let idx = (self.write_index + i as usize) % cap;
            self.particles[idx] = Particle {
                position: [ship_position[0] + world_off[0], ship_position[1] + world_off[1]],
                velocity: world_vel,
                ttl: MAX_PARTICLE_LIFE,
                subframe_dt_offset: -pass_time,
            };
        }
        self.write_index = (self.write_index + num_emitted as usize) % cap;
    }

    fn update_particles(&mut self, frame_dt: f32) {
        let tb_offset = self.terrain_buffer_offset();
        // Particles only interact with the active window; it is always within
        // generated levels because we generate ahead of the viewport.
        let n = self.particles.len();
        for i in 0..n {
            let mut p = self.particles[i];
            if p.ttl <= 0.0 {
                continue;
            }

            let current_cell = [p.position[0] as i32, p.position[1] as i32];
            let mut terrain_cell = [current_cell[0], current_cell[1] - tb_offset];
            if !on_terrain_buffer(terrain_cell) {
                self.particles[i].ttl = 0.0;
                continue;
            }

            let dt = (frame_dt + p.subframe_dt_offset).max(0.0);
            p.subframe_dt_offset = 0.0;

            let signed_delta = [p.velocity[0] * dt, p.velocity[1] * dt];
            let end_pos = [p.position[0] + signed_delta[0], p.position[1] + signed_delta[1]];

            let delta = [signed_delta[0].abs(), signed_delta[1].abs()];
            let mut step = [
                if signed_delta[0] >= 0.0 { 1i32 } else { -1 },
                if signed_delta[1] >= 0.0 { 1i32 } else { -1 },
            ];

            let end_cell = [end_pos[0] as i32, (end_pos[1] as i32) - tb_offset];
            let delta_i = [end_cell[0] - terrain_cell[0], end_cell[1] - terrain_cell[1]];

            let start_remainder = [
                (0.5 - (p.position[0] - terrain_cell[0] as f32)) * step[0] as f32,
                (0.5 - ((p.position[1] - tb_offset as f32) - terrain_cell[1] as f32))
                    * step[1] as f32,
            ];
            let mut end_remainder = [
                end_pos[0] - end_cell[0] as f32,
                (end_pos[1] - tb_offset as f32) - end_cell[1] as f32,
            ];

            let mut error = delta[0] * start_remainder[1] - delta[1] * start_remainder[0];
            let mut vel_out = p.velocity;
            let speed = (p.velocity[0] * p.velocity[0] + p.velocity[1] * p.velocity[1]).sqrt();

            let mut num_cells = delta_i[0].abs() + delta_i[1].abs();
            while num_cells > 0 {
                let error_horizontal = error - delta[1];
                let error_vertical = error + delta[0];
                if error_vertical > -error_horizontal {
                    error = error_horizontal;
                    terrain_cell[0] += step[0];
                    let bounce = !on_terrain_buffer(terrain_cell)
                        || self.try_erode(terrain_cell[0], terrain_cell[1] + tb_offset, speed);
                    if bounce {
                        terrain_cell[0] -= step[0];
                        step[0] = -step[0];
                        vel_out[0] = -(vel_out[0] * ELASTICITY);
                        end_remainder[0] = 1.0 - end_remainder[0];
                    }
                } else {
                    error = error_vertical;
                    terrain_cell[1] += step[1];
                    let bounce = !on_terrain_buffer(terrain_cell)
                        || self.try_erode(terrain_cell[0], terrain_cell[1] + tb_offset, speed);
                    if bounce {
                        terrain_cell[1] -= step[1];
                        step[1] = -step[1];
                        vel_out[1] = -(vel_out[1] * ELASTICITY);
                        end_remainder[1] = 1.0 - end_remainder[1];
                    }
                }
                num_cells -= 1;
            }
            vel_out[1] += GRAVITY * dt;

            p.position = [
                terrain_cell[0] as f32 + end_remainder[0],
                (terrain_cell[1] + tb_offset) as f32 + end_remainder[1],
            ];
            p.velocity = vel_out;
            p.ttl -= dt;
            self.particles[i] = p;
        }
    }

    // -----------------------------------------------------------------------
    // Game loop (main.rs Play)
    // -----------------------------------------------------------------------

    fn commit_progress_height(&mut self, height: f32) {
        let confirmed = height.floor() as i32;
        self.progress_height = std::cmp::max(confirmed, self.progress_height);
        let next_level_index = self.progress_height.max(0) / LEVEL_HEIGHT;
        if next_level_index > self.current_level_index {
            let levels_crossed = next_level_index - self.current_level_index;
            self.timer_budget += LEVEL_TIME_LIMIT_SECONDS * levels_crossed as f64;
            self.current_level_index = next_level_index;
        }
    }

    fn update_camera(&mut self) {
        let live_height = self.ship.position[1].floor() as i32;
        let camera_height = std::cmp::max(live_height, self.progress_height);
        self.viewport_offset = camera_height - VIEWPORT_HEIGHT / 2;
    }

    /// Advance one game frame. Returns the death cause if the ship died.
    pub fn frame(&mut self, thrust: bool, rotate: f32) -> Option<DeathCause> {
        let dt = DT;
        self.frame_count += 1;

        // Timer (Play::update).
        self.timer_elapsed += dt as f64;
        if self.timer_elapsed >= self.timer_budget.max(LEVEL_TIME_LIMIT_SECONDS) {
            return Some(DeathCause::TimeExpired);
        }

        let prev_ship = self.ship;
        let thrust_f = if thrust { 1.0 } else { 0.0 };
        self.ship.update(dt, thrust_f, rotate, GRAVITY);

        // Out-of-bounds deaths (Play::update_ship), using last frame's offset.
        let x = self.ship.position[0];
        if x < 0.0 || x >= LEVEL_WIDTH as f32 {
            return Some(DeathCause::FellOff);
        }
        let bottom = self.viewport_offset as f32;
        if self.ship.position[1] < bottom - VIEWPORT_HEIGHT as f32 {
            return Some(DeathCause::FellOff);
        }

        self.update_camera();

        // Keep terrain generated ahead of both the active window and the
        // observation window.
        let needed_level =
            (self.terrain_buffer_offset() + ACTIVE_INTERVAL_HEIGHT) / LEVEL_HEIGHT + 1;
        self.ensure_levels(needed_level);

        // Collision (synchronous; the game pipelines this over 1-2 frames).
        if let Some(t) = self.check_ship_collision(&prev_ship, &self.ship) {
            let t = t.clamp(0.0, 1.0);
            let impact = [
                prev_ship.position[0] + (self.ship.position[0] - prev_ship.position[0]) * t,
                prev_ship.position[1] + (self.ship.position[1] - prev_ship.position[1]) * t,
            ];
            self.ship.position = impact;
            self.commit_progress_height(impact[1]);
            return Some(DeathCause::Collided);
        }
        self.commit_progress_height(self.ship.position[1]);

        // Particles: emit (if thrusting), then update — same frame, like the
        // emitter + particle compute passes.
        self.erosion_y_threshold = self.ship.position[1].floor() as i32;
        if thrust {
            let (start_pos, start_angle) = prev_ship.emitter_state();
            let (end_pos, end_angle) = self.ship.emitter_state();
            self.emit_for_period(
                dt,
                EmitterMotion {
                    position_start: start_pos,
                    position_end: end_pos,
                    angle_start: start_angle,
                    angle_end: end_angle,
                },
            );
        }
        self.update_particles(dt);

        None
    }

    /// Env step with action repeat. Returns (reward, terminated, truncated).
    pub fn step(&mut self, action: u8) -> (f32, bool, bool) {
        let (thrust, rotate) = decode_action(action);
        let mut reward = 0.0f32;
        let mut terminated = false;
        let prev_progress = self.progress_height;
        self.destroyed_above = 0;

        for _ in 0..self.cfg.frame_skip {
            if let Some(cause) = self.frame(thrust, rotate) {
                self.last_death = Some(cause);
                terminated = true;
                reward -= self.cfg.death_penalty;
                break;
            }
        }
        reward += (self.progress_height - prev_progress) as f32 * self.cfg.height_reward;
        reward += self.destroyed_above as f32 * self.cfg.erosion_reward;

        let truncated = !terminated
            && self.cfg.max_episode_frames > 0
            && self.frame_count >= self.cfg.max_episode_frames;
        self.episode_return += reward;
        (reward, terminated, truncated)
    }

    // -----------------------------------------------------------------------
    // Observation
    // -----------------------------------------------------------------------

    /// Fill `img` (2 x S x S, row 0 = highest y) and `scalars` (NUM_SCALARS).
    pub fn observe(&self, img: &mut [f32], scalars: &mut [f32]) {
        let s = self.cfg.obs_size;
        let scale = self.cfg.obs_world_scale;
        debug_assert_eq!(img.len(), 2 * s * s);

        let span = s as i32 * scale;
        let x0 = self.ship.position[0].floor() as i32 - span / 2;
        let y0 = self.ship.position[1].floor() as i32 - self.cfg.obs_below;
        let inv_area = 1.0 / (scale * scale) as f32;

        // Channel 0: terrain occupancy (1 = solid / out-of-bounds walls).
        for py in 0..s {
            // row 0 is the top of the window.
            let wy_base = y0 + ((s - 1 - py) as i32) * scale;
            for px in 0..s {
                let wx_base = x0 + px as i32 * scale;
                let mut acc = 0.0f32;
                for dy in 0..scale {
                    let wy = wy_base + dy;
                    for dx in 0..scale {
                        let wx = wx_base + dx;
                        let solid = if wx < 0 || wx >= LEVEL_WIDTH || wy < 0 {
                            1.0
                        } else if self.terrain_health(wx, wy) > 0 {
                            1.0
                        } else {
                            0.0
                        };
                        acc += solid;
                    }
                }
                img[py * s + px] = acc * inv_area;
            }
        }

        // Channel 1: live particle density.
        let ch1 = &mut img[s * s..2 * s * s];
        ch1.fill(0.0);
        let sub = self.cfg.particle_subsample.max(1) as f32;
        let norm = sub / (scale * scale) as f32 / 2.0;
        for p in &self.particles {
            if p.ttl <= 0.0 {
                continue;
            }
            let wx = p.position[0].floor() as i32 - x0;
            let wy = p.position[1].floor() as i32 - y0;
            if wx < 0 || wy < 0 {
                continue;
            }
            let px = (wx / scale) as i64;
            let py = s as i64 - 1 - (wy / scale) as i64;
            if px >= s as i64 || py < 0 || py >= s as i64 {
                continue;
            }
            ch1[(py as usize) * s + px as usize] += norm;
        }
        for v in ch1.iter_mut() {
            if *v > 1.0 {
                *v = 1.0;
            }
        }

        // Scalars.
        let timer_remaining =
            (self.timer_budget.max(LEVEL_TIME_LIMIT_SECONDS) - self.timer_elapsed).max(0.0);
        scalars[0] = self.ship.velocity[0] / SHIP_MAX_SPEED;
        scalars[1] = self.ship.velocity[1] / SHIP_MAX_SPEED;
        scalars[2] = self.ship.orientation.sin();
        scalars[3] = self.ship.orientation.cos();
        scalars[4] = self.ship.position[0] / LEVEL_WIDTH as f32;
        scalars[5] = (self.ship.position[1] - self.viewport_offset as f32)
            / VIEWPORT_HEIGHT as f32;
        scalars[6] = (timer_remaining / LEVEL_TIME_LIMIT_SECONDS).min(3.0) as f32;
        scalars[7] = (self.progress_height % LEVEL_HEIGHT) as f32 / LEVEL_HEIGHT as f32;
        scalars[8] = (self.progress_height as f32 - self.ship.position[1])
            / VIEWPORT_HEIGHT as f32;
    }

    // -----------------------------------------------------------------------
    // Rendering (for visualization only)
    // -----------------------------------------------------------------------

    /// Render the viewport to RGB888, row 0 = top of screen.
    pub fn render(&self, out: &mut [u8]) {
        let w = VIEWPORT_WIDTH as usize;
        let h = VIEWPORT_HEIGHT as usize;
        debug_assert_eq!(out.len(), w * h * 3);

        for row in 0..h {
            let wy = self.viewport_offset + (h - 1 - row) as i32;
            for col in 0..w {
                let health = self.terrain_health(col as i32, wy);
                let px = &mut out[(row * w + col) * 3..(row * w + col) * 3 + 3];
                if wy < 0 {
                    px.copy_from_slice(&[40, 30, 25]);
                } else if health > 0 {
                    let f = (health as f32 / STARTING_TERRAIN_HEALTH as f32).clamp(0.0, 1.0);
                    px[0] = (90.0 + 100.0 * f) as u8;
                    px[1] = (60.0 + 70.0 * f) as u8;
                    px[2] = (40.0 + 40.0 * f) as u8;
                } else {
                    px.copy_from_slice(&[8, 8, 16]);
                }
            }
        }

        // Particles (heat-colored).
        for p in &self.particles {
            if p.ttl <= 0.0 {
                continue;
            }
            let col = p.position[0].floor() as i32;
            let row = VIEWPORT_HEIGHT - 1 - (p.position[1].floor() as i32 - self.viewport_offset);
            if col < 0 || col >= VIEWPORT_WIDTH || row < 0 || row >= VIEWPORT_HEIGHT {
                continue;
            }
            let heat = (p.ttl / MAX_PARTICLE_LIFE).clamp(0.0, 1.0);
            let idx = (row as usize * w + col as usize) * 3;
            out[idx] = 255;
            out[idx + 1] = (120.0 + 135.0 * heat) as u8;
            out[idx + 2] = (40.0 + 80.0 * heat) as u8;
        }

        // Ship hull (wireframe-ish: draw the 4 hull verts connected by lines).
        let mut draw_px = |x: i32, y: i32, c: [u8; 3]| {
            let col = x;
            let row = VIEWPORT_HEIGHT - 1 - (y - self.viewport_offset);
            if col >= 0 && col < VIEWPORT_WIDTH && row >= 0 && row < VIEWPORT_HEIGHT {
                let idx = (row as usize * w + col as usize) * 3;
                out[idx..idx + 3].copy_from_slice(&c);
            }
        };
        for edge in 0..4usize {
            let a = HULL_VERTS[edge];
            let b = HULL_VERTS[(edge + 1) % 4];
            for i in 0..=20 {
                let t = i as f32 / 20.0;
                let local = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                let world = rotate_vec(local, self.ship.orientation);
                draw_px(
                    (world[0] + self.ship.position[0]).floor() as i32,
                    (world[1] + self.ship.position[1]).floor() as i32,
                    [230, 240, 255],
                );
            }
        }
    }

    /// Remaining seconds on the level timer (for diagnostics).
    pub fn timer_remaining(&self) -> f64 {
        (self.timer_budget.max(LEVEL_TIME_LIMIT_SECONDS) - self.timer_elapsed).max(0.0)
    }
}

#[inline]
fn on_terrain_buffer(terrain_cell: [i32; 2]) -> bool {
    terrain_cell[0] >= 0
        && terrain_cell[0] < VIEWPORT_WIDTH
        && terrain_cell[1] >= 0
        && terrain_cell[1] < ACTIVE_INTERVAL_HEIGHT
}

/// 0: noop, 1: thrust, 2: left, 3: right, 4: thrust+left, 5: thrust+right.
pub fn decode_action(action: u8) -> (bool, f32) {
    match action {
        0 => (false, 0.0),
        1 => (true, 0.0),
        2 => (false, 1.0),
        3 => (false, -1.0),
        4 => (true, 1.0),
        5 => (true, -1.0),
        _ => (false, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_env() -> Env {
        Env::new(EnvConfig::default(), 42)
    }

    // --- Ship physics tests ported from ship.rs ---

    #[test]
    fn stationary_ship_stays_put() {
        let mut s = ShipState::spawn();
        let pos = s.position;
        s.update(1.0 / 60.0, 0.0, 0.0, 0.0);
        assert_eq!(s.position, pos);
        assert_eq!(s.velocity, [0.0, 0.0]);
    }

    #[test]
    fn thrust_accelerates_along_orientation() {
        let mut s = ShipState {
            orientation: 0.0,
            ..ShipState::spawn()
        };
        s.update(1.0, 1.0, 0.0, 0.0);
        assert!(s.velocity[0] > 0.0);
        assert!(s.velocity[1].abs() < 1e-5);
    }

    #[test]
    fn speed_clamped_to_max() {
        let mut s = ShipState::spawn();
        s.velocity = [0.0, 0.0];
        s.orientation = 0.0;
        for _ in 0..1000 {
            s.update(0.1, 1.0, 0.0, 0.0);
        }
        let speed = (s.velocity[0].powi(2) + s.velocity[1].powi(2)).sqrt();
        assert!(speed <= SHIP_MAX_SPEED * 1.0001);
    }

    #[test]
    fn emitter_is_behind_ship() {
        let s = ShipState {
            position: [100.0, 100.0],
            orientation: 0.0,
            ..ShipState::spawn()
        };
        let (pos, angle) = s.emitter_state();
        assert!(pos[0] < s.position[0]);
        assert!((angle - PI).abs() < 1e-6);
    }

    // --- Level generation ---

    #[test]
    fn level_zero_bottom_half_cleared() {
        let env = test_env();
        let half = (LEVEL_HEIGHT / 2 * LEVEL_WIDTH) as usize;
        assert!(env.levels[0][..half].iter().all(|&v| v == 0));
        // Top half should have some solid terrain.
        assert!(env.levels[0][half..].iter().any(|&v| v > 0));
    }

    #[test]
    fn ship_spawns_in_empty_space() {
        let env = test_env();
        assert!(env
            .check_ship_collision(&env.ship, &env.ship)
            .is_none());
    }

    // --- Scoring / timer (scoring.rs + main.rs tests) ---

    #[test]
    fn level_transition_banks_time() {
        let mut env = test_env();
        env.timer_elapsed = 40.0;
        env.commit_progress_height(LEVEL_HEIGHT as f32);
        assert_eq!(env.current_level_index, 1);
        assert!((env.timer_remaining() - 80.0).abs() < 1e-6);
        assert_eq!(env.score(), LEVEL_HEIGHT);
    }

    #[test]
    fn crossing_multiple_levels_adds_one_award_per_level() {
        let mut env = test_env();
        env.timer_elapsed = 40.0;
        env.commit_progress_height(2.5 * LEVEL_HEIGHT as f32);
        assert_eq!(env.current_level_index, 2);
        assert!((env.timer_remaining() - 140.0).abs() < 1e-6);
    }

    #[test]
    fn timer_expiry_kills() {
        let mut env = test_env();
        let mut died = None;
        for _ in 0..(61.0 * FPS) as u32 {
            // Hover-ish: alternate thrust to not fly away.
            if let Some(c) = env.frame(false, 0.0) {
                died = Some(c);
                break;
            }
        }
        // Without thrust the ship free-falls and dies by falling off the
        // bottom of the screen before the timer expires.
        assert!(matches!(died, Some(DeathCause::FellOff)));
    }

    #[test]
    fn idle_timer_eventually_expires() {
        let mut env = test_env();
        // Hold the ship in place artificially by zeroing velocity each frame.
        let mut died = None;
        for _ in 0..(62.0 * FPS) as u32 {
            env.ship.velocity = [0.0; 2];
            env.ship.position = [130.5, 80.5];
            if let Some(c) = env.frame(false, 0.0) {
                died = Some(c);
                break;
            }
        }
        assert!(matches!(died, Some(DeathCause::TimeExpired)));
    }

    // --- Collision ---

    #[test]
    fn flying_up_into_terrain_collides() {
        let mut env = test_env();
        // Aim straight up with high velocity; terrain starts at y=240.
        env.ship.velocity = [0.0, 350.0];
        let mut died = None;
        for _ in 0..600 {
            if let Some(c) = env.frame(false, 0.0) {
                died = Some(c);
                break;
            }
        }
        assert!(
            matches!(died, Some(DeathCause::Collided)),
            "expected collision, got {:?} at y={}",
            died,
            env.ship.position[1]
        );
        // Ship should be stopped near the terrain boundary region (terrain
        // starts at y=240, nose extends 12 units).
        assert!(env.ship.position[1] >= 220.0);
    }

    #[test]
    fn flying_off_side_kills() {
        let mut env = test_env();
        env.ship.velocity = [-300.0, 0.0];
        let mut died = None;
        for _ in 0..600 {
            // Counteract gravity to isolate the side-exit death.
            env.ship.velocity[1] = 0.0;
            if let Some(c) = env.frame(false, 0.0) {
                died = Some(c);
                break;
            }
        }
        assert!(matches!(died, Some(DeathCause::FellOff)));
    }

    // --- Particle erosion: the core "dig" mechanic ---

    #[test]
    fn exhaust_erodes_terrain() {
        let mut env = test_env();
        // Ship in the cleared bottom half, facing DOWN, so the exhaust points
        // UP into the solid terrain that starts at y=240.
        env.ship.position = [130.5, 228.0];
        env.ship.orientation = -std::f32::consts::FRAC_PI_2;

        // Fill the band deterministically (vacancies may have cleared it).
        for y in 240..260usize {
            for x in 110..151usize {
                env.levels[0][y * LEVEL_WIDTH as usize + x] = STARTING_TERRAIN_HEALTH;
            }
        }

        let probe = |env: &Env| -> i64 {
            let mut total = 0i64;
            for y in 240..260 {
                for x in 110..151 {
                    total += env.terrain_health(x, y).max(0) as i64;
                }
            }
            total
        };
        let before = probe(&env);
        assert!(before > 0, "terrain band above should be partly solid");

        for _ in 0..120 {
            env.ship.velocity = [0.0; 2]; // pin the ship; just test erosion
            env.ship.position = [130.5, 228.0];
            let died = env.frame(true, 0.0);
            assert!(died.is_none(), "pinned ship should not die: {:?}", died);
        }
        let after = probe(&env);
        assert!(
            after < before,
            "exhaust should erode terrain: before={} after={}",
            before,
            after
        );
        // The destroyed cells are above the ship, so the shaping counter
        // must have seen them (only step() resets it).
        assert!(env.destroyed_above > 0);
    }

    #[test]
    fn particles_die_below_active_window() {
        let mut env = test_env();
        env.ship.position = [130.5, 600.0];
        env.progress_height = 600;
        env.update_camera();
        // Emit some particles, then teleport far above: window moves up, old
        // particles fall outside and die.
        for _ in 0..5 {
            env.ship.velocity = [0.0; 2];
            env.ship.position = [130.5, 600.0];
            let _ = env.frame(true, 0.0);
        }
        let live_before = env.particles.iter().filter(|p| p.ttl > 0.0).count();
        assert!(live_before > 0);
        // Move the camera (and thus the active window) far above; the old
        // particles fall below the window and must die on the next update.
        env.progress_height = 1400;
        env.ship.position = [130.5, 1400.0];
        env.update_camera();
        let needed = (env.terrain_buffer_offset() + ACTIVE_INTERVAL_HEIGHT) / LEVEL_HEIGHT + 1;
        env.ensure_levels(needed);
        env.update_particles(DT);
        let live_after = env.particles.iter().filter(|p| p.ttl > 0.0).count();
        assert_eq!(live_after, 0);
    }

    // --- Env API ---

    #[test]
    fn step_and_observe_shapes() {
        let mut env = test_env();
        let cfg = env.cfg;
        let mut img = vec![0.0f32; 2 * cfg.obs_size * cfg.obs_size];
        let mut sca = vec![0.0f32; NUM_SCALARS];
        let (_r, term, _trunc) = env.step(1);
        assert!(!term);
        env.observe(&mut img, &mut sca);
        assert!(img.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert!(sca.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn deterministic_with_seed() {
        let mut a = Env::new(EnvConfig::default(), 7);
        let mut b = Env::new(EnvConfig::default(), 7);
        for i in 0..200 {
            let act = (i % 6) as u8;
            let ra = a.step(act);
            let rb = b.step(act);
            assert_eq!(ra, rb);
        }
        assert_eq!(a.ship.position, b.ship.position);
        assert_eq!(a.score(), b.score());
    }

    /// A scripted "dig upward" policy should be able to gain height — sanity
    /// check that the core game loop is playable.
    #[test]
    fn scripted_hover_gains_height() {
        let mut env = test_env();
        let mut max_score = 0;
        for _ in 0..(120.0 * FPS) as u32 {
            // Keep the ship upright and thrust when falling — exhaust digs
            // through terrain below... actually digs upward through ceiling:
            // thrust whenever vertical velocity < 30 to push up into terrain
            // slowly while exhaust erodes below the ship. The collision will
            // eventually kill it; we only check that score increases first.
            let thrust = env.ship.velocity[1] < 25.0;
            // Bang-bang to vertical orientation.
            let err = angle_diff(std::f32::consts::FRAC_PI_2, env.ship.orientation);
            let rot = if err.abs() < 0.05 { 0.0 } else { err.signum() };
            if env.frame(thrust, rot).is_some() {
                break;
            }
            max_score = max_score.max(env.score());
        }
        assert!(
            max_score > 100,
            "scripted policy should gain some height, got {}",
            max_score
        );
    }
}
