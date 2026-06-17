//! Headless lockstep harness: runs the REAL Spout game (its GPU particle sim,
//! terrain compositor, collision shader, and renderers) at a fixed 1/60 s
//! timestep, exchanging observations/actions with a Python policy over stdio.
//!
//! Protocol (little-endian, binary, over stdout):
//!   'F' + u8[261*160*3]            rendered RGB frame (every game frame)
//!   'O' + f32[2*84*84] + f32[9]    observation (every 4th frame) -> expects
//!                                  1 action byte on stdin in response
//!   'E' + i32 score + u32 frames + u8 cause   episode end, then exit
//!
//! Logs go to stderr.

use std::io::{Read, Write};

use spout::collision::CollisionDetector;
use spout::game_params::GameParams;
use spout::level_manager::LevelManager;
use spout::particles::{EmitterMotion, ParticleSystem};
use spout::ship::{ShipRenderer, ShipState};

const DT: f32 = 1.0 / 60.0;
const FRAME_SKIP: u32 = 4;
const OBS_SIZE: usize = 84;
const OBS_SCALE: i32 = 2;
const OBS_BELOW: i32 = 48;
const NUM_SCALARS: usize = 9;
const MAX_PARTICLES: usize = 50_000;

fn create_device() -> (wgpu::Device, wgpu::Queue) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .expect("no GPU adapter");
        eprintln!("harness adapter: {:?}", adapter.get_info().name);
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("device request failed")
    })
}

struct Readback {
    buffer: wgpu::Buffer,
    size: u64,
}

impl Readback {
    fn new(device: &wgpu::Device, size: u64, label: &str) -> Self {
        Readback {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            size,
        }
    }

    /// Read the mapped contents (call after device poll with mapping queued).
    fn read(&self, out: &mut Vec<u8>) {
        let slice = self.buffer.slice(..);
        let data = slice.get_mapped_range();
        out.clear();
        out.extend_from_slice(&data);
        drop(data);
        self.buffer.unmap();
    }

    fn map_async(&self) {
        self.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
    }
}

/// CPU-side play state, mirroring main.rs `Play`.
struct Play {
    ship: ShipState,
    prev_ship: ShipState,
    viewport_offset: i32,
    progress_height: i32,
    current_level_index: i32,
    timer_elapsed: f64,
    timer_budget: f64,
}

impl Play {
    fn new(params: &GameParams) -> Self {
        let ship = ShipState::init(
            &params.ship_params,
            [
                (params.viewport_width / 2) as f32 + 0.5,
                (params.viewport_height / 2) as f32 + 0.5,
            ],
        );
        let limit = params.level_params.level_time_limit_seconds as f64;
        Play {
            ship,
            prev_ship: ship,
            viewport_offset: 0,
            progress_height: 0,
            current_level_index: 0,
            timer_elapsed: 0.0,
            timer_budget: limit,
        }
    }

    fn commit_progress(&mut self, params: &GameParams, height: f32) {
        let confirmed = height.floor() as i32;
        self.progress_height = self.progress_height.max(confirmed);
        let next_level = self.progress_height.max(0) / params.level_height as i32;
        if next_level > self.current_level_index {
            let crossed = (next_level - self.current_level_index) as f64;
            self.timer_budget += params.level_params.level_time_limit_seconds as f64 * crossed;
            self.current_level_index = next_level;
        }
    }

    fn update_camera(&mut self, params: &GameParams) {
        let live = self.ship.position[1].floor() as i32;
        self.viewport_offset = live.max(self.progress_height) - (params.viewport_height / 2) as i32;
    }
}

fn decode_action(a: u8) -> (f32, f32) {
    match a {
        1 => (1.0, 0.0),
        2 => (0.0, 1.0),
        3 => (0.0, -1.0),
        4 => (1.0, 1.0),
        5 => (1.0, -1.0),
        _ => (0.0, 0.0),
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Build an observation from the harness `Play` state via the shared library
/// builder (single source of truth with the live-play agent mode).
fn build_observation(
    terrain: &[i32],
    terrain_offset: i32,
    terrain_rows: i32,
    particles: &[f32],
    play: &Play,
    params: &GameParams,
    img: &mut [f32],
    sca: &mut [f32],
) {
    let limit = params.level_params.level_time_limit_seconds as f64;
    let timer_remaining = (play.timer_budget.max(limit) - play.timer_elapsed).max(0.0) as f32;
    let view = spout::agent_io::PlayView {
        ship_pos: play.ship.position,
        ship_vel: play.ship.velocity,
        ship_orientation: play.ship.orientation,
        viewport_offset: play.viewport_offset,
        progress_height: play.progress_height,
        timer_remaining,
    };
    spout::agent_io::build_observation(
        terrain,
        terrain_offset,
        terrain_rows,
        particles,
        &view,
        params,
        img,
        sca,
    );
}

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let max_seconds: f64 = args
        .iter()
        .position(|a| a == "--max-seconds")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(420.0);

    let (device, queue) = create_device();
    let params = spout::game_params::get_game_config_from_default_file();
    let w = params.viewport_width;
    let h = params.viewport_height;

    let mut belt = wgpu::util::StagingBelt::new(device.clone(), 1 << 20);
    let mut init_encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let mut level_manager = LevelManager::init(&device, &params, 0, &mut init_encoder, &mut belt);
    let mut particle_system =
        ParticleSystem::new(&device, &params, &mut init_encoder, &level_manager);
    let base_speed = params.particle_system_params.emission_speed;
    particle_system.set_nozzle_speed(base_speed, base_speed);
    let mut collision = CollisionDetector::init(&device);
    let mut ship_renderer = ShipRenderer::init(&device);
    belt.finish();
    queue.submit(Some(init_encoder.finish()));
    belt.recall();

    // Offscreen game-view target (the real game's pre-upscale render).
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("harness game view"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: spout::bloom::GAME_VIEW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Readback buffers. Texture rows must be 256-byte aligned: w*8=2088 -> 2304.
    let padded_bpr = (w * 8).div_ceil(256) * 256;
    let pixels_rb = Readback::new(&device, (padded_bpr * h) as u64, "pixels");
    let terrain_rows = level_manager.active_interval_height as i32;
    let terrain_rb = Readback::new(
        &device,
        (params.level_width * terrain_rows as u32 * 4) as u64,
        "terrain",
    );
    let particles_rb = Readback::new(&device, (MAX_PARTICLES * 24) as u64, "particles");

    let mut play = Play::new(&params);
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::with_capacity(8 << 20, stdout.lock());
    let stdin = std::io::stdin();
    let mut inp = stdin.lock();

    let mut img = vec![0.0f32; 2 * OBS_SIZE * OBS_SIZE];
    let mut sca = vec![0.0f32; NUM_SCALARS];
    let mut raw = Vec::new();
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    let mut action: u8 = 0;
    let mut frame: u32 = 0;
    let max_frames = (max_seconds * 60.0) as u32;
    let mut death_cause: u8;
    let limit = params.level_params.level_time_limit_seconds as f64;

    'game: loop {
        // ---- CPU sim step (mirrors main.rs Play::update) ----
        play.timer_elapsed += DT as f64;
        if play.timer_elapsed >= play.timer_budget.max(limit) {
            death_cause = 2; // time expired
            break 'game;
        }
        if frame >= max_frames {
            death_cause = 3; // truncated
            break 'game;
        }
        let (thrust, rotate) = decode_action(action);
        play.prev_ship = play.ship;
        play.ship.update(
            DT,
            thrust,
            rotate,
            params.particle_system_params.gravity,
        );
        let x = play.ship.position[0];
        if x < 0.0 || x >= params.level_width as f32 {
            death_cause = 1; // fell off
            break 'game;
        }
        if play.ship.position[1] < play.viewport_offset as f32 - h as f32 {
            death_cause = 1;
            break 'game;
        }
        play.update_camera(&params);

        // ---- GPU frame (mirrors main.rs draw_phase, lockstep) ----
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        level_manager.sync_height(
            &device,
            play.viewport_offset,
            &mut encoder,
            &params,
            &mut belt,
        );

        let motion = if thrust > 0.0 {
            let start = play.prev_ship.get_emitter_state();
            let end = play.ship.get_emitter_state();
            Some(EmitterMotion {
                position_start: start.0,
                position_end: end.0,
                velocity_start: play.prev_ship.velocity,
                velocity_end: play.ship.velocity,
                angle_start: start.1,
                angle_end: end.1,
                ..Default::default()
            })
        } else {
            None
        };
        particle_system.update_state(DT, play.viewport_offset, motion);

        level_manager.compose_tiles(&mut encoder);

        // Collision against pre-erosion terrain (matches the training env's
        // ordering; the shipped game pipelines this with one frame of lag).
        let dispatched = collision.dispatch(
            &device,
            &mut encoder,
            &mut belt,
            &play.ship,
            &play.prev_ship,
            level_manager.terrain_buffer(),
            params.level_width,
        );
        assert!(dispatched, "collision dispatch should never be skipped");

        particle_system.run_compute(&level_manager, &mut encoder, &mut belt);

        // Render the gameplay layers into the game view.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.012,
                            b: 0.03,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            drop(rpass);
        }
        level_manager.terrain_renderer.render(&target_view, &mut encoder);
        particle_system.render(&target_view, &mut encoder);
        ship_renderer.render(
            &play.ship,
            &params,
            play.viewport_offset,
            &target_view,
            &mut encoder,
            &mut belt,
        );

        level_manager.decompose_tiles(&mut encoder);

        // Queue readbacks: pixels, terrain, particles.
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pixels_rb.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let terrain_tile = level_manager.terrain_buffer();
        encoder.copy_buffer_to_buffer(
            &terrain_tile.buffer.buffer,
            0,
            &terrain_rb.buffer,
            0,
            terrain_rb.size,
        );
        encoder.copy_buffer_to_buffer(
            &particle_system.particle_buffer().buffer,
            0,
            &particles_rb.buffer,
            0,
            particles_rb.size,
        );

        belt.finish();
        queue.submit(Some(encoder.finish()));
        belt.recall();

        // Synchronous readback of everything.
        collision.start_readback();
        pixels_rb.map_async();
        terrain_rb.map_async();
        particles_rb.map_async();
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll");

        let col = collision
            .poll_result()
            .expect("collision result must be ready after wait");

        let terrain_offset = level_manager.terrain_buffer().shape.start;
        terrain_rb.read(&mut raw);
        let terrain: Vec<i32> = bytemuck::cast_slice(&raw).to_vec();
        particles_rb.read(&mut raw);
        let particle_floats: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

        // Emit the rendered frame.
        pixels_rb.read(&mut raw);
        for row in 0..h as usize {
            let src = &raw[row * padded_bpr as usize..];
            for col_i in 0..w as usize {
                let o = col_i * 8;
                for c in 0..3 {
                    let v = f16_bits_to_f32(u16::from_le_bytes([
                        src[o + c * 2],
                        src[o + c * 2 + 1],
                    ]));
                    rgb[(row * w as usize + col_i) * 3 + c] =
                        (v.clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
        out.write_all(b"F").expect("write");
        out.write_all(&rgb).expect("write");

        // ---- Resolve collision (synchronous, like the training env) ----
        if col.hit {
            let t = col.impact_t.clamp(0.0, 1.0);
            let p = play.prev_ship.position;
            let c = play.ship.position;
            play.ship.position = [p[0] + (c[0] - p[0]) * t, p[1] + (c[1] - p[1]) * t];
            play.commit_progress(&params, play.ship.position[1]);
            death_cause = 0; // collided
            break 'game;
        }
        play.commit_progress(&params, play.ship.position[1]);

        frame += 1;

        // ---- Policy decision every FRAME_SKIP frames ----
        if frame % FRAME_SKIP == 0 {
            build_observation(
                &terrain,
                terrain_offset,
                terrain_rows,
                &particle_floats,
                &play,
                &params,
                &mut img,
                &mut sca,
            );
            out.write_all(b"O").expect("write");
            out.write_all(bytemuck::cast_slice(&img)).expect("write");
            out.write_all(bytemuck::cast_slice(&sca)).expect("write");
            out.flush().expect("flush");
            let mut a = [0u8; 1];
            inp.read_exact(&mut a).expect("read action");
            action = a[0];
        }
    }

    out.write_all(b"E").expect("write");
    out.write_all(&play.progress_height.to_le_bytes()).expect("write");
    out.write_all(&frame.to_le_bytes()).expect("write");
    out.write_all(&[death_cause]).expect("write");
    out.flush().expect("flush");
    eprintln!(
        "episode over: score={} frames={} cause={} level={}",
        play.progress_height,
        frame,
        death_cause,
        play.current_level_index + 1
    );
}
