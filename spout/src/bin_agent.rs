//! In-process RL agent for the live windowed game (binary-only module).
//!
//! Spawns the policy as a subprocess and talks to it over stdio: each decision
//! the game copies its live terrain + particle GPU buffers back to the CPU,
//! builds the exact training observation (via `spout::agent_io`), sends it, and
//! receives a discrete action that `main.rs` injects into `InputState`.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use spout::agent_io::{decode_action, NUM_SCALARS, OBS_SIZE};

pub struct Agent {
    #[allow(dead_code)]
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,

    terrain_rb: wgpu::Buffer,
    particles_rb: wgpu::Buffer,
    terrain_bytes: u64,
    particles_bytes: u64,

    pub terrain_rows: i32,
    pub terrain_data: Vec<i32>,
    pub particle_data: Vec<f32>,
    pub img: Vec<f32>,
    pub sca: Vec<f32>,

    /// Action currently held (injected every frame until the next decision).
    pub thrust: f32,
    pub rotate: f32,
    /// Rendered-frame counter (diagnostics only).
    pub frame: u32,
    /// Game-time accumulator: a decision is made every `FRAME_SKIP / 60` s of
    /// game time, so the policy keeps its trained 15 Hz cadence regardless of
    /// the (uncapped) render frame rate.
    pub accum: f32,
    /// Frames spent lingering on the game-over screen before auto-restart.
    pub gameover_linger: u32,
    pub episodes: u32,
}

impl Agent {
    pub fn new(
        device: &wgpu::Device,
        terrain_bytes: u64,
        particles_bytes: u64,
        terrain_rows: i32,
        cmd: &str,
    ) -> Self {
        let parts: Vec<&str> = cmd.split_whitespace().collect();
        assert!(!parts.is_empty(), "SPOUT_AGENT command is empty");
        let mut child = Command::new(parts[0])
            .args(&parts[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("failed to spawn policy subprocess");
        let stdin = child.stdin.take().expect("child stdin");
        let stdout = child.stdout.take().expect("child stdout");

        let mk = |size: u64, label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        Agent {
            child,
            stdin,
            stdout,
            terrain_rb: mk(terrain_bytes, "agent terrain readback"),
            particles_rb: mk(particles_bytes, "agent particle readback"),
            terrain_bytes,
            particles_bytes,
            terrain_rows,
            terrain_data: vec![0; (terrain_bytes / 4) as usize],
            particle_data: vec![0.0; (particles_bytes / 4) as usize],
            img: vec![0.0; 2 * OBS_SIZE * OBS_SIZE],
            sca: vec![0.0; NUM_SCALARS],
            thrust: 0.0,
            rotate: 0.0,
            frame: 0,
            accum: 0.0,
            gameover_linger: 0,
            episodes: 0,
        }
    }

    /// Copy the live terrain + particle buffers to CPU (blocking).
    pub fn read_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain_src: &wgpu::Buffer,
        particle_src: &wgpu::Buffer,
    ) {
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(terrain_src, 0, &self.terrain_rb, 0, self.terrain_bytes);
        enc.copy_buffer_to_buffer(particle_src, 0, &self.particles_rb, 0, self.particles_bytes);
        queue.submit(Some(enc.finish()));

        self.terrain_rb
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        self.particles_rb
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        {
            let d = self.terrain_rb.slice(..).get_mapped_range();
            self.terrain_data.copy_from_slice(bytemuck::cast_slice(&d));
        }
        self.terrain_rb.unmap();
        {
            let d = self.particles_rb.slice(..).get_mapped_range();
            self.particle_data.copy_from_slice(bytemuck::cast_slice(&d));
        }
        self.particles_rb.unmap();
    }

    /// Send the current observation, read back one action byte, update the held
    /// `(thrust, rotate)`. On pipe failure the ship coasts (action 0).
    pub fn decide(&mut self) {
        let img_bytes: &[u8] = bytemuck::cast_slice(&self.img);
        let sca_bytes: &[u8] = bytemuck::cast_slice(&self.sca);
        let ok = self
            .stdin
            .write_all(img_bytes)
            .and_then(|_| self.stdin.write_all(sca_bytes))
            .and_then(|_| self.stdin.flush())
            .is_ok();
        let mut a = [0u8; 1];
        if !ok || self.stdout.read_exact(&mut a).is_err() {
            a[0] = 0;
        }
        let (t, r) = decode_action(a[0]);
        self.thrust = t;
        self.rotate = r;
    }
}
