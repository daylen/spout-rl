//! Python bindings: vectorized Spout environment for RL training.

pub mod sim;

use numpy::ndarray::{Array1, Array2, Array4};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

use sim::{Env, EnvConfig, NUM_SCALARS};

#[pyclass]
struct SpoutVecEnv {
    envs: Vec<Env>,
    cfg: EnvConfig,
}

type StepResult = (
    Py<PyAny>, // img obs (N, 2, S, S) f32
    Py<PyAny>, // scalar obs (N, K) f32
    Py<PyAny>, // reward (N,) f32
    Py<PyAny>, // terminated (N,) bool
    Py<PyAny>, // truncated (N,) bool
    Py<PyAny>, // episode_return (N,) f32 (valid where done)
    Py<PyAny>, // episode_length (N,) f32 (frames, valid where done)
    Py<PyAny>, // episode_score (N,) f32 (valid where done)
);

impl SpoutVecEnv {
    fn observe_all(&self, py: Python<'_>) -> (Py<PyAny>, Py<PyAny>) {
        let n = self.envs.len();
        let s = self.cfg.obs_size;
        let mut img = Array4::<f32>::zeros((n, 2, s, s));
        let mut sca = Array2::<f32>::zeros((n, NUM_SCALARS));
        {
            let img_slice = img.as_slice_mut().expect("contiguous");
            let sca_slice = sca.as_slice_mut().expect("contiguous");
            let img_chunks: Vec<&mut [f32]> = img_slice.chunks_mut(2 * s * s).collect();
            let sca_chunks: Vec<&mut [f32]> = sca_slice.chunks_mut(NUM_SCALARS).collect();
            self.envs
                .par_iter()
                .zip(img_chunks)
                .zip(sca_chunks)
                .for_each(|((env, img_c), sca_c)| {
                    env.observe(img_c, sca_c);
                });
        }
        (
            img.into_pyarray_bound(py).into_any().unbind(),
            sca.into_pyarray_bound(py).into_any().unbind(),
        )
    }
}

#[pymethods]
impl SpoutVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=0, frame_skip=4, particle_subsample=4, max_episode_frames=0, obs_size=84, obs_world_scale=2, obs_below=48, height_reward=0.01, death_penalty=3.0, erosion_reward=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        seed: u64,
        frame_skip: u32,
        particle_subsample: u32,
        max_episode_frames: u32,
        obs_size: usize,
        obs_world_scale: i32,
        obs_below: i32,
        height_reward: f32,
        death_penalty: f32,
        erosion_reward: f32,
    ) -> Self {
        let cfg = EnvConfig {
            particle_subsample,
            frame_skip,
            max_episode_frames,
            obs_size,
            obs_world_scale,
            obs_below,
            height_reward,
            death_penalty,
            erosion_reward,
        };
        let envs: Vec<Env> = (0..num_envs)
            .into_par_iter()
            .map(|i| Env::new(cfg, seed.wrapping_add(i as u64).wrapping_mul(2654435761)))
            .collect();
        SpoutVecEnv { envs, cfg }
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn num_actions(&self) -> usize {
        sim::NUM_ACTIONS
    }

    #[getter]
    fn num_scalars(&self) -> usize {
        NUM_SCALARS
    }

    #[getter]
    fn obs_size(&self) -> usize {
        self.cfg.obs_size
    }

    fn reset(&mut self, py: Python<'_>) -> (Py<PyAny>, Py<PyAny>) {
        py.allow_threads(|| {
            self.envs.par_iter_mut().for_each(|e| e.reset());
        });
        self.observe_all(py)
    }

    /// Step all envs. Done envs auto-reset; their obs is the fresh episode's
    /// first obs, and episode stats are reported in the trailing arrays.
    fn step(&mut self, py: Python<'_>, actions: PyReadonlyArray1<u8>) -> PyResult<StepResult> {
        let actions = actions.as_slice()?.to_vec();
        if actions.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "actions length != num_envs",
            ));
        }

        let n = self.envs.len();
        let mut rewards = Array1::<f32>::zeros(n);
        let mut terminated = vec![false; n];
        let mut truncated = vec![false; n];
        let mut ep_ret = Array1::<f32>::zeros(n);
        let mut ep_len = Array1::<f32>::zeros(n);
        let mut ep_score = Array1::<f32>::zeros(n);

        py.allow_threads(|| {
            let rew = rewards.as_slice_mut().expect("contiguous");
            let ret = ep_ret.as_slice_mut().expect("contiguous");
            let len = ep_len.as_slice_mut().expect("contiguous");
            let sco = ep_score.as_slice_mut().expect("contiguous");
            self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .zip(rew.par_iter_mut())
                .zip(terminated.par_iter_mut())
                .zip(truncated.par_iter_mut())
                .zip(ret.par_iter_mut())
                .zip(len.par_iter_mut())
                .zip(sco.par_iter_mut())
                .for_each(|(((((((env, &a), r), term), trunc), ret), len), sco)| {
                    let (reward, t, tr) = env.step(a);
                    *r = reward;
                    *term = t;
                    *trunc = tr;
                    if t || tr {
                        *ret = env.episode_return;
                        *len = env.frame_count as f32;
                        *sco = env.score() as f32;
                        env.reset();
                    }
                });
        });

        let (img, sca) = self.observe_all(py);
        Ok((
            img,
            sca,
            rewards.into_pyarray_bound(py).into_any().unbind(),
            Array1::from(terminated)
                .into_pyarray_bound(py)
                .into_any()
                .unbind(),
            Array1::from(truncated)
                .into_pyarray_bound(py)
                .into_any()
                .unbind(),
            ep_ret.into_pyarray_bound(py).into_any().unbind(),
            ep_len.into_pyarray_bound(py).into_any().unbind(),
            ep_score.into_pyarray_bound(py).into_any().unbind(),
        ))
    }

    /// Render env `idx` viewport to (H, W, 3) u8.
    fn render<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyArray3<u8>>> {
        if idx >= self.envs.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err("bad env index"));
        }
        let h = sim::VIEWPORT_HEIGHT as usize;
        let w = sim::VIEWPORT_WIDTH as usize;
        let mut buf = vec![0u8; h * w * 3];
        self.envs[idx].render(&mut buf);
        let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), buf)
            .expect("shape matches buffer");
        Ok(arr.into_pyarray_bound(py))
    }

    /// Diagnostics for env idx: (score, level, timer_remaining, x, y, frames).
    fn state(&self, idx: usize) -> (i32, i32, f64, f32, f32, u32) {
        let e = &self.envs[idx];
        (
            e.score(),
            e.current_level_index,
            e.timer_remaining(),
            e.ship.position[0],
            e.ship.position[1],
            e.frame_count,
        )
    }
}

#[pymodule]
fn spout_gym(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SpoutVecEnv>()?;
    m.add("NUM_ACTIONS", sim::NUM_ACTIONS)?;
    m.add("NUM_SCALARS", NUM_SCALARS)?;
    Ok(())
}
