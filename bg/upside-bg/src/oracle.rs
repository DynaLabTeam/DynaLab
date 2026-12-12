//! Dynamic FFI bridge to Upside's C++ DerivEngine (libupside.so) via `libloading`.
//!
//! Computes exact Upside potential energy U(x) and analytical forces -dU/dx in a single C++ pass.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::path::Path;

type ConstructFn = unsafe extern "C" fn(c_int, *const c_char, bool) -> *mut c_void;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type EvalEnergyFn = unsafe extern "C" fn(*mut c_float, *mut c_void, *const c_float) -> c_int;
type GetSensFn = unsafe extern "C" fn(c_int, *mut c_float, *mut c_void, *const c_char) -> c_int;

pub struct UpsideOracle {
    _lib: Library,
    engine: *mut c_void,
    n_atom: usize,
    eval_energy_fn: EvalEnergyFn,
    get_sens_fn: GetSensFn,
    free_fn: FreeFn,
    pos_name: CString,
}

// Engine handle is exclusively owned by UpsideOracle (&mut self required for evaluation)
unsafe impl Send for UpsideOracle {}

impl UpsideOracle {
    /// Load `libupside.so` dynamically and construct a DerivEngine from a `.up` HDF5 config.
    pub fn open(lib_path: &Path, up_config_path: &Path, n_atom: usize) -> Result<Self, String> {
        let lib = unsafe { Library::new(lib_path) }
            .map_err(|e| format!("Failed to load {}: {}", lib_path.display(), e))?;

        let (construct_fn, free_fn, eval_energy_fn, get_sens_fn) = unsafe {
            let c: Symbol<ConstructFn> = lib
                .get(b"construct_deriv_engine\0")
                .map_err(|e| format!("Missing construct_deriv_engine: {e}"))?;
            let f: Symbol<FreeFn> = lib
                .get(b"free_deriv_engine\0")
                .map_err(|e| format!("Missing free_deriv_engine: {e}"))?;
            let ev: Symbol<EvalEnergyFn> = lib
                .get(b"evaluate_energy\0")
                .map_err(|e| format!("Missing evaluate_energy: {e}"))?;
            let gs: Symbol<GetSensFn> = lib
                .get(b"get_sens\0")
                .map_err(|e| format!("Missing get_sens: {e}"))?;
            (*c, *f, *ev, *gs)
        };

        let c_up = CString::new(up_config_path.to_string_lossy().as_bytes())
            .map_err(|e| format!("Invalid .up path: {e}"))?;
        let engine = unsafe { construct_fn(n_atom as c_int, c_up.as_ptr(), true) };
        if engine.is_null() {
            return Err(format!(
                "construct_deriv_engine returned NULL for {}",
                up_config_path.display()
            ));
        }

        Ok(Self {
            _lib: lib,
            engine,
            n_atom,
            eval_energy_fn,
            get_sens_fn,
            free_fn,
            pos_name: CString::new("pos").unwrap(),
        })
    }

    pub fn n_atom(&self) -> usize {
        self.n_atom
    }

    /// Evaluate potential energy U(x) and analytical gradient dU/dx in one C++ pass.
    pub fn energy_and_grad(&mut self, pos_flat: &[f32]) -> Result<(f32, Vec<f32>), String> {
        if pos_flat.len() != self.n_atom * 3 {
            return Err(format!(
                "Expected {} floats (3 * n_atom), got {}",
                self.n_atom * 3,
                pos_flat.len()
            ));
        }
        let mut energy: c_float = 0.0;
        let mut grad = vec![0.0f32; self.n_atom * 3];

        let rc1 = unsafe { (self.eval_energy_fn)(&mut energy, self.engine, pos_flat.as_ptr()) };
        if rc1 != 0 {
            return Err(format!("evaluate_energy returned error code {rc1}"));
        }
        let rc2 = unsafe {
            (self.get_sens_fn)(
                (self.n_atom * 3) as c_int,
                grad.as_mut_ptr(),
                self.engine,
                self.pos_name.as_ptr(),
            )
        };
        if rc2 != 0 {
            return Err(format!("get_sens('pos') returned error code {rc2}"));
        }
        Ok((energy, grad))
    }

    /// Evaluate potential energy U(x) only (returns finite f32).
    pub fn energy(&mut self, pos_flat: &[f32]) -> Result<f32, String> {
        let (e, _) = self.energy_and_grad(pos_flat)?;
        Ok(e)
    }
}

impl Drop for UpsideOracle {
    fn drop(&mut self) {
        if !self.engine.is_null() {
            unsafe { (self.free_fn)(self.engine) };
            self.engine = std::ptr::null_mut();
        }
    }
}
