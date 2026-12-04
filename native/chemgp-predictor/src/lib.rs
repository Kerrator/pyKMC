//! C interface to ChemGP's Cartesian energy and gradient predictor.
//!
//! One call conditions a GP with ChemGP's squared-exponential Cartesian
//! kernel (unit signal variance and inverse length scale) on n energies and
//! their n x d gradients, then predicts the energy and gradient at one query.
//! The caller supplies coordinates in a dimensionless chart of its own.
use chemgp_core::kernel::{CartesianSE, Kernel};
use chemgp_core::predict::{build_pred_model_full_with_prior, GPNoiseParams};
use chemgp_core::prior_mean::PriorMeanConfig;
use chemgp_core::types::TrainingData;
use std::slice;

/// Predict the energy and its gradient at `test`.
///
/// `coords` and `gradients` hold n rows of d values, `energy` n values and
/// `test` d values. `output` receives d + 1 values: the energy, then the
/// gradient. Returns 0 on success, 1 if a training point is rejected, 2 if
/// a prediction is not finite and 3 if the fit panics.
///
/// # Safety
/// Every pointer must address a valid, contiguous f64 buffer of the stated
/// length, and `output` must not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn pykmc_chemgp_fit_predict(
    n: usize,
    d: usize,
    coords: *const f64,
    energy: *const f64,
    gradients: *const f64,
    test: *const f64,
    output: *mut f64,
) -> i32 {
    std::panic::catch_unwind(|| {
        let x = slice::from_raw_parts(coords, n * d);
        let e = slice::from_raw_parts(energy, n);
        let g = slice::from_raw_parts(gradients, n * d);
        let query = slice::from_raw_parts(test, d);
        let mut data = TrainingData::new(d);
        for ((row, &value), grad) in x.chunks_exact(d).zip(e).zip(g.chunks_exact(d)) {
            if data.add_point(row, value, grad).is_err() {
                return 1;
            }
        }
        let kernel = Kernel::Cartesian(CartesianSE::new(1.0, 1.0));
        let noise = GPNoiseParams { noise_e: 1e-10, noise_g: 1e-9, jitter: 1e-10 };
        let model = build_pred_model_full_with_prior(
            &kernel, &data, 0, 42, 0.0, &noise, &PriorMeanConfig::Reference,
        );
        let prediction = model.predict(query);
        if prediction.iter().any(|value| !value.is_finite()) {
            return 2;
        }
        slice::from_raw_parts_mut(output, d + 1).copy_from_slice(&prediction);
        0
    })
    .unwrap_or(3)
}
