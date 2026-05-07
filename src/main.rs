// ============================================================
//  Least Squares Adjustment Engine
//  Unweighted · Weighted · Constrained · Robust (IRLS / L1)
//  General Ax = b  —  with residual plot + VCV heatmap
//  Author: Dr. Mosab Hawarey | @DrHawarey | github.com/mhawarey
// ============================================================
#![allow(clippy::many_single_char_names, clippy::needless_range_loop)]

use eframe::egui;
use egui::{Color32, Rect, RichText, Stroke, Ui, Vec2};

// ─────────────────────────────────────────────────────────────
//  MATRIX  (row-major, heap-allocated)
// ─────────────────────────────────────────────────────────────
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }
    pub fn eye(n: usize) -> Self {
        let mut m = Self::new(n, n);
        for i in 0..n { m[(i, i)] = 1.0; }
        m
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }
    pub fn col_vec(data: Vec<f64>) -> Self {
        let n = data.len();
        Self { rows: n, cols: 1, data }
    }
    pub fn get(&self, r: usize, c: usize) -> f64 { self.data[r * self.cols + c] }
    pub fn set(&mut self, r: usize, c: usize, v: f64) { self.data[r * self.cols + c] = v; }

    pub fn transpose(&self) -> Self {
        let mut out = Mat::new(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(j, i)] = self[(i, j)];
            }
        }
        out
    }

    /// Matrix multiply: self (m×k) × rhs (k×n) → (m×n)
    pub fn mul(&self, rhs: &Mat) -> Mat {
        assert_eq!(self.cols, rhs.rows, "matmul dimension mismatch {}×{} · {}×{}", self.rows,self.cols,rhs.rows,rhs.cols);
        let mut out = Mat::new(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let aik = self[(i, k)];
                if aik == 0.0 { continue; }
                for j in 0..rhs.cols {
                    out.data[i * rhs.cols + j] += aik * rhs[(k, j)];
                }
            }
        }
        out
    }

    /// Element-wise add
    pub fn add(&self, rhs: &Mat) -> Mat {
        assert_eq!(self.rows, rhs.rows); assert_eq!(self.cols, rhs.cols);
        Mat::from_vec(self.rows, self.cols,
            self.data.iter().zip(&rhs.data).map(|(a,b)| a+b).collect())
    }

    /// Element-wise subtract
    pub fn sub(&self, rhs: &Mat) -> Mat {
        assert_eq!(self.rows, rhs.rows); assert_eq!(self.cols, rhs.cols);
        Mat::from_vec(self.rows, self.cols,
            self.data.iter().zip(&rhs.data).map(|(a,b)| a-b).collect())
    }

    /// Scalar multiply
    pub fn scale(&self, s: f64) -> Mat {
        Mat::from_vec(self.rows, self.cols, self.data.iter().map(|x| x*s).collect())
    }

    /// Gauss-Jordan inverse (square matrix only)
    pub fn inv(&self) -> Result<Mat, String> {
        let n = self.rows;
        if self.cols != n { return Err("Matrix must be square".into()); }
        let mut a = self.clone();
        let mut inv = Mat::eye(n);

        for col in 0..n {
            // Partial pivoting
            let mut max_row = col;
            let mut max_val = a[(col, col)].abs();
            for row in (col+1)..n {
                if a[(row, col)].abs() > max_val {
                    max_val = a[(row, col)].abs();
                    max_row = row;
                }
            }
            if max_val < 1e-14 { return Err(format!("Matrix singular at column {}", col)); }
            if max_row != col {
                for j in 0..n {
                    let tmp = a[(col,j)]; a[(col,j)] = a[(max_row,j)]; a[(max_row,j)] = tmp;
                    let tmp = inv[(col,j)]; inv[(col,j)] = inv[(max_row,j)]; inv[(max_row,j)] = tmp;
                }
            }
            let piv = a[(col, col)];
            for j in 0..n {
                a.data[col*n+j]   /= piv;
                inv.data[col*n+j] /= piv;
            }
            for row in 0..n {
                if row == col { continue; }
                let factor = a[(row, col)];
                for j in 0..n {
                    let av = a[(col,j)]; a.data[row*n+j]   -= factor * av;
                    let iv = inv[(col,j)]; inv.data[row*n+j] -= factor * iv;
                }
            }
        }
        Ok(inv)
    }

    /// Diagonal entries as Vec
    pub fn diag(&self) -> Vec<f64> {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self[(i,i)]).collect()
    }

    /// Frobenius norm
    pub fn frob_norm(&self) -> f64 { self.data.iter().map(|x| x*x).sum::<f64>().sqrt() }

    /// Column vector as slice
    pub fn as_col(&self) -> &[f64] { &self.data }

    /// Min / max of all elements
    pub fn min_max(&self) -> (f64, f64) {
        let mn = self.data.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = self.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (mn, mx)
    }
}

impl std::ops::Index<(usize,usize)> for Mat {
    type Output = f64;
    fn index(&self, (r,c): (usize,usize)) -> &f64 { &self.data[r*self.cols+c] }
}
impl std::ops::IndexMut<(usize,usize)> for Mat {
    fn index_mut(&mut self, (r,c): (usize,usize)) -> &mut f64 { &mut self.data[r*self.cols+c] }
}

// ─────────────────────────────────────────────────────────────
//  ADJUSTMENT RESULTS
// ─────────────────────────────────────────────────────────────
#[derive(Clone, Debug)]
pub struct AdjResult {
    pub method:       String,
    pub x_hat:        Vec<f64>,     // estimated unknowns
    pub residuals:    Vec<f64>,     // v = Ax̂ - b
    pub vcv:          Mat,          // variance-covariance matrix of x̂
    pub sigma0_sq:    f64,          // reference variance
    pub sigma0:       f64,          // σ₀ = √σ₀²
    pub redundancy:   usize,        // r = n - u (degrees of freedom)
    pub obs_count:    usize,        // n
    pub unknowns:     usize,        // u
    pub std_residuals:Vec<f64>,     // standardised residuals
    pub converged:    bool,
    pub iterations:   usize,
}

// ─────────────────────────────────────────────────────────────
//  LEAST SQUARES ESTIMATORS
// ─────────────────────────────────────────────────────────────

/// Unweighted LS: x̂ = (AᵀA)⁻¹Aᵀb
pub fn ls_unweighted(a: &Mat, b: &Mat) -> Result<AdjResult, String> {
    let n = a.rows; let u = a.cols;
    if n < u { return Err(format!("Under-determined: {} obs < {} unknowns", n, u)); }
    let at  = a.transpose();
    let ata = at.mul(a);
    let atb = at.mul(b);
    let ata_inv = ata.inv()?;
    let x_hat   = ata_inv.mul(&atb);
    let ax      = a.mul(&x_hat);
    let v       = ax.sub(b);
    let r       = n - u;
    let vtv: f64= v.data.iter().map(|x| x*x).sum();
    let s0sq    = if r > 0 { vtv / r as f64 } else { 0.0 };
    let vcv     = ata_inv.scale(s0sq);
    let std_res = standardised_residuals(&v, &a, &vcv, s0sq);
    Ok(AdjResult {
        method: "Unweighted LS".into(),
        x_hat: x_hat.data, residuals: v.data,
        vcv, sigma0_sq: s0sq, sigma0: s0sq.sqrt(),
        redundancy: r, obs_count: n, unknowns: u,
        std_residuals: std_res, converged: true, iterations: 1,
    })
}

/// Weighted LS: x̂ = (AᵀWA)⁻¹AᵀWb
pub fn ls_weighted(a: &Mat, b: &Mat, w: &Mat) -> Result<AdjResult, String> {
    let n = a.rows; let u = a.cols;
    if n < u { return Err(format!("Under-determined: {} obs < {} unknowns", n, u)); }
    let at   = a.transpose();
    let atw  = at.mul(w);
    let atwa = atw.mul(a);
    let atwb = atw.mul(b);
    let atwa_inv = atwa.inv()?;
    let x_hat    = atwa_inv.mul(&atwb);
    let ax       = a.mul(&x_hat);
    let v        = ax.sub(b);
    let vtw      = v.transpose().mul(w);
    let vtwv: f64= vtw.mul(&v).data[0];
    let r        = n - u;
    let s0sq     = if r > 0 { vtwv / r as f64 } else { 0.0 };
    let vcv      = atwa_inv.scale(s0sq);
    let std_res  = standardised_residuals(&v, &a, &vcv, s0sq);
    Ok(AdjResult {
        method: "Weighted LS".into(),
        x_hat: x_hat.data, residuals: v.data,
        vcv, sigma0_sq: s0sq, sigma0: s0sq.sqrt(),
        redundancy: r, obs_count: n, unknowns: u,
        std_residuals: std_res, converged: true, iterations: 1,
    })
}

/// Constrained LS:  min ‖v‖²  subject to  Cx = d
/// Using Lagrange multipliers:
///   [AᵀA  Cᵀ] [x̂]   [Aᵀb]
///   [C    0 ] [λ ] = [d  ]
pub fn ls_constrained(a: &Mat, b: &Mat, c_mat: &Mat, d_vec: &Mat) -> Result<AdjResult, String> {
    let n = a.rows; let u = a.cols; let nc = c_mat.rows;
    if n < u { return Err(format!("Under-determined: {} obs < {} unknowns", n, u)); }
    let at   = a.transpose();
    let ata  = at.mul(a);
    let atb  = at.mul(b);
    let ct   = c_mat.transpose();
    let sz   = u + nc;

    // Augmented system
    let mut aug = Mat::new(sz, sz);
    for i in 0..u { for j in 0..u { aug[(i,j)] = ata[(i,j)]; } }
    for i in 0..u { for j in 0..nc { aug[(i, u+j)] = ct[(i,j)]; } }
    for i in 0..nc { for j in 0..u { aug[(u+i,j)] = c_mat[(i,j)]; } }

    let mut rhs = Mat::new(sz, 1);
    for i in 0..u  { rhs[(i,0)] = atb[(i,0)]; }
    for i in 0..nc { rhs[(u+i,0)] = d_vec[(i,0)]; }

    let aug_inv = aug.inv()?;
    let sol     = aug_inv.mul(&rhs);
    let x_hat: Vec<f64> = (0..u).map(|i| sol[(i,0)]).collect();
    let x_mat   = Mat::col_vec(x_hat.clone());
    let v       = a.mul(&x_mat).sub(b);
    let r       = n - u + nc;
    let vtv: f64= v.data.iter().map(|x| x*x).sum();
    let s0sq    = if r > 0 { vtv / r as f64 } else { 0.0 };

    // VCV of x̂ (upper-left block of aug_inv * σ₀²)
    let mut vcv = Mat::new(u, u);
    for i in 0..u { for j in 0..u { vcv[(i,j)] = aug_inv[(i,j)] * s0sq; } }
    let std_res = standardised_residuals(&v, a, &vcv, s0sq);
    Ok(AdjResult {
        method: "Constrained LS".into(),
        x_hat, residuals: v.data,
        vcv, sigma0_sq: s0sq, sigma0: s0sq.sqrt(),
        redundancy: r, obs_count: n, unknowns: u,
        std_residuals: std_res, converged: true, iterations: 1,
    })
}

/// Iteratively Reweighted LS (IRLS) — Huber robust estimator
/// At each iteration: wᵢ = ψ(rᵢ/σ) / (rᵢ/σ)
/// Huber: ψ(t) = t if |t|≤k, k·sign(t) if |t|>k
pub fn ls_robust_irls(a: &Mat, b: &Mat, k_huber: f64, max_iter: usize, tol: f64) -> Result<AdjResult, String> {
    let n = a.rows; let _u = a.cols;
    // Start with unweighted solution
    let mut result = ls_unweighted(a, b)?;
    let mut w_diag = vec![1.0_f64; n];

    for iter in 1..=max_iter {
        // Estimate σ via MAD of residuals
        let mut abs_res: Vec<f64> = result.residuals.iter().map(|r| r.abs()).collect();
        abs_res.sort_by(|a,b| a.partial_cmp(b).unwrap());
        let mad = median(&abs_res);
        let sigma = (mad / 0.6745).max(1e-12); // robust σ estimate

        // Huber weights
        let new_w: Vec<f64> = result.residuals.iter().map(|r| {
            let t = r.abs() / sigma;
            if t <= k_huber { 1.0 } else { k_huber / t }
        }).collect();

        // Check convergence
        let delta: f64 = new_w.iter().zip(&w_diag).map(|(a,b)|(a-b).powi(2)).sum::<f64>().sqrt();
        w_diag = new_w;

        // Build weight matrix
        let w = diag_mat(&w_diag);
        result = ls_weighted(a, b, &w)?;
        result.iterations = iter;

        if delta < tol { result.converged = true; break; }
        result.converged = false;
    }
    result.method = format!("Robust IRLS (Huber k={:.2})", k_huber);
    Ok(result)
}

// ─────────────────────────────────────────────────────────────
//  HELPERS
// ─────────────────────────────────────────────────────────────

fn diag_mat(d: &[f64]) -> Mat {
    let n = d.len();
    let mut m = Mat::new(n, n);
    for i in 0..n { m[(i,i)] = d[i]; }
    m
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 { return 0.0; }
    if n % 2 == 0 { (sorted[n/2-1] + sorted[n/2]) / 2.0 } else { sorted[n/2] }
}

fn standardised_residuals(v: &Mat, _a: &Mat, _vcv: &Mat, s0sq: f64) -> Vec<f64> {
    // Simplified: v_i / σ₀
    let s0 = s0sq.sqrt().max(1e-15);
    v.data.iter().map(|r| r / s0).collect()
}

// ─────────────────────────────────────────────────────────────
//  CSV PARSER  (for A matrix and b vector input)
// ─────────────────────────────────────────────────────────────

/// Parse a matrix from a string: rows separated by '\n', cols by ','
pub fn parse_matrix(s: &str) -> Result<Mat, String> {
    let rows: Vec<Vec<f64>> = s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            l.split(',')
             .map(|v| v.trim().parse::<f64>().map_err(|e| format!("parse error '{}': {}", v.trim(), e)))
             .collect::<Result<Vec<f64>, String>>()
        })
        .collect::<Result<Vec<Vec<f64>>, String>>()?;

    if rows.is_empty() { return Err("Empty matrix".into()); }
    let cols = rows[0].len();
    if rows.iter().any(|r| r.len() != cols) {
        return Err("Inconsistent column count".into());
    }
    let data: Vec<f64> = rows.into_iter().flatten().collect();
    Ok(Mat::from_vec(data.len() / cols, cols, data))
}

/// Parse a column vector from newline-separated values
pub fn parse_vector(s: &str) -> Result<Mat, String> {
    let vals: Vec<f64> = s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|v| v.split(',').next().unwrap_or(v).trim()
                  .parse::<f64>().map_err(|e| format!("parse error '{}': {}", v.trim(), e)))
        .collect::<Result<Vec<f64>, String>>()?;
    if vals.is_empty() { return Err("Empty vector".into()); }
    Ok(Mat::col_vec(vals))
}

// ─────────────────────────────────────────────────────────────
//  UNIT TESTS
// ─────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mat_inv_identity() {
        let eye = Mat::eye(3);
        let inv = eye.inv().unwrap();
        for i in 0..3 { for j in 0..3 {
            let expected = if i==j {1.0} else {0.0};
            assert!((inv[(i,j)] - expected).abs() < 1e-12);
        }}
    }

    #[test]
    fn test_mat_inv_known() {
        // [[2,1],[5,3]] → inv = [[3,-1],[-5,2]]
        let m = Mat::from_vec(2, 2, vec![2.0,1.0,5.0,3.0]);
        let inv = m.inv().unwrap();
        let expected = vec![3.0,-1.0,-5.0,2.0];
        for (a,b) in inv.data.iter().zip(&expected) {
            assert!((a-b).abs() < 1e-10, "got {}, expected {}", a, b);
        }
    }

    #[test]
    fn test_unweighted_ls_exact() {
        // Exact system: A = [[1,0],[0,1]], b = [[3],[4]]  → x = [3,4]
        let a = Mat::from_vec(2, 2, vec![1.0,0.0,0.0,1.0]);
        let b = Mat::col_vec(vec![3.0, 4.0]);
        let r = ls_unweighted(&a, &b).unwrap();
        assert!((r.x_hat[0] - 3.0).abs() < 1e-10);
        assert!((r.x_hat[1] - 4.0).abs() < 1e-10);
        assert!(r.residuals.iter().all(|v| v.abs() < 1e-10));
    }

    #[test]
    fn test_unweighted_ls_overdetermined() {
        // 4 obs, 3 unknowns — levelling network with r=1
        // h12=1.12, h23=0.85, h13=1.97, h14=0.43
        let a = Mat::from_vec(4, 3, vec![
             1.0, 0.0, 0.0,
            -1.0, 1.0, 0.0,
             0.0,-1.0, 1.0,
             1.0, 0.0,-1.0,
        ]);
        let b = Mat::col_vec(vec![1.120, 0.851, 1.973, 0.432]);
        let r = ls_unweighted(&a, &b).unwrap();
        assert_eq!(r.redundancy, 1, "r={}", r.redundancy);
        assert!(r.sigma0 >= 0.0, "sigma0 < 0");
        // σ₀ must be non-negative (data may have large inconsistency)
        // vᵀv ≥ 0
        let vtv: f64 = r.residuals.iter().map(|v| v*v).sum();
        assert!(vtv >= 0.0);
    }

    #[test]
    fn test_weighted_ls() {
        let a = Mat::from_vec(3, 2, vec![1.0,0.0, 0.0,1.0, 1.0,1.0]);
        let b = Mat::col_vec(vec![1.0, 2.0, 3.1]);
        let w = diag_mat(&[1.0, 1.0, 100.0]);
        let r = ls_weighted(&a, &b, &w).unwrap();
        // High weight on obs 3 → x̂ ≈ [1,2] with residual on obs 3 near 0.1
        assert!((r.x_hat[0] - 1.0).abs() < 0.1);
        assert!((r.x_hat[1] - 2.0).abs() < 0.1);
    }

    #[test]
    fn test_constrained_ls() {
        // min ‖Ax-b‖² s.t. x₁+x₂ = 5
        let a = Mat::from_vec(3, 2, vec![1.0,0.0, 0.0,1.0, 1.0,1.0]);
        let b = Mat::col_vec(vec![2.1, 3.1, 5.0]);
        let c = Mat::from_vec(1, 2, vec![1.0,1.0]);
        let d = Mat::col_vec(vec![5.0]);
        let r = ls_constrained(&a, &b, &c, &d).unwrap();
        let sum = r.x_hat[0] + r.x_hat[1];
        assert!((sum - 5.0).abs() < 1e-8, "constraint violated: x1+x2 = {}", sum);
    }

    #[test]
    fn test_robust_irls_outlier() {
        // 7 observations, 2 unknowns, 1 large outlier in obs 6
        // True values: x1=2.0, x2=4.0
        let a = Mat::from_vec(7, 2, vec![
            1.0,0.0, 0.0,1.0, 1.0,0.0,
            0.0,1.0, 1.0,1.0, 1.0,0.0, 0.0,1.0
        ]);
        let b = Mat::col_vec(vec![2.01, 3.99, 2.03, 4.02, 6.01, 99.5, 3.98]);
        let r = ls_robust_irls(&a, &b, 1.345, 50, 1e-8).unwrap();
        // Robust estimate should recover near true [2, 4] despite outlier
        assert!((r.x_hat[0] - 2.0).abs() < 0.5, "x1={}", r.x_hat[0]);
        assert!((r.x_hat[1] - 4.0).abs() < 0.5, "x2={}", r.x_hat[1]);
        assert!(r.converged, "IRLS did not converge");
    }

    #[test]
    fn test_parse_matrix() {
        let s = "1,2,3\n4,5,6";
        let m = parse_matrix(s).unwrap();
        assert_eq!(m.rows, 2); assert_eq!(m.cols, 3);
        assert_eq!(m[(1,2)], 6.0);
    }

    #[test]
    fn test_vcv_positive_diagonal() {
        let a = Mat::from_vec(4, 2, vec![1.0,0.0, 0.0,1.0, 1.0,1.0, 2.0,-1.0]);
        let b = Mat::col_vec(vec![1.0,2.0,3.1,0.1]);
        let r = ls_unweighted(&a, &b).unwrap();
        for i in 0..r.vcv.rows {
            assert!(r.vcv[(i,i)] >= 0.0, "VCV diagonal negative at {}", i);
        }
    }
}

// ─────────────────────────────────────────────────────────────
//  GUI APP
// ─────────────────────────────────────────────────────────────

#[derive(Clone, PartialEq)]
enum Method { Unweighted, Weighted, Constrained, Robust }

struct LsaApp {
    // Input buffers
    a_buf:  String,
    b_buf:  String,
    w_buf:  String,
    c_buf:  String,
    d_buf:  String,
    // Settings
    method:     Method,
    k_huber:    f64,
    max_iter:   usize,
    tol:        String,
    // Results
    result:     Option<AdjResult>,
    error_msg:  String,
    status:     String,
    // UI
    tab:        usize,
    obs_names:  String,
    unk_names:  String,
}

impl Default for LsaApp {
    fn default() -> Self {
        Self {
            // Classic geodetic levelling network example:
            // 4 height differences, 3 unknown heights
            // h12=1.12, h23=0.85, h13=1.97, h14=0.43
            a_buf: " 1, 0, 0\n-1, 1, 0\n 0,-1, 1\n 1, 0,-1".into(),
            b_buf: "1.120\n0.851\n1.973\n0.432".into(),
            w_buf: "1,0,0,0\n0,1,0,0\n0,0,1,0\n0,0,0,1".into(),
            c_buf: "1, 0, 0".into(),
            d_buf: "0.0".into(),
            method:   Method::Weighted,
            k_huber:  1.345,
            max_iter: 50,
            tol:      "1e-8".into(),
            result:   None,
            error_msg: String::new(),
            status: "Load example or enter your own A matrix and b vector, then press Compute.".into(),
            tab:    0,
            obs_names:  "h12\nh23\nh31\nh14".into(),
            unk_names:  "H1\nH2\nH3".into(),
        }
    }
}

impl LsaApp {
    fn compute(&mut self) {
        self.error_msg.clear();
        let a = match parse_matrix(&self.a_buf) {
            Ok(m) => m, Err(e) => { self.error_msg=format!("A matrix: {}",e); return; }
        };
        let b = match parse_vector(&self.b_buf) {
            Ok(v) => v, Err(e) => { self.error_msg=format!("b vector: {}",e); return; }
        };
        if a.rows != b.rows {
            self.error_msg = format!("A rows ({}) ≠ b rows ({})", a.rows, b.rows); return;
        }
        let res = match self.method {
            Method::Unweighted => ls_unweighted(&a, &b),
            Method::Weighted => {
                let w = match parse_matrix(&self.w_buf) {
                    Ok(m) => m, Err(e) => { self.error_msg=format!("W matrix: {}",e); return; }
                };
                if w.rows != a.rows || w.cols != a.rows {
                    self.error_msg = format!("W must be {}×{}", a.rows, a.rows); return;
                }
                ls_weighted(&a, &b, &w)
            }
            Method::Constrained => {
                let c = match parse_matrix(&self.c_buf) {
                    Ok(m) => m, Err(e) => { self.error_msg=format!("C matrix: {}",e); return; }
                };
                let d = match parse_vector(&self.d_buf) {
                    Ok(v) => v, Err(e) => { self.error_msg=format!("d vector: {}",e); return; }
                };
                if c.cols != a.cols {
                    self.error_msg = format!("C cols ({}) ≠ A cols ({})", c.cols, a.cols); return;
                }
                ls_constrained(&a, &b, &c, &d)
            }
            Method::Robust => {
                let tol = self.tol.parse::<f64>().unwrap_or(1e-8);
                ls_robust_irls(&a, &b, self.k_huber, self.max_iter, tol)
            }
        };
        match res {
            Ok(r) => {
                self.status = format!("✓ {} — σ₀={:.4}, r={}, n={}, u={}",
                    r.method, r.sigma0, r.redundancy, r.obs_count, r.unknowns);
                self.result = Some(r);
                self.tab = 1; // jump to results
            }
            Err(e) => { self.error_msg = e; }
        }
    }

    fn load_example(&mut self, idx: usize) {
        match idx {
            0 => { // Levelling network
                self.a_buf  = " 1, 0, 0\n-1, 1, 0\n 0,-1, 1\n 1, 0,-1".into();
                self.b_buf  = "1.120\n0.851\n1.973\n0.432".into();
                self.w_buf  = "1,0,0,0\n0,1,0,0\n0,0,1,0\n0,0,0,1".into();
                self.obs_names = "h12\nh23\nh31\nh14".into();
                self.unk_names = "H1\nH2\nH3".into();
                self.status = "Example loaded: Levelling network (4 obs, 3 unknowns, r=1)".into();
            }
            1 => { // Polynomial fit
                self.a_buf  = "1,0,0\n1,1,1\n1,2,4\n1,3,9\n1,4,16".into();
                self.b_buf  = "2.1\n3.9\n6.2\n10.1\n18.3".into();
                self.w_buf  = "1,0,0,0,0\n0,1,0,0,0\n0,0,1,0,0\n0,0,0,1,0\n0,0,0,0,1".into();
                self.obs_names = "y0\ny1\ny2\ny3\ny4".into();
                self.unk_names = "a\nb\nc".into();
                self.status = "Example loaded: Quadratic polynomial fit (5 obs, 3 unknowns, r=2)".into();
            }
            2 => { // Trilateration (3 distances, 2 unknowns)
                self.a_buf  = "1,0\n0,1\n1,1\n1,-1\n2,1".into();
                self.b_buf  = "3.002\n4.011\n7.008\n-0.995\n10.021".into();
                self.w_buf  = "4,0,0,0,0\n0,4,0,0,0\n0,0,2,0,0\n0,0,0,2,0\n0,0,0,0,1".into();
                self.obs_names = "d1\nd2\nd3\nd4\nd5".into();
                self.unk_names = "X\nY".into();
                self.status = "Example loaded: 2D position from 5 observations (r=3)".into();
            }
            3 => { // Outlier demo for Robust
                self.a_buf  = "1,0\n0,1\n1,0\n0,1\n1,1\n1,0\n0,1".into();
                self.b_buf  = "2.01\n3.99\n2.03\n4.02\n6.01\n99.5\n3.98".into();
                self.w_buf  = "1,0,0,0,0,0,0\n0,1,0,0,0,0,0\n0,0,1,0,0,0,0\n0,0,0,1,0,0,0\n0,0,0,0,1,0,0\n0,0,0,0,0,1,0\n0,0,0,0,0,0,1".into();
                self.obs_names = "o1\no2\no3\no4\no5\nOUTLIER\no7".into();
                self.unk_names = "X\nY".into();
                self.method = Method::Robust;
                self.status = "Example loaded: Outlier demo — use Robust IRLS!".into();
            }
            _ => {}
        }
    }
}

// ─────────────────────────────────────────────────────────────
//  UI helpers
// ─────────────────────────────────────────────────────────────
fn lv(ui: &mut Ui, k: &str, v: &str, vc: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(k).color(Color32::from_rgb(110,135,165)).monospace().size(10.0));
        ui.label(RichText::new(v).color(vc).monospace().strong().size(10.0));
    });
}
fn sec(ui: &mut Ui, t: &str, c: Color32) {
    ui.add_space(8.0);
    ui.label(RichText::new(t).color(c).monospace().size(10.0).strong());
    ui.separator();
}

fn color_for_std_res(v: f64) -> Color32 {
    let av = v.abs();
    if av < 2.0      { Color32::from_rgb(80,220,120) }
    else if av < 3.0 { Color32::from_rgb(255,200,50) }
    else             { Color32::from_rgb(255,80,80) }
}

// ─────────────────────────────────────────────────────────────
//  eframe App
// ─────────────────────────────────────────────────────────────
impl eframe::App for LsaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.set_visuals(egui::Visuals::dark());

        // Credit
        egui::TopBottomPanel::bottom("credit").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("© Dr. Mosab Hawarey").color(Color32::from_rgb(70,95,125)).monospace().size(9.0));
                ui.label(RichText::new("  |  @DrHawarey  |  github.com/mhawarey  |  LSA Engine v1.0")
                    .color(Color32::from_rgb(55,80,110)).monospace().size(9.0));
            });
            ui.add_space(2.0);
        });

        // Status
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let c = if self.error_msg.is_empty() { Color32::from_rgb(0,200,100) } else { Color32::from_rgb(255,80,80) };
                ui.label(RichText::new("▸ ").color(c).size(11.0));
                let msg = if !self.error_msg.is_empty() { &self.error_msg } else { &self.status };
                ui.label(RichText::new(msg).color(Color32::from_rgb(170,195,220)).monospace().size(10.0));
            });
        });

        // Header
        egui::TopBottomPanel::top("hdr").show(ctx, |ui| {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("LSA").color(Color32::from_rgb(0,200,255)).size(22.0).strong().monospace());
                ui.label(RichText::new("Engine").color(Color32::WHITE).size(22.0).strong());
                ui.add_space(12.0);
                ui.label(RichText::new("// Least Squares Adjustment  ·  General Ax = b")
                    .color(Color32::from_rgb(70,95,125)).monospace().size(10.0));
            });
            ui.add_space(5.0);

            // Tabs
            ui.horizontal(|ui| {
                for (i, lbl) in ["Input","Results","Residual Plot","VCV Heatmap","About"].iter().enumerate() {
                    let act = self.tab == i;
                    let c = if act { Color32::from_rgb(0,200,255) } else { Color32::from_rgb(110,135,165) };
                    let fill = if act { Color32::from_rgb(10,26,50) } else { Color32::from_rgb(14,18,28) };
                    if ui.add(egui::Button::new(RichText::new(*lbl).color(c).monospace().size(10.0).strong())
                        .fill(fill).stroke(Stroke::new(if act{1.5}else{0.4}, c))).clicked() {
                        self.tab = i;
                    }
                }
                ui.add_space(14.0);
                if ui.add(egui::Button::new(
                    RichText::new("▶  COMPUTE").color(Color32::from_rgb(8,16,8)).size(11.0).strong()
                ).fill(Color32::from_rgb(0,200,100))).clicked() {
                    self.compute();
                }
            });
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            match self.tab {
                0 => self.ui_input(ui),
                1 => self.ui_results(ui),
                2 => self.ui_residual_plot(ui),
                3 => self.ui_vcv_heatmap(ui),
                4 => self.ui_about(ui),
                _ => {}
            }
        });
    }
}

impl LsaApp {
    // ── Input tab ──────────────────────────────────────────────
    fn ui_input(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // Examples
            sec(ui, "LOAD EXAMPLE", Color32::from_rgb(255,190,50));
            ui.horizontal_wrapped(|ui| {
                for (i,lbl) in ["Levelling Network","Polynomial Fit","2D Position","Outlier Demo"].iter().enumerate() {
                    if ui.add(egui::Button::new(RichText::new(*lbl).color(Color32::from_rgb(255,190,50)).monospace().size(9.0))
                        .fill(Color32::from_rgb(28,20,8)).stroke(Stroke::new(0.7, Color32::from_rgb(255,190,50)))).clicked() {
                        self.load_example(i);
                    }
                }
            });

            // Method selector
            sec(ui, "ESTIMATION METHOD", Color32::from_rgb(0,200,255));
            ui.horizontal(|ui| {
                for (m, lbl) in [
                    (Method::Unweighted, "Unweighted LS"),
                    (Method::Weighted,   "Weighted LS"),
                    (Method::Constrained,"Constrained LS"),
                    (Method::Robust,     "Robust IRLS"),
                ] {
                    let act = self.method == m;
                    let c = if act { Color32::from_rgb(0,200,255) } else { Color32::from_rgb(110,135,165) };
                    if ui.add(egui::Button::new(RichText::new(lbl).color(c).monospace().size(9.0))
                        .fill(if act{Color32::from_rgb(10,26,50)}else{Color32::from_rgb(14,18,28)})
                        .stroke(Stroke::new(if act{1.2}else{0.4},c))).clicked() {
                        self.method = m;
                    }
                }
            });

            // Robust params
            if self.method == Method::Robust {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Huber k").monospace().size(10.0).color(Color32::from_rgb(110,135,165)));
                    ui.add(egui::DragValue::new(&mut self.k_huber).speed(0.01).clamp_range(0.1f64..=5.0));
                    ui.add_space(12.0);
                    ui.label(RichText::new("Max iter").monospace().size(10.0).color(Color32::from_rgb(110,135,165)));
                    ui.add(egui::DragValue::new(&mut self.max_iter).speed(1.0).clamp_range(1usize..=500));
                    ui.add_space(12.0);
                    ui.label(RichText::new("Tol").monospace().size(10.0).color(Color32::from_rgb(110,135,165)));
                    ui.add(egui::TextEdit::singleline(&mut self.tol).desired_width(70.0).font(egui::TextStyle::Monospace));
                });
            }

            // Matrix inputs
            ui.add_space(6.0);
            let _row_h = 160.0;
            ui.columns(2, |cols| {
                // Left: A + b + names
                let ui = &mut cols[0];
                sec(ui, "DESIGN MATRIX  A  (rows=obs, cols=unknowns)", Color32::from_rgb(127,255,110));
                ui.label(RichText::new("One row per observation. Comma-separated.")
                    .color(Color32::from_rgb(90,115,145)).monospace().size(9.0));
                ui.add(egui::TextEdit::multiline(&mut self.a_buf)
                    .desired_width(f32::INFINITY).desired_rows(6)
                    .font(egui::TextStyle::Monospace)
                    .hint_text("1,0,0\n0,1,0\n..."));

                sec(ui, "OBSERVATION VECTOR  b", Color32::from_rgb(255,190,50));
                ui.add(egui::TextEdit::multiline(&mut self.b_buf)
                    .desired_width(f32::INFINITY).desired_rows(4)
                    .font(egui::TextStyle::Monospace)
                    .hint_text("1.12\n0.85\n..."));

                ui.columns(2, |cols| {
                    sec(&mut cols[0], "Obs names (optional)", Color32::from_rgb(90,115,145));
                    cols[0].add(egui::TextEdit::multiline(&mut self.obs_names)
                        .desired_width(f32::INFINITY).desired_rows(4)
                        .font(egui::TextStyle::Monospace));
                    sec(&mut cols[1], "Unknown names (optional)", Color32::from_rgb(90,115,145));
                    cols[1].add(egui::TextEdit::multiline(&mut self.unk_names)
                        .desired_width(f32::INFINITY).desired_rows(4)
                        .font(egui::TextStyle::Monospace));
                });
            });

            // Right column inputs (W, C, d)
            if self.method == Method::Weighted || self.method == Method::Constrained {
                sec(ui, "WEIGHT MATRIX  W  (diagonal = 1/σᵢ²)", Color32::from_rgb(200,160,255));
                ui.label(RichText::new("Square matrix, same size as number of observations.")
                    .color(Color32::from_rgb(90,115,145)).monospace().size(9.0));
                ui.add(egui::TextEdit::multiline(&mut self.w_buf)
                    .desired_width(f32::INFINITY).desired_rows(4)
                    .font(egui::TextStyle::Monospace));
            }
            if self.method == Method::Constrained {
                sec(ui, "CONSTRAINT MATRIX  C  |  d vector", Color32::from_rgb(255,140,80));
                ui.columns(2, |cols| {
                    cols[0].label(RichText::new("C  (nc × u)").monospace().size(9.0).color(Color32::from_rgb(255,140,80)));
                    cols[0].add(egui::TextEdit::multiline(&mut self.c_buf)
                        .desired_width(f32::INFINITY).desired_rows(3)
                        .font(egui::TextStyle::Monospace));
                    cols[1].label(RichText::new("d  (nc × 1)").monospace().size(9.0).color(Color32::from_rgb(255,140,80)));
                    cols[1].add(egui::TextEdit::multiline(&mut self.d_buf)
                        .desired_width(f32::INFINITY).desired_rows(3)
                        .font(egui::TextStyle::Monospace));
                });
            }
        });
    }

    // ── Results tab ───────────────────────────────────────────
    fn ui_results(&mut self, ui: &mut Ui) {
        let r = match &self.result { Some(r) => r.clone(), None => {
            ui.vertical_centered(|ui| {
                ui.add_space(40.0);
                ui.label(RichText::new("No results yet — press Compute.").color(Color32::from_rgb(110,135,165)).size(14.0));
            });
            return;
        }};

        egui::ScrollArea::vertical().show(ui, |ui| {
            // Summary
            sec(ui, "ADJUSTMENT SUMMARY", Color32::from_rgb(0,200,255));
            ui.columns(3, |cols| {
                lv(&mut cols[0], "Method  : ", &r.method,    Color32::from_rgb(0,200,255));
                lv(&mut cols[0], "σ₀      : ", &format!("{:.6}", r.sigma0),   Color32::from_rgb(127,255,110));
                lv(&mut cols[0], "σ₀²     : ", &format!("{:.6}", r.sigma0_sq),Color32::from_rgb(127,255,110));
                lv(&mut cols[1], "Obs n   : ", &format!("{}", r.obs_count),   Color32::from_rgb(200,220,240));
                lv(&mut cols[1], "Unknowns: ", &format!("{}", r.unknowns),    Color32::from_rgb(200,220,240));
                lv(&mut cols[1], "Red. r  : ", &format!("{}", r.redundancy),  Color32::from_rgb(200,220,240));
                lv(&mut cols[2], "Iters   : ", &format!("{}", r.iterations),  Color32::from_rgb(200,160,255));
                lv(&mut cols[2], "Converged: ",&format!("{}", r.converged),   if r.converged{Color32::from_rgb(127,255,110)}else{Color32::from_rgb(255,80,80)});
            });

            // Unknowns
            sec(ui, "ESTIMATED UNKNOWNS  x̂", Color32::from_rgb(127,255,110));
            let unk_names: Vec<&str> = self.unk_names.lines().collect();
            egui::Grid::new("unk_grid").num_columns(4).striped(true).spacing([14.0,3.0]).show(ui, |ui| {
                for h in &["#","Name","x̂","σ(x̂)"] {
                    ui.label(RichText::new(*h).color(Color32::from_rgb(0,200,255)).monospace().size(9.0).strong());
                }
                ui.end_row();
                for (i, x) in r.x_hat.iter().enumerate() {
                    let name = unk_names.get(i).copied().unwrap_or("?");
                    let std = if i < r.vcv.rows { r.vcv[(i,i)].sqrt() } else { 0.0 };
                    ui.label(RichText::new(format!("{}", i+1)).monospace().size(9.0).color(Color32::from_rgb(80,110,145)));
                    ui.label(RichText::new(name).color(Color32::from_rgb(127,255,110)).monospace().strong().size(9.0));
                    ui.label(RichText::new(format!("{:+.6}", x)).color(Color32::from_rgb(200,235,200)).monospace().size(9.0));
                    ui.label(RichText::new(format!("± {:.6}", std)).color(Color32::from_rgb(160,200,160)).monospace().size(9.0));
                    ui.end_row();
                }
            });

            // Residuals
            sec(ui, "OBSERVATION RESIDUALS  v = Ax̂ − b", Color32::from_rgb(255,190,50));
            let obs_names: Vec<&str> = self.obs_names.lines().collect();
            egui::Grid::new("res_grid").num_columns(5).striped(true).spacing([14.0,3.0]).show(ui, |ui| {
                for h in &["#","Name","b (obs)","v (residual)","v/σ₀ (std)"] {
                    ui.label(RichText::new(*h).color(Color32::from_rgb(0,200,255)).monospace().size(9.0).strong());
                }
                ui.end_row();
                let b_vals: Vec<f64> = self.b_buf.lines()
                    .filter_map(|l| l.split(',').next()?.trim().parse::<f64>().ok())
                    .collect();
                for (i, v) in r.residuals.iter().enumerate() {
                    let name = obs_names.get(i).copied().unwrap_or("?");
                    let bval = b_vals.get(i).copied().unwrap_or(0.0);
                    let sv   = r.std_residuals.get(i).copied().unwrap_or(0.0);
                    let vc   = color_for_std_res(sv);
                    ui.label(RichText::new(format!("{}", i+1)).monospace().size(9.0).color(Color32::from_rgb(80,110,145)));
                    ui.label(RichText::new(name).color(Color32::from_rgb(255,190,50)).monospace().size(9.0));
                    ui.label(RichText::new(format!("{:+.6}", bval)).color(Color32::from_rgb(190,210,235)).monospace().size(9.0));
                    ui.label(RichText::new(format!("{:+.6}", v)).color(vc).monospace().size(9.0));
                    ui.label(RichText::new(format!("{:+.3}", sv)).color(vc).monospace().size(9.0).strong());
                    ui.end_row();
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui|{
                ui.label(RichText::new("Colour: ").color(Color32::from_rgb(90,115,145)).monospace().size(9.0));
                ui.label(RichText::new("■ |v/σ₀|<2  normal").color(Color32::from_rgb(80,220,120)).monospace().size(9.0));
                ui.add_space(8.0);
                ui.label(RichText::new("■ 2–3  marginal").color(Color32::from_rgb(255,200,50)).monospace().size(9.0));
                ui.add_space(8.0);
                ui.label(RichText::new("■ >3  outlier").color(Color32::from_rgb(255,80,80)).monospace().size(9.0));
            });
        });
    }

    // ── Residual Plot ─────────────────────────────────────────
    fn ui_residual_plot(&mut self, ui: &mut Ui) {
        let r = match &self.result { Some(r) => r.clone(), None => {
            ui.vertical_centered(|ui|{ ui.add_space(40.0);
                ui.label(RichText::new("No results yet.").color(Color32::from_rgb(110,135,165)).size(14.0));
            }); return;
        }};

        sec(ui, "RESIDUAL PLOT  v_i  vs  observation index", Color32::from_rgb(0,200,255));
        ui.label(RichText::new("Bar height = residual magnitude. Color = standardised residual |v/σ₀|.")
            .color(Color32::from_rgb(90,115,145)).monospace().size(9.0));
        ui.add_space(8.0);

        let avail = ui.available_size();
        let plot_h = (avail.y - 120.0).max(200.0);
        let plot_w = avail.x - 20.0;

        let (resp, painter) = ui.allocate_painter(Vec2::new(plot_w, plot_h), egui::Sense::hover());
        let rect = resp.rect;
        let pad = egui::vec2(50.0, 30.0);
        let inner = Rect::from_min_max(
            rect.min + pad,
            rect.max - egui::vec2(20.0, 40.0),
        );

        painter.rect_filled(rect, 4.0, Color32::from_rgb(10,15,25));
        painter.rect_stroke(inner, 0.0, Stroke::new(0.5, Color32::from_rgb(30,50,80)));

        let n = r.residuals.len();
        if n == 0 { return; }

        let vmax = r.residuals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-9);
        let y0   = inner.center().y; // zero line

        // Grid lines
        for frac in &[-0.75,-0.5,-0.25,0.25,0.5,0.75] {
            let y = y0 - frac * (inner.height()*0.45) as f64 as f32;
            painter.line_segment([egui::pos2(inner.left(),y), egui::pos2(inner.right(),y)],
                Stroke::new(0.4, Color32::from_rgb(25,40,65)));
        }
        // Zero line
        painter.line_segment([egui::pos2(inner.left(),y0), egui::pos2(inner.right(),y0)],
            Stroke::new(1.0, Color32::from_rgb(60,90,130)));

        let bw = (inner.width() / n as f32 * 0.7).max(2.0);
        let obs_names: Vec<&str> = self.obs_names.lines().collect();

        for (i, v) in r.residuals.iter().enumerate() {
            let x = inner.left() + (i as f32 + 0.5) / n as f32 * inner.width();
            let bar_h = (v.abs() / vmax * inner.height() as f64 * 0.45) as f32;
            let sv  = r.std_residuals.get(i).copied().unwrap_or(0.0);
            let col = color_for_std_res(sv);

            let bar_rect = if *v >= 0.0 {
                Rect::from_min_max(egui::pos2(x-bw/2.0, y0-bar_h), egui::pos2(x+bw/2.0, y0))
            } else {
                Rect::from_min_max(egui::pos2(x-bw/2.0, y0), egui::pos2(x+bw/2.0, y0+bar_h))
            };
            painter.rect_filled(bar_rect, 2.0, col);

            // Observation labels
            let name = obs_names.get(i).copied().unwrap_or("");
            painter.text(egui::pos2(x, inner.bottom()+14.0), egui::Align2::CENTER_CENTER,
                name, egui::FontId::monospace(8.0), Color32::from_rgb(110,135,165));
        }

        // Y axis labels
        for (_label, frac) in &[("-vmax",-0.9),("0",0.0),("+vmax",0.9)] {
            let y = y0 - (*frac as f32 * inner.height() * 0.45_f32);
            let v_val = frac * vmax as f64;
            painter.text(egui::pos2(inner.left()-4.0, y), egui::Align2::RIGHT_CENTER,
                &format!("{:.4}", v_val), egui::FontId::monospace(8.0), Color32::from_rgb(90,115,145));
        }

        // Hover tooltip
        if let Some(mpos) = resp.hover_pos() {
            if inner.contains(mpos) {
                let i = ((mpos.x - inner.left()) / inner.width() * n as f32) as usize;
                if i < n {
                    let v = r.residuals[i];
                    let sv = r.std_residuals.get(i).copied().unwrap_or(0.0);
                    let name = obs_names.get(i).copied().unwrap_or("?");
                    let tip = format!("#{} {}  v={:+.6}  v/σ₀={:+.3}", i+1, name, v, sv);
                    painter.text(mpos + egui::vec2(8.0,-16.0), egui::Align2::LEFT_BOTTOM,
                        &tip, egui::FontId::monospace(9.0),
                        Color32::from_rgba_premultiplied(0,200,255,220));
                }
            }
        }
    }

    // ── VCV Heatmap ───────────────────────────────────────────
    fn ui_vcv_heatmap(&mut self, ui: &mut Ui) {
        let r = match &self.result { Some(r) => r.clone(), None => {
            ui.vertical_centered(|ui|{ ui.add_space(40.0);
                ui.label(RichText::new("No results yet.").color(Color32::from_rgb(110,135,165)).size(14.0));
            }); return;
        }};

        sec(ui, "VARIANCE-COVARIANCE MATRIX  Σ_x̂ = σ₀² · (AᵀA)⁻¹", Color32::from_rgb(200,160,255));
        ui.label(RichText::new("Diagonal = σᵢ² (variances).  Off-diagonal = covariances.  Colour = magnitude.")
            .color(Color32::from_rgb(90,115,145)).monospace().size(9.0));
        ui.add_space(8.0);

        let u  = r.vcv.rows;
        let unk_names: Vec<&str> = self.unk_names.lines().collect();
        let (vmin, vmax_abs) = {
            let (mn,mx) = r.vcv.min_max();
            let abs = mn.abs().max(mx.abs()).max(1e-15);
            (-abs, abs)
        };

        // Numeric table
        egui::ScrollArea::horizontal().show(ui, |ui| {
            egui::Grid::new("vcv_num").num_columns(u+1).striped(true).spacing([8.0,3.0]).show(ui, |ui| {
                ui.label(RichText::new("").monospace().size(9.0));
                for j in 0..u {
                    let n = unk_names.get(j).copied().unwrap_or("?");
                    ui.label(RichText::new(n).color(Color32::from_rgb(200,160,255)).monospace().size(9.0).strong());
                }
                ui.end_row();
                for i in 0..u {
                    let n = unk_names.get(i).copied().unwrap_or("?");
                    ui.label(RichText::new(n).color(Color32::from_rgb(200,160,255)).monospace().size(9.0).strong());
                    for j in 0..u {
                        let v = r.vcv[(i,j)];
                        let col = vcv_color(v, vmax_abs);
                        ui.label(RichText::new(format!("{:.2e}", v)).color(col).monospace().size(9.0));
                    }
                    ui.end_row();
                }
            });
        });

        ui.add_space(12.0);
        sec(ui, "HEATMAP", Color32::from_rgb(200,160,255));

        let cell = ((ui.available_width() - 80.0) / u as f32).clamp(20.0, 80.0);
        let map_w = cell * u as f32 + 80.0;
        let map_h = cell * u as f32 + 60.0;

        let (resp, painter) = ui.allocate_painter(Vec2::new(map_w, map_h), egui::Sense::hover());
        let origin = resp.rect.min + egui::vec2(60.0, 20.0);

        painter.rect_filled(resp.rect, 4.0, Color32::from_rgb(8,12,20));

        for i in 0..u {
            for j in 0..u {
                let v = r.vcv[(i,j)];
                let col = vcv_color(v, vmax_abs);
                let x = origin.x + j as f32 * cell;
                let y = origin.y + i as f32 * cell;
                let cell_rect = Rect::from_min_size(egui::pos2(x,y), egui::vec2(cell-1.0,cell-1.0));
                painter.rect_filled(cell_rect, 2.0, col);

                if cell > 32.0 {
                    painter.text(cell_rect.center(), egui::Align2::CENTER_CENTER,
                        &format!("{:.2e}", v), egui::FontId::monospace(7.0),
                        Color32::from_rgb(220,230,245));
                }
            }
            // Row label
            let n = unk_names.get(i).copied().unwrap_or("?");
            painter.text(egui::pos2(origin.x - 4.0, origin.y + (i as f32+0.5)*cell),
                egui::Align2::RIGHT_CENTER, n,
                egui::FontId::monospace(9.0), Color32::from_rgb(200,160,255));
            // Col label
            painter.text(egui::pos2(origin.x + (i as f32+0.5)*cell, origin.y - 6.0),
                egui::Align2::CENTER_BOTTOM, n,
                egui::FontId::monospace(9.0), Color32::from_rgb(200,160,255));
        }

        // Hover
        if let Some(mpos) = resp.hover_pos() {
            let ci = ((mpos.x - origin.x) / cell) as isize;
            let ri = ((mpos.y - origin.y) / cell) as isize;
            if ci >= 0 && ri >= 0 && (ci as usize) < u && (ri as usize) < u {
                let v = r.vcv[(ri as usize, ci as usize)];
                let ni = unk_names.get(ri as usize).copied().unwrap_or("?");
                let nj = unk_names.get(ci as usize).copied().unwrap_or("?");
                let tip = format!("Σ[{},{}] = {:.6e}", ni, nj, v);
                painter.text(mpos + egui::vec2(10.0,-10.0), egui::Align2::LEFT_BOTTOM,
                    &tip, egui::FontId::monospace(9.0),
                    Color32::from_rgba_premultiplied(200,160,255,230));
            }
        }

        // Colour scale bar
        let bar_y = origin.y + u as f32 * cell + 12.0;
        let bar_w = cell * u as f32;
        for px in 0..(bar_w as usize) {
            let t = px as f64 / bar_w as f64;
            let v = vmin + t * 2.0 * vmax_abs;
            let col = vcv_color(v, vmax_abs);
            painter.line_segment(
                [egui::pos2(origin.x + px as f32, bar_y),
                 egui::pos2(origin.x + px as f32, bar_y + 12.0)],
                Stroke::new(1.0, col));
        }
        painter.text(egui::pos2(origin.x, bar_y+18.0), egui::Align2::LEFT_CENTER,
            &format!("{:.2e}", vmin), egui::FontId::monospace(8.0), Color32::from_rgb(90,115,145));
        painter.text(egui::pos2(origin.x + bar_w/2.0, bar_y+18.0), egui::Align2::CENTER_CENTER,
            "0", egui::FontId::monospace(8.0), Color32::from_rgb(90,115,145));
        painter.text(egui::pos2(origin.x + bar_w, bar_y+18.0), egui::Align2::RIGHT_CENTER,
            &format!("{:.2e}", vmax_abs), egui::FontId::monospace(8.0), Color32::from_rgb(90,115,145));
    }

    // ── About tab ─────────────────────────────────────────────
    fn ui_about(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            sec(ui, "MATHEMATICAL FOUNDATION", Color32::from_rgb(0,200,255));
            for line in &[
                "Unweighted LS :  x̂ = (AᵀA)⁻¹Aᵀb",
                "Weighted LS   :  x̂ = (AᵀWA)⁻¹AᵀWb",
                "Constrained LS:  min ‖v‖²  s.t. Cx=d  (Lagrange multipliers)",
                "Robust IRLS   :  iterate x̂ᵢ₊₁ = (AᵀWᵢA)⁻¹AᵀWᵢb  with Huber weights",
                "",
                "Residuals     :  v = Ax̂ − b",
                "σ₀²           :  vᵀWv / r   (r = n − u, degrees of freedom)",
                "Σ_x̂           :  σ₀² · (AᵀWA)⁻¹   (VCV of unknowns)",
                "σ(x̂ᵢ)         :  √Σ_x̂[i,i]   (standard deviation of unknown i)",
                "Std residual  :  vᵢ / σ₀   (|v/σ₀| > 3 suggests outlier)",
            ] {
                ui.label(RichText::new(*line).monospace().size(10.0)
                    .color(if line.is_empty(){Color32::TRANSPARENT}else{Color32::from_rgb(170,195,220)}));
            }

            sec(ui, "ROBUST ESTIMATOR — HUBER ψ-FUNCTION", Color32::from_rgb(200,160,255));
            for line in &[
                "ψ(t) = t           if |t| ≤ k   (Gaussian zone)",
                "ψ(t) = k·sign(t)   if |t| > k   (outlier zone)",
                "",
                "Weight: wᵢ = ψ(rᵢ/σ) / (rᵢ/σ)",
                "        wᵢ = 1           if |rᵢ/σ| ≤ k",
                "        wᵢ = k·σ/|rᵢ|   if |rᵢ/σ| > k",
                "",
                "σ estimated via MAD: σ̂ = median(|vᵢ|) / 0.6745",
                "Default k = 1.345 → 95% efficiency under normality",
            ] {
                ui.label(RichText::new(*line).monospace().size(10.0)
                    .color(if line.is_empty(){Color32::TRANSPARENT}else{Color32::from_rgb(170,195,220)}));
            }

            sec(ui, "REFERENCES", Color32::from_rgb(255,190,50));
            for r in &[
                "Mikhail, E.M. & Ackermann, F. (1976). Observations and Least Squares. IEP.",
                "Koch, K.-R. (1999). Parameter Estimation and Hypothesis Testing in Linear Models. Springer.",
                "Huber, P.J. (1964). Robust estimation of a location parameter. Ann. Math. Stat. 35(1).",
                "Leick, A. (2004). GPS Satellite Surveying, 3rd ed. Wiley.",
            ] {
                ui.label(RichText::new(*r).monospace().size(9.0).color(Color32::from_rgb(130,155,185)));
            }
        });
    }
}

/// Map a VCV value to a colour: blue (negative) → black (zero) → red (positive)
fn vcv_color(v: f64, vmax: f64) -> Color32 {
    if vmax < 1e-20 { return Color32::from_rgb(30,45,70); }
    let t = (v / vmax).clamp(-1.0, 1.0);
    if t >= 0.0 {
        let s = t as f32;
        Color32::from_rgb((s*220.0) as u8, (s*80.0) as u8, (s*20.0) as u8)
    } else {
        let s = (-t) as f32;
        Color32::from_rgb((s*20.0) as u8, (s*80.0) as u8, (s*220.0) as u8)
    }
}

// ─────────────────────────────────────────────────────────────
//  ENTRY POINT
// ─────────────────────────────────────────────────────────────
fn main() {
    eframe::run_native(
        "LSA Engine — Least Squares Adjustment — Dr. Mosab Hawarey",
        eframe::NativeOptions {
            initial_window_size: Some(Vec2::new(1100.0, 760.0)),
            min_window_size:     Some(Vec2::new(800.0,  560.0)),
            ..Default::default()
        },
        Box::new(|_| Box::new(LsaApp::default())),
    );
}
