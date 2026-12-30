pub use crate::rootfinders::*;
pub use crate::polish::*;
pub use crate::chebyshev::*;

fn g(x: f64) -> Result<f64, std::convert::Infallible> {
    Ok(f(x).unwrap()/(10. + x.powf(6.)))
}

//This is an adversarial function; it has 7 roots, 1 of which is on an end of the interval
//and two which are both very near zero and very near each other.
fn f(x: f64) -> Result<f64, std::convert::Infallible> {
    Ok((x - 2.)*(x + 3.)*(x - 8.)*(x + 1E-4)*(x - 1E-5)*(x + 1.)*(x + 10.0))
}

fn df(x: f64) -> Result<f64, std::convert::Infallible> {
    // From Wolfram Alpha
    Ok(7.*(0.00617137 + 137.153*x + 166.279*x.powi(2) - 100.576*x.powi(3) - 57.8569*x.powi(4) + 3.42865*x.powi(5) + x.powi(6)))
}

fn h(x: f64) -> Result<f64, std::convert::Infallible> {
    Ok((x - 0.5)*(x - 1.0)*(x + 1.0)*(x +  0.5))
}

fn q(x: f64) -> Result<f64, std::convert::Infallible> {
    Ok((x.powf(x) - x.powi(2))*(x - 3.).powi(3))
}

fn failing(_: f64) -> Result<f64, ChebError> {
    Err(ChebError::Function(format!("Failing function.")))
}

#[test]
fn test_newton_polish() {
    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(4.*(x - 3.)*(x - 2.)) };
    let df = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(8.*x - 20.0) };

    let x0 = 3.1;
    let result = newton_polish(&f, &df, x0, 1000, 1e-12);
    assert!(result.is_ok());
    assert!((result.unwrap() - 3.0) < 1e-12);
    assert!(newton_polish(&failing, &failing, x0, 1000, 1e-12).is_err());
}

#[test]
fn test_secant_polish() {
    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(4.*(x - 3.)*(x - 2.)) };

    let x0 = 3.1;
    let result = secant_polish(&f, x0, 1000, 1e-12);

    // Ensure doesn't fail and is correct
    assert!(result.is_ok());
    assert!((result.unwrap() - 3.0) < 1e-12);
    // Ensure failing f(x) propagates
    assert!(secant_polish(&failing, x0, 1000, 1e-12).is_err());
    // Ensure bad iter_max errors
    assert!(secant_polish(&f, x0, 0, 1e-12).is_err());
    // Ensure bad delta errors
    assert!(secant_polish(&f, x0, 1000, -1.0).is_err());

}

#[test]
fn test_illinois_polish() {
    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(4.*(x - 3.)*(x - 2.)) };

    let x0 = 3.1;
    let result = illinois_polish(&f, x0, 1000, 1e-10, 1e-12);

    // Ensure doesn't fail and is correct
    assert!(result.is_ok());
    assert!((result.unwrap() - 3.0) < 1e-12);
    // Ensure failing f(x) propagates
    assert!(illinois_polish(&failing, x0, 1000, 1e-10, 1e-12).is_err());
    // Ensure bad iter_max errors
    assert!(illinois_polish(&f, x0, 0, 1e-10, 1e-12).is_err());
    // Ensure bad delta errors
    assert!(illinois_polish(&f, x0, 1000, 1e-10, -1.0).is_err());
}


#[test]
fn test_frobenius_matrix_inputs() {
    // empty coefficients can't be used to make a matrix
    let a = DVector::from(vec![]);
    assert!(chebyshev_frobenius_matrix(a).is_err());

    // constant functions don't have a companion matrix - no roots
    let b = DVector::from(vec![1.0]);
    assert!(chebyshev_frobenius_matrix(b).is_err());

    // trailing zeros should cause divide by zero error
    let c = DVector::from(vec![1.0, 2.0, 0.0]);
    assert!(chebyshev_frobenius_matrix(c).is_err());

    // minimum Ok example is two nonzero elements
    let d = DVector::from(vec![1.0, 2.0]);
    assert!(chebyshev_frobenius_matrix(d).is_ok());

    let e = DVector::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert!(chebyshev_frobenius_matrix(e).is_ok());
}

#[test]
fn test_monomial_frobenius_matrix_inputs() {
    // empty coefficients can't be used to make a matrix
    let a = DVector::from(vec![]);
    assert!(monomial_frobenius_matrix(a).is_err());

    // constant functions don't have a companion matrix - no roots
    let b = DVector::from(vec![1.0]);
    assert!(monomial_frobenius_matrix(b).is_err());

    // minimum Ok example is two nonzero elements
    let d = DVector::from(vec![1.0, 2.0]);
    assert!(monomial_frobenius_matrix(d).is_ok());

    let e = DVector::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert!(monomial_frobenius_matrix(e).is_ok());
}

#[test]
fn test_approximate() {
    let a = -5.0;
    let b = 5.0;
    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x.powi(4) + 4.2*x.powi(3) - 1.8*x.powi(2) - 13.*x + 9.6) };
    let N0 = 2;
    let epsilon = 1e-6;
    let N_max = 512;
    let error_calc = ErrorCalc::Absolute;
    let (a_1, error, _) = chebyshev_adaptive(&f, a, b, N0, epsilon, N_max, error_calc).unwrap();    

    for x_test in vec![-5.0, -4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0].into_iter() {
        assert!((chebyshev_approximate(a_1.clone(), a, b, x_test).unwrap() - f(x_test).unwrap() ).abs() < epsilon);
    }
    assert!(error < epsilon);
}

#[test]
fn test_chebyshev_adaptive_and_term_truncation() {
    let a = -5.0;
    let b = 5.0;
    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x.powi(4) + 4.2*x.powi(3) - 1.8*x.powi(2) - 13.*x + 9.6) };
    let N0 = 2;
    let epsilon = 1e-6;
    let N_max = 512;
    let error_calc = ErrorCalc::Absolute;
    let (a_1, error, _) = chebyshev_adaptive(&f, a, b, N0, epsilon, N_max, error_calc).unwrap();

    assert!(chebyshev_adaptive(&failing, a, b, N0, epsilon, N_max, error_calc).is_err());

    let x1 = 0.25;
    let fx_approx = chebyshev_approximate(a_1.clone(), a, b, x1).unwrap();
    let fx = f(x1).unwrap();
    // Error between f(x) and ~f(x) must be < epsilon 
    assert!((fx_approx - fx).abs() < epsilon);
    // Output error must be less than input error
    assert!(error < epsilon);

    for a in a_1.clone().iter() {
        println!("{}", a);
    }
    let a_2 = truncate_chebyshev_coefficients(a_1.clone()).unwrap();
        for a in a_2.clone().iter() {
        println!("{}", a);
    }
    // truncation should remove terms in this case - doubling degree goes higher than degree of f
    assert!(a_2.clone().len() < a_1.len());
    // a_2 after truncation should be as long as degree of f + 1 if f is polynomial
    assert!(a_2.len() == 5);
}

#[test]
fn test_chebyshev_subdivision() {

    let f = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(((x - 0.5)/1e-6).tanh())};
    let intervals = vec![(0.0, 1.0)];
    let N0 = 1;
    let N_max = 2048;
    let epsilon = 1e-5;
    let interval_limit = 1e-10;
    let error_calc = ErrorCalc::Relative;

    // Ensure Chebyshev correctly subdivides for step function
    let (output_intervals, _, _) = chebyshev_subdivide(&f, intervals, N0, epsilon, N_max, interval_limit, error_calc).unwrap();
    assert!(output_intervals.len() > 1);

    // Ensure it returns error for zero-width interval
    assert!(chebyshev_subdivide(&f, vec![(0.0, 0.0)], N0, epsilon, N_max, interval_limit, error_calc).is_err());

    // Ensure it returns error for N0 == 0
    assert!(chebyshev_subdivide(&f, vec![(0.0, 1.0)], 0, epsilon, N_max, interval_limit, error_calc).is_err());

    // Ensure it returns error for N_max < N0
    assert!(chebyshev_subdivide(&f, vec![(0.0, 1.0)], 2, epsilon, 1, interval_limit, error_calc).is_err());

    // Ensure it returns error for bad interval limit
    assert!(chebyshev_subdivide(&f, vec![(0.0, 1.0)], 2, epsilon, 4, -1.0, error_calc).is_err());

    // Ensure it fails for failing function
    assert!(chebyshev_subdivide(&failing, vec![(0.0, 1.0)], N0, epsilon, N_max, interval_limit, error_calc).is_err());
}

#[test]
fn test_lobatto_grid() {
    let a = 0.0;
    let b = 1.0;
    let N = 5;
    let grid = lobatto_grid(a, b, N).unwrap();

    // Lobatto grid has N + 1 points
    assert!(grid.len() == N + 1);

    // Lobatto grid cannot be constructed with an invalid interval
    assert!(lobatto_grid(0.0, 0.0, N).is_err());
    assert!(lobatto_grid(0.0, -1.0, N).is_err());

    // Lobatto grid cannot be degree 0 or lower
    assert!(lobatto_grid(a, b, 0).is_err());

    // Lobatto grid endpoints should be interval endpoints
    assert!(grid.clone()[0] == b);
    assert!(*grid.last().unwrap() == a);
}

#[test]
fn dynamic_range() {
    let a = 0.0;
    let b = 8.5;
    let mut config = Config::default();
    config.epsilon = 1e-3;
    config.delta = 1e-9;
    config.error_calc = ErrorCalc::Relative;
    let mut roots = find_roots(&q, vec![(a, b)], config).unwrap();
    roots.sort_by(|a, b| a.total_cmp(b));

    let mut roots_polished = vec![];
    for &root in roots.iter() {
        let new_root = secant_polish(&q, root, 1000, config.delta).unwrap();
        roots_polished.push(new_root);
        println!("{} -> {}", root, new_root);
    }
    assert!((roots_polished[0] - 1.0).abs() < config.epsilon);
    assert!((roots_polished.last().unwrap() - 3.0).abs() < config.epsilon);
}

#[test]
fn test_roots_near_boundaries() {
    let a = -1.0;
    let b = 1.0;
    let config = Config::default();

    let mut roots = find_roots(&h, vec![(a, -0.5), (-0.5, 0.5), (0.5, b)], config).unwrap();
    roots.sort_by(|a, b| a.total_cmp(b));
    
    for root in roots.iter() {
        println!("Boundary Root: {}", root);
    }
    
    assert!((roots.last().unwrap() - 1.0).abs() < config.epsilon);
    assert!((roots[0] + 1.0).abs() < config.epsilon, "Root {} should be ~-1 with epsilon={}", roots[0], config.epsilon);
}

#[test]
fn test_rootfinding_with_newton() {

    let a = -10.;
    let b = 10.;
    let config = Config::default();

    let roots = find_roots_piecewise_with_newton_polishing(&g, &f, &df, vec![(a, -2E-4), (-2E-4, 0.0), (0.0, 2E-5), (2E-5, b)], config).unwrap();
    let num_roots = roots.len();

    println!("Identified {} roots.", num_roots);
    for root in roots.iter() {
        println!("Root: {}", root);
    }
    println!("Sum of roots found: {}; Expected value: {}", roots.iter().sum::<f64>(), -4.00009);
    assert_eq!(7, num_roots, "Rootfinder should find 7 roots. It found {}", num_roots);
    assert!((roots.iter().sum::<f64>() - -4.00009).powf(2.) < 0.01, "Sum of all roots should be -4.00009. Rootfinder found {}", roots.iter().sum::<f64>());
}


#[test]
fn test_rootfinding_with_secant() {
    let a = -10.;
    let b = 10.01;
    let config = Config::default();

    let roots = find_roots_piecewise_with_secant_polishing(&g, &f, vec![(a, -2E-4), (-2E-4, 0.0), (0.0, 2E-5), (2E-5, b)], config).unwrap();
    let num_roots = roots.len();

    println!("Identified {} roots.", num_roots);
    for root in roots.iter() {
        println!("Root: {}", root);
    }
    println!("Sum of roots found: {}; Expected value: {}", roots.iter().sum::<f64>(), -4.00009);
    assert_eq!(7, num_roots, "Rootfinder should find 7 roots. It found {}", num_roots);
    assert!((roots.iter().sum::<f64>() - -4.00009).powf(2.) < 0.01, "Sum of all roots should be -4.00009. Rootfinder found {}", roots.iter().sum::<f64>());
}

#[test]
fn test_rootfinding_with_illinois() {
    let a = -10.;
    let b = 10.01;
    let config = Config::default();

    let roots = find_roots_with_illinois_polishing(&g, &f, a, b, config).unwrap();
    let num_roots = roots.len();

    println!("Identified {} roots.", num_roots);
    for root in roots.iter() {
        println!("Root: {}", root);
    }
    println!("Sum of roots found: {}; Expected value: {}", roots.iter().sum::<f64>(), -4.00009);
    assert_eq!(7, num_roots, "Rootfinder should find 7 roots. It found {}", num_roots);
    assert!((roots.iter().sum::<f64>() - -4.00009).powf(2.) < 0.01, "Sum of all roots should be -4.00009. Rootfinder found {}", roots.iter().sum::<f64>());
}

#[test]
fn test_polynom() {

    let q = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x.powi(4) + 4.2*x.powi(3) - 1.8*x.powi(2) - 13.*x + 9.6)};
    let dq = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(4.*x*(x*(x + 3.15) - 0.9) - 13.)};
    let c_j: Vec<f64> = vec![1., 4.2, -1.8, -13., 9.6];

    let mut roots = real_polynomial_roots(c_j.clone(), 1e-8).unwrap();

    for root in roots.iter() {
        println!("{}", root)
    }

    let true_roots = vec![-3.2, -3., 1., 1.];

    assert!(roots.len() == true_roots.len());

    roots.sort_by(|a, b| a.total_cmp(b));

    for (root, true_root) in roots.iter().zip(&true_roots) {
        let polished_root_newton = newton_polish(&q, &dq, *root, 10000, 10.*f64::EPSILON).unwrap();
        let polished_root_secant = secant_polish(&q, *root, 10000, 10.*f64::EPSILON).unwrap();
        assert!((polished_root_newton - true_root).abs() < 1e-14);
        assert!((polished_root_secant - true_root).abs() < 1e-14);
    }
}

#[test]
fn test_polynom_inputs() {
    let c = vec![1., 0.0];
    let roots = real_polynomial_roots(c, 1e-9).unwrap();
    for root in roots.into_iter() {
        println!("{}", root);
        assert!(root < f64::EPSILON);
    }
    let d = vec![1.0];
    assert!(real_polynomial_roots(d, 1e-9).unwrap().is_empty());
    let e = vec![1.0, 2.0, 3.0];
    assert!(real_polynomial_roots(e, -1.0).is_err());
    let f = vec![5.0, 5.0];
    assert!(real_polynomial_roots(f, 1e-9).unwrap()[0] == -1.0);
}

#[test]
fn test_rootfinders() {
    let q = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x.powi(4) + 4.2*x.powi(3) - 1.8*x.powi(2) - 13.*x + 9.6)};
    let dq = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(4.*x*(x*(x + 3.15) - 0.9) - 13.)};
    let c_j: Vec<f64> = vec![1., 4.2, -1.8, -13., 9.6];

    let a = -4.0;
    let b = 4.0;
    let config = Config::default();
    let intervals = vec![(-4.0, 0.0), (0.0, 4.0)];
    let roots_1 = real_polynomial_roots(c_j, config.complex_threshold).unwrap();
    let roots_2 = find_roots(&q, intervals.clone(), config).unwrap();
    let roots_3 = find_roots_with_newton_polishing(&q, &q, &dq, a, b, config).unwrap();
    let roots_4 = find_roots_with_secant_polishing(&q, &q, a, b, config).unwrap();
    let roots_5 = find_roots_piecewise_with_newton_polishing(&q, &q, &dq, intervals.clone(), config).unwrap();
    let roots_6 = find_roots_piecewise_with_secant_polishing(&q, &q, intervals.clone(), config).unwrap();
    let roots_7 = find_roots_with_illinois_polishing(&q, &q, a, b, config).unwrap();

    assert!((roots_1[0] + 3.2).abs() < config.epsilon);
    assert!((roots_2[0] + 3.2).abs() < config.epsilon);
    assert!((roots_3[0] + 3.2).abs() < config.epsilon);
    assert!((roots_4[0] + 3.2).abs() < config.epsilon);
    assert!((roots_5[0] + 3.2).abs() < config.epsilon);
    assert!((roots_6[0] + 3.2).abs() < config.epsilon);
    assert!((roots_7[0] + 3.2).abs() < config.epsilon);

    assert!(find_roots(&failing, intervals.clone(), config).is_err());
    assert!(find_roots_with_newton_polishing(&failing, &failing, &failing, a, b, config).is_err());
    assert!(find_roots_with_secant_polishing(&failing, &failing, a, b, config).is_err());
    assert!(find_roots_piecewise_with_newton_polishing(&failing, &failing, &failing, intervals.clone(), config).is_err());
    assert!(find_roots_piecewise_with_secant_polishing(&failing, &failing, intervals.clone(), config).is_err());
    assert!(find_roots_with_illinois_polishing(&failing, &failing, a, b, config).is_err());
}

#[test]
fn test_hyberr_and_config_new() {
    assert_eq!(hyberr(1.0, 1.0), 0.0);
    assert_eq!(hyberr(0.0, 0.0), 0.0);
    assert!((hyberr(1e-6, 0.0) - 1e-6).abs() < f64::EPSILON);
    assert!((hyberr(101.0, 100.0) - 1.0 / 101.0).abs() < 1e-15);

    let default_cfg = Config::default();
    let new_cfg = Config::new(
        default_cfg.epsilon,
        default_cfg.delta,
        default_cfg.N0,
        default_cfg.N_max,
        default_cfg.complex_threshold,
        default_cfg.far_from_zero,
        default_cfg.interval_limit,
        default_cfg.error_calc,
    );
    assert_eq!(new_cfg.epsilon, default_cfg.epsilon);
    assert_eq!(new_cfg.delta, default_cfg.delta);
    assert_eq!(new_cfg.N0, default_cfg.N0);
    assert_eq!(new_cfg.N_max, default_cfg.N_max);
    assert_eq!(new_cfg.complex_threshold, default_cfg.complex_threshold);
    assert_eq!(new_cfg.far_from_zero, default_cfg.far_from_zero);
    assert_eq!(new_cfg.interval_limit, default_cfg.interval_limit);
    assert!(matches!(new_cfg.error_calc, ErrorCalc::Absolute));
}

#[test]
fn test_matrix_and_truncation_edge_cases() {
    // Non-finite and zero-leading coefficients for monomial_frobenius_matrix
    assert!(matches!(
        monomial_frobenius_matrix(DVector::from(vec![1.0, f64::NAN, 2.0])),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        monomial_frobenius_matrix(DVector::from(vec![1.0, f64::INFINITY])),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        monomial_frobenius_matrix(DVector::from(vec![0.0, 1.0, 2.0])),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));

    // Verify eigenvalues of monomial_frobenius_matrix for 2(x - 2)(x - 3) = 2x^2 - 10x + 12
    let m = monomial_frobenius_matrix(DVector::from(vec![2.0, -10.0, 12.0])).unwrap();
    let mut eigs: Vec<f64> = m.complex_eigenvalues().iter().map(|c| c.re).collect();
    eigs.sort_by(f64::total_cmp);
    assert!((eigs[0] - 2.0).abs() < 1e-12);
    assert!((eigs[1] - 3.0).abs() < 1e-12);

    // N == 1 with zero leading Chebyshev coefficient
    assert!(matches!(
        chebyshev_frobenius_matrix(DVector::from(vec![1.0, 0.0])),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    let m1 = chebyshev_frobenius_matrix(DVector::from(vec![1.0, 2.0])).unwrap();
    assert_eq!(m1.shape(), (1, 1));
    assert!((m1[(0, 0)] + 0.5).abs() < 1e-15);

    // Empty coefficients for chebyshev_approximate
    assert!(matches!(
        chebyshev_approximate(DVector::from(vec![]), 0.0, 1.0, 0.5),
        Err(ChebError::Input(InputProblem::EmptyCoefficients))
    ));

    // All-zero coefficients in truncate_chebyshev_coefficients
    let zeros = DVector::from(vec![0.0, 0.0, 0.0]);
    let truncated = truncate_chebyshev_coefficients(zeros.clone()).unwrap();
    assert_eq!(truncated, zeros);
}

#[test]
fn test_chebyshev_adaptive_and_subdivide_edge_cases() {
    let linear = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(2.0 * x - 1.0) };
    let zero_fn = |_x: f64| -> Result<f64, std::convert::Infallible> { Ok(0.0) };

    // Invalid epsilon, N0, N_max
    assert!(matches!(
        chebyshev_adaptive(&linear, 0.0, 1.0, 2, 0.0, 16, ErrorCalc::Absolute),
        Err(ChebError::Input(InputProblem::EpsilonInvalid(_)))
    ));
    assert!(matches!(
        chebyshev_adaptive(&linear, 0.0, 1.0, 2, -1e-6, 16, ErrorCalc::Absolute),
        Err(ChebError::Input(InputProblem::EpsilonInvalid(_)))
    ));
    assert!(matches!(
        chebyshev_adaptive(&linear, 0.0, 1.0, 0, 1e-6, 16, ErrorCalc::Absolute),
        Err(ChebError::Input(InputProblem::InitialDegreeInvalid(0)))
    ));
    assert!(matches!(
        chebyshev_adaptive(&linear, 0.0, 1.0, 4, 1e-6, 2, ErrorCalc::Absolute),
        Err(ChebError::Input(InputProblem::MaxDegreeInvalid(2)))
    ));

    // Zero function hits absolute_error == 0.0 off-grid check AND norm == 0.0 branch in Relative mode
    let (coeffs, err, _) = chebyshev_adaptive(&zero_fn, -1.0, 1.0, 1, 1e-6, 16, ErrorCalc::Relative).unwrap();
    assert!(err < 1e-6);
    assert!(coeffs.iter().all(|&c| c == 0.0));

    // Function equal to 0 on N=1 and N=2 Lobatto grids on [0, 2] triggers off-grid error check
    let cubic_zero_on_grid = |x: f64| -> Result<f64, std::convert::Infallible> {
        Ok(x * (x - 1.0) * (x - 2.0))
    };
    let (p_coeffs, p_err, _) = chebyshev_adaptive(&cubic_zero_on_grid, 0.0, 2.0, 1, 1e-6, 32, ErrorCalc::Absolute).unwrap();
    assert!(p_err < 1e-6);
    assert!((chebyshev_approximate(p_coeffs, 0.0, 2.0, 0.25).unwrap() - cubic_zero_on_grid(0.25).unwrap()).abs() < 1e-6);

    // Off-grid evaluation error propagation
    let fail_off_grid = |x: f64| -> Result<f64, ChebError> {
        if x == 0.0 || x == 1.0 || x == 2.0 {
            Ok(0.0)
        } else {
            Err(ChebError::Function("off-grid failure".into()))
        }
    };
    assert!(matches!(
        chebyshev_adaptive(&fail_off_grid, 0.0, 2.0, 1, 1e-6, 16, ErrorCalc::Absolute),
        Err(ChebError::Function(_))
    ));

    // Discontinuous function hits IntervalLimitReached via recursive subdivision
    let step = |x: f64| -> Result<f64, std::convert::Infallible> {
        Ok(if x < 0.5 { -1.0 } else { 1.0 })
    };
    assert!(matches!(
        chebyshev_subdivide(&step, vec![(0.0, 1.0)], 2, 1e-6, 8, 1e-2, ErrorCalc::Absolute),
        Err(ChebError::Numeric(NumericProblem::IntervalLimitReached(_)))
    ));

    // Subdividing a 1-ULP interval hits IntervalTooSmall when interval_limit is tiny
    let a = 1.0_f64;
    let b = a + f64::EPSILON;
    let oscillate_calls = std::cell::Cell::new(0usize);
    let tiny_oscillate = |_x: f64| -> Result<f64, std::convert::Infallible> {
        let c = oscillate_calls.get() + 1;
        oscillate_calls.set(c);
        Ok(if c <= 3 { 1.0 } else { -1.0 })
    };
    let tiny_res = chebyshev_subdivide(&tiny_oscillate, vec![(a, b)], 2, 1e-6, 4, f64::MIN_POSITIVE, ErrorCalc::Absolute);
    assert!(
        matches!(tiny_res, Err(ChebError::Numeric(NumericProblem::IntervalTooSmall(_)))),
        "expected IntervalTooSmall, got {:?}",
        tiny_res
    );
}

#[test]
fn test_polish_edge_cases() {
    let linear = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x - 3.0) };
    let dlinear = |_x: f64| -> Result<f64, std::convert::Infallible> { Ok(1.0) };
    let quad = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x * x - 1.0) };
    let dquad = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(2.0 * x) };
    let inf_fn = |_x: f64| -> Result<f64, std::convert::Infallible> { Ok(f64::INFINITY) };
    let no_root = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x * x + 1.0) };

    // newton_polish edge cases
    assert!(matches!(
        newton_polish(&linear, &dlinear, f64::NAN, 10, 1e-9),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        newton_polish(&linear, &dlinear, 2.0, 10, 0.0),
        Err(ChebError::Input(InputProblem::DeltaInvalid(_)))
    ));
    assert!(matches!(
        newton_polish(&quad, &dquad, 0.0, 10, 1e-9),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    let linear_err = |x: f64| -> Result<f64, ChebError> { Ok(x - 3.0) };
    let dlinear_err = |_x: f64| -> Result<f64, ChebError> { Ok(1.0) };
    assert!(matches!(
        newton_polish(&linear_err, &failing, 2.0, 10, 1e-9),
        Err(ChebError::Function(_))
    ));
    assert!(matches!(
        newton_polish(&failing, &dlinear_err, 2.0, 10, 1e-9),
        Err(ChebError::Function(_))
    ));
    assert!(matches!(
        newton_polish(&quad, &dquad, 100.0, 1, 1e-12),
        Err(ChebError::NotConverged(NotConvergedInfo { function_name: "newton_polish", .. }))
    ));

    // secant_polish edge cases
    assert!(matches!(
        secant_polish(&linear, f64::INFINITY, 10, 1e-9),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    // Early return when f(x2) is already within delta of 0
    assert!((secant_polish(&linear, 3.0, 10, 1e-6).unwrap() - 3.0).abs() < 1e-5);
    // f1 failing after f2 succeeds
    let fail_at_x0 = |x: f64| -> Result<f64, ChebError> {
        if x == 10.0 {
            Err(ChebError::Function("f1 failed".into()))
        } else {
            Ok(x - 3.0)
        }
    };
    assert!(matches!(
        secant_polish(&fail_at_x0, 10.0, 10, 1e-9),
        Err(ChebError::Function(_))
    ));
    assert!(matches!(
        secant_polish(&quad, 100.0, 1, 1e-12),
        Err(ChebError::NotConverged(NotConvergedInfo { function_name: "secant_polish", .. }))
    ));

    // illinois_polish edge cases
    assert!(matches!(
        illinois_polish(&linear, f64::NAN, 10, 1e-6, 1e-9),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        illinois_polish(&linear, 2.0, 10, 0.0, 1e-9),
        Err(ChebError::Input(InputProblem::EpsilonInvalid(_)))
    ));
    assert!(matches!(
        illinois_polish(&inf_fn, 2.0, 10, 0.1, 1e-9),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        illinois_polish(&no_root, 2.0, 2, 0.1, 1e-9),
        Err(ChebError::NotConverged(NotConvergedInfo { function_name: "illinois_polish bracket expansion", .. }))
    ));
    // Main loop NotConverged after bracket found
    assert!(matches!(
        illinois_polish(&quad, 1.4, 1, 0.5, 1e-12),
        Err(ChebError::NotConverged(NotConvergedInfo { function_name: "illinois_polish", .. }))
    ));
    // Exact root on left endpoint (x1 = x0 - dx) and right endpoint (x2 = x0 + dx)
    assert!((illinois_polish(&linear, 3.5, 10, 0.5, 1e-12).unwrap() - 3.0).abs() < f64::EPSILON);
    assert!((illinois_polish(&linear, 2.5, 10, 0.5, 1e-12).unwrap() - 3.0).abs() < f64::EPSILON);
    // Exact root at midpoint x3 on first secant step (symmetric bracket around root)
    assert!((illinois_polish(&linear, 3.0, 10, 0.5, 1e-12).unwrap() - 3.0).abs() < f64::EPSILON);
    // Fail on f2 during bracket expansion (x1 < x0 succeeds, x2 > x0 fails)
    let fail_right = |x: f64| -> Result<f64, ChebError> {
        if x > 2.0 {
            Err(ChebError::Function("right failed".into()))
        } else {
            Ok(x - 3.0)
        }
    };
    assert!(matches!(
        illinois_polish(&fail_right, 2.0, 10, 0.5, 1e-9),
        Err(ChebError::Function(_))
    ));
    // Fail after bracket loop (succeed first two calls, fail on third)
    let calls = std::cell::Cell::new(0usize);
    let fail_after_bracket = |x: f64| -> Result<f64, ChebError> {
        let c = calls.get() + 1;
        calls.set(c);
        if c >= 3 {
            Err(ChebError::Function("post-bracket failure".into()))
        } else {
            Ok(x - 3.0)
        }
    };
    assert!(matches!(
        illinois_polish(&fail_after_bracket, 2.9, 10, 0.5, 1e-9),
        Err(ChebError::Function(_))
    ));
    let calls_f2 = std::cell::Cell::new(0usize);
    let fail_on_f2_post = |x: f64| -> Result<f64, ChebError> {
        let c = calls_f2.get() + 1;
        calls_f2.set(c);
        if c >= 4 {
            Err(ChebError::Function("post-bracket f2 failure".into()))
        } else {
            Ok(x - 3.0)
        }
    };
    assert!(matches!(
        illinois_polish(&fail_on_f2_post, 2.9, 10, 0.5, 1e-9),
        Err(ChebError::Function(_))
    ));
    let calls_f3 = std::cell::Cell::new(0usize);
    let fail_on_f3_post = |x: f64| -> Result<f64, ChebError> {
        let c = calls_f3.get() + 1;
        calls_f3.set(c);
        if c >= 5 {
            Err(ChebError::Function("post-bracket f3 failure".into()))
        } else {
            Ok(x - 3.0)
        }
    };
    assert!(matches!(
        illinois_polish(&fail_on_f3_post, 2.9, 10, 0.5, 1e-9),
        Err(ChebError::Function(_))
    ));
}

#[test]
fn test_rootfinders_validation_and_edge_cases() {
    let linear = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x - 0.5) };
    let constant = |_x: f64| -> Result<f64, std::convert::Infallible> { Ok(5.0) };
    let zero_fn = |_x: f64| -> Result<f64, std::convert::Infallible> { Ok(0.0) };
    let positive_far = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(x * x + 10.0) };
    let negative_far = |x: f64| -> Result<f64, std::convert::Infallible> { Ok(-x * x - 10.0) };

    let mut cfg = Config::default();
    cfg.N0 = 0;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::InitialDegreeInvalid(0)))
    ));

    let mut cfg = Config::default();
    cfg.N_max = cfg.N0;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::MaxDegreeInvalid(_)))
    ));

    let mut cfg = Config::default();
    cfg.complex_threshold = -1.0;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::ComplexThresholdInvalid(_)))
    ));
    cfg.complex_threshold = f64::NAN;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::ComplexThresholdInvalid(_)))
    ));

    let mut cfg = Config::default();
    cfg.interval_limit = 0.0;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::IntervalLimitInvalid(_)))
    ));
    cfg.interval_limit = f64::INFINITY;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::IntervalLimitInvalid(_)))
    ));

    let mut cfg = Config::default();
    cfg.far_from_zero = 0.0;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::FarFromZeroInvalid(_)))
    ));
    cfg.far_from_zero = f64::NAN;
    assert!(matches!(
        find_roots(&linear, vec![(0.0, 1.0)], cfg),
        Err(ChebError::Input(InputProblem::FarFromZeroInvalid(_)))
    ));

    let cfg = Config::default();
    assert!(matches!(
        find_roots(&linear, vec![], cfg),
        Err(ChebError::Input(InputProblem::EmptyIntervals))
    ));
    assert!(matches!(
        find_roots(&linear, vec![(1.0, 0.0)], cfg),
        Err(ChebError::Input(InputProblem::IntervalInvalid(_)))
    ));
    assert!(matches!(
        find_roots_piecewise_with_newton_polishing(&linear, &linear, &constant, vec![], cfg),
        Err(ChebError::Input(InputProblem::EmptyIntervals))
    ));
    assert!(matches!(
        find_roots_piecewise_with_secant_polishing(&linear, &linear, vec![], cfg),
        Err(ChebError::Input(InputProblem::EmptyIntervals))
    ));
    assert!(matches!(
        find_roots_piecewise_with_secant_polishing(&linear, &linear, vec![(1.0, 0.0)], cfg),
        Err(ChebError::Input(InputProblem::IntervalInvalid(_)))
    ));

    // Constant, zero, and far_from_zero intervals return empty roots
    assert!(find_roots(&constant, vec![(0.0, 1.0)], cfg).unwrap().is_empty());
    assert!(find_roots(&zero_fn, vec![(0.0, 1.0)], cfg).unwrap().is_empty());

    let mut far_cfg = Config::default();
    far_cfg.far_from_zero = 5.0;
    assert!(find_roots(&positive_far, vec![(-1.0, 1.0)], far_cfg).unwrap().is_empty());
    assert!(find_roots(&negative_far, vec![(-1.0, 1.0)], far_cfg).unwrap().is_empty());

    // real_polynomial_roots edge cases
    assert!(matches!(
        real_polynomial_roots(vec![], 1e-6),
        Err(ChebError::Input(InputProblem::PolynomialDegreeTooLow))
    ));
    assert!(matches!(
        real_polynomial_roots(vec![1.0, f64::NAN, 1.0], 1e-6),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(matches!(
        real_polynomial_roots(vec![0.0, 1.0, 2.0], 1e-6),
        Err(ChebError::Numeric(NumericProblem::NonFinite))
    ));
    assert!(real_polynomial_roots(vec![1.0, 0.0, 1.0], 1e-6).unwrap().is_empty());

    let cubic_roots = real_polynomial_roots(vec![1.0, -6.0, 11.0, -6.0], 1e-6).unwrap();
    assert_eq!(cubic_roots.len(), 3);
    assert!((cubic_roots[0] - 1.0).abs() < 1e-12);
    assert!((cubic_roots[1] - 2.0).abs() < 1e-12);
    assert!((cubic_roots[2] - 3.0).abs() < 1e-12);
}