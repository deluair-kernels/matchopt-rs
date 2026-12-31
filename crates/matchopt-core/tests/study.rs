use matchopt_core::*;
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7, "{a} != {b}")
}
#[test]
fn sparse_flow_prioritizes_count() {
    let t = [1, 1, 0, 0];
    let edges = [(0, 2, 0.), (0, 3, 100.), (1, 2, 100.)].map(|(treated, control, cost)| Edge {
        treated,
        control,
        cost,
    });
    let out = optimal(&t, &edges, Mode::Pair).unwrap();
    assert_eq!(out.len(), 2);
    close(out.iter().map(|e| e.cost).sum(), 200.);
    assert!(optimal(&t, &edges[..2], Mode::Full).is_err());
}
#[test]
fn full_can_use_more_edges_than_larger_arm() {
    let t = [0, 0, 0, 1, 1, 1];
    let d = Design::new(&[0., 1., 10., 0., 10., 11.], 1).unwrap();
    let e = candidates(d, &t, Metric::Euclidean, Restrictions::default()).unwrap();
    let out = optimal(&t, &e, Mode::Full).unwrap();
    assert_eq!(out.len(), 4);
    close(out.iter().map(|e| e.cost).sum(), 2.);
}
#[test]
fn exact_and_inclusive_caliper() {
    let d = Design::new(&[0., 1., 2., 3.], 1).unwrap();
    let edges = candidates(
        d,
        &[0, 1, 0, 1],
        Metric::Propensity,
        Restrictions {
            strata: Some(&[1, 1, 2, 2]),
            scores: Some((&[0., 0.25, 0.25, 0.75], Some(0.25))),
        },
    )
    .unwrap();
    assert_eq!(edges.len(), 1);
    close(edges[0].cost, 0.25);
}
#[test]
fn singular_covariance() {
    let d = Design::new(&[0., 0., 1., 2., 2., 4.], 2).unwrap();
    let e = candidates(d, &[0, 1, 0], Metric::Mahalanobis, Restrictions::default()).unwrap();
    for a in e {
        close(a.cost, 1.)
    }
}
#[test]
fn cardinality_excludes_outlier() {
    let d = Design::new(&[0., 1., 2., 0., 1., 90.], 1).unwrap();
    assert_eq!(
        cardinality(d, &[0, 0, 0, 1, 1, 1], &[0.]).unwrap(),
        [0, 1, 3, 4]
    );
}
#[test]
fn cem_boundaries() {
    let d = Design::new(&[0., 1., 1., 2.], 1).unwrap();
    let c = cem(d, &[1, 0, 1, 0], &[vec![1.]]).unwrap();
    assert_eq!(c.weights, [0., 0.5, 1., 0.5]);
    assert_eq!(c.strata[0], None);
}
#[test]
fn tied_ecdf_and_ess() {
    let d = Design::new(&[0., 1., 0., 1.], 1).unwrap();
    let b = audit(d, &[0, 0, 1, 1], &[1., 1., 3., 1.]).unwrap()[0];
    close(b.ess[0], 1.6);
    close(b.ks, 0.25);
    close(b.ecdf_mean, 0.125);
    close(b.smd, -0.25 / 0.5f64.sqrt());
    close(b.variance_ratio, 1.);
}
#[test]
fn projected_cdf() {
    let d = Design::new(&[0., 0., 4., 1., 3.], 1).unwrap();
    let t = [0, 0, 0, 1, 1];
    let w = energy(d, &t, 0., 1e-9, 100).unwrap();
    for (a, b) in w.iter().zip([0.3, 0.3, 0.4, 0.6, 0.4]) {
        close(*a, b)
    }
    let r = energy(d, &t, 0.1, 1e-10, 10000).unwrap();
    close(r[0], r[1]);
    close(r[0] + r[1] + r[2], 1.);
}
#[test]
fn cbps_balances() {
    let d = Design::new(&[0., 1., 2., 3., 0., 1., 2., 4.], 1).unwrap();
    let t = [0, 0, 0, 0, 1, 1, 1, 1];
    let fit = cbps(d, Treatment::Discrete(&t), Identification::Exact).unwrap();
    assert!(fit.moments.iter().all(|v| v.abs() < 1e-8));
}
#[test]
fn rejects_bad_inputs() {
    assert!(Design::new(&[f64::NAN], 1).is_err());
    let d = Design::new(&[0., 1.], 1).unwrap();
    assert!(audit(d, &[0, 1], &[1., 0.]).is_err());
    assert!(energy(d, &[0, 2], 0., 1e-9, 10).is_err());
    assert!(cem(d, &[0, 1], &[vec![2., 1.]]).is_err());
    assert!(cbps(d, Treatment::Continuous(&[1., 1.]), Identification::Exact).is_err());
}
