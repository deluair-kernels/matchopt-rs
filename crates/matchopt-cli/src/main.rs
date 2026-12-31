use matchopt_core::*;
use std::io::{self, BufRead, Write};
fn labels(v: &[f64]) -> Result<Vec<usize>> {
    v.iter()
        .map(|&x| {
            if x >= 0. && x.fract() == 0. && x < usize::MAX as f64 {
                Ok(x as usize)
            } else {
                Err("invalid arm")
            }
        })
        .collect()
}
fn numbers(s: &str) -> Result<Vec<f64>> {
    s.split(',')
        .map(|v| {
            v.trim()
                .parse()
                .map_err(|_| "expected comma-separated numbers")
        })
        .collect()
}
fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let method = args.next().ok_or("see matchopt --help")?;
    if method == "--help" {
        println!(
            "matchopt pair|full [euclidean|mahalanobis|propensity] [caliper]\nmatchopt cardinality tol,... | cem cuts;... | energy [ridge] | audit\nmatchopt cbps|continuous [exact|over]\nRead headerless treatment,x,... on stdin. Audit expects treatment,weight,x,... . Propensity or caliper expects treatment,score,x,... ."
        );
        return Ok(());
    }
    let opt = args.next();
    let second = args.next();
    let flow = matches!(method.as_str(), "pair" | "full");
    if args.next().is_some() || (!flow && second.is_some()) || (method == "audit" && opt.is_some())
    {
        return Err("unexpected argument");
    }
    let scored = flow && (opt.as_deref() == Some("propensity") || second.is_some());
    let offset = if scored || method == "audit" { 2 } else { 1 };
    let (mut y, mut x, mut aux, mut p) = (vec![], vec![], vec![], 0);
    for line in io::stdin().lock().lines() {
        let row = numbers(&line.map_err(|_| "input error")?)?;
        if row.len() <= offset || p != 0 && row.len() != p + offset {
            return Err("invalid row width");
        }
        p = row.len() - offset;
        y.push(row[0]);
        if offset == 2 {
            aux.push(row[1])
        }
        x.extend_from_slice(&row[offset..]);
    }
    let d = Design::new(&x, p)?;
    let t = if method == "continuous" {
        vec![]
    } else {
        labels(&y)?
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    macro_rules! line {($($a:tt)*)=>{writeln!(out,$($a)*).map_err(|_|"output error")?}}
    let param = opt.as_deref();
    let w = match method.as_str() {
        "pair" | "full" => {
            let metric = match param.unwrap_or("mahalanobis") {
                "mahalanobis" => Metric::Mahalanobis,
                "euclidean" => Metric::Euclidean,
                "propensity" => Metric::Propensity,
                _ => return Err("invalid metric"),
            };
            let h = second
                .map(|v| v.parse().map_err(|_| "invalid caliper"))
                .transpose()?;
            let edges = candidates(
                d,
                &t,
                metric,
                Restrictions {
                    strata: None,
                    scores: scored.then_some((&aux, h)),
                },
            )?;
            let result = optimal(
                &t,
                &edges,
                if method == "pair" {
                    Mode::Pair
                } else {
                    Mode::Full
                },
            )?;
            line!("treated,control,cost");
            for e in result {
                line!("{},{},{}", e.treated, e.control, e.cost)
            }
            vec![]
        }
        "cardinality" => {
            let mut w = vec![0.; d.rows()];
            for i in cardinality(d, &t, &numbers(param.ok_or("missing tolerances")?)?)? {
                w[i] = 1.
            }
            w
        }
        "cem" => {
            let cuts = param
                .ok_or("missing cuts")?
                .split(';')
                .map(|s| if s.is_empty() { Ok(vec![]) } else { numbers(s) })
                .collect::<Result<Vec<_>>>()?;
            cem(d, &t, &cuts)?.weights
        }
        "energy" => energy(
            d,
            &t,
            param.unwrap_or("0").parse().map_err(|_| "invalid ridge")?,
            1e-8,
            100000,
        )?,
        "cbps" | "continuous" => {
            let id = match param.unwrap_or("exact") {
                "exact" => Identification::Exact,
                "over" => Identification::Over,
                _ => return Err("invalid identification"),
            };
            cbps(
                d,
                if method == "continuous" {
                    Treatment::Continuous(&y)
                } else {
                    Treatment::Discrete(&t)
                },
                id,
            )?
            .weights
        }
        "audit" => {
            let stats = audit(d, &t, &aux)?;
            line!(
                "arm,reference,column,smd,variance_ratio,ks,ecdf_max,ecdf_mean,ess_arm,ess_reference"
            );
            for b in stats {
                line!(
                    "{},{},{},{},{},{},{},{},{},{}",
                    b.arm,
                    b.reference,
                    b.column,
                    b.smd,
                    b.variance_ratio,
                    b.ks,
                    b.ecdf_max,
                    b.ecdf_mean,
                    b.ess[0],
                    b.ess[1]
                )
            }
            vec![]
        }
        _ => return Err("unknown method"),
    };
    if !w.is_empty() {
        line!("weight");
        for a in w {
            line!("{a}")
        }
    }
    out.flush().map_err(|_| "output error")
}
fn main() {
    if let Err(e) = run() {
        eprintln!("matchopt: {e}");
        std::process::exit(2)
    }
}
