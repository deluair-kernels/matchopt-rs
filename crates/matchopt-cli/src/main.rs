mod input;
use matchopt_core::*;
use std::io::{self, Write};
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
    let input = input::Input::options()?;
    let mut args = input.args.iter().cloned();
    let method = args.next().ok_or("see matchopt --help")?;
    if method == "--help" {
        println!(
            "matchopt pair|full [euclidean|mahalanobis|propensity] [caliper]\nmatchopt cardinality tol,... | cem cuts;... | energy [ridge] | audit\nmatchopt cbps|continuous [exact|over] | genetic GENERATIONS:SEED\nmatchopt effect hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac:L|bootstrap:B:SEED (treatment,weight,outcome)\nOptions: --input study.csv|study.json --columns t,x,... [--drop-missing] [--strata name] [--weights weights.csv] [--cluster name]\nRead headerless treatment,x,... on stdin. Audit expects treatment,weight,x,... . Propensity or caliper expects treatment,score,x,... ."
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
    if input.stratum.is_some() && !flow
        || input.cluster.is_some()
            && !(method == "effect" && matches!(opt.as_deref(), Some("crv1" | "crv2" | "crv3")))
    {
        return Err("unexpected group option");
    }
    let table = input.read(&method)?;
    let scored = flow && (opt.as_deref() == Some("propensity") || second.is_some());
    let offset = if scored || matches!(method.as_str(), "audit" | "effect") {
        2
    } else {
        1
    };
    let (mut y, mut x, mut aux, mut p) = (vec![], vec![], vec![], 0);
    for row in &table.rows {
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
                    strata: input.stratum.as_ref().map(|_| table.group.as_slice()),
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
                line!(
                    "{},{},{}",
                    table.ids[e.treated],
                    table.ids[e.control],
                    e.cost
                )
            }
            vec![]
        }
        "genetic" => {
            let (g, s) = param
                .and_then(|v| v.split_once(':'))
                .ok_or("expected generations:seed")?;
            genetic(
                d,
                &t,
                g.parse().map_err(|_| "invalid generations")?,
                s.parse().map_err(|_| "invalid seed")?,
            )?
            .weights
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
        "effect" => {
            if p != 1 {
                return Err("expected one outcome");
            }
            let fields = param.unwrap_or("hc3").split(':').collect::<Vec<_>>();
            let mode = match fields.as_slice() {
                ["hc0"] => Variance::Hc0,
                ["hc1"] => Variance::Hc1,
                ["hc2"] => Variance::Hc2,
                ["hc3"] => Variance::Hc3,
                ["crv1"] => Variance::Crv1(&table.group),
                ["crv2"] => Variance::Crv2(&table.group),
                ["crv3"] => Variance::Crv3(&table.group),
                ["hac", l] => Variance::Hac(l.parse().map_err(|_| "invalid lag")?),
                ["bootstrap", b, seed] => Variance::Bootstrap {
                    draws: b.parse().map_err(|_| "invalid draws")?,
                    seed: seed.parse().map_err(|_| "invalid seed")?,
                },
                _ => return Err("invalid variance method"),
            };
            let result = contrast(&x, &t, &aux, mode)?;
            line!("mean_control,mean_treated,difference,se");
            line!(
                "{},{},{},{}",
                result.means[0],
                result.means[1],
                result.difference,
                result.se
            );
            vec![]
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
        if input.file.is_some() || input.drop_missing {
            line!("row,weight");
            for (i, a) in table.ids.iter().zip(w) {
                line!("{i},{a}");
            }
        } else {
            line!("weight");
            for a in w {
                line!("{a}")
            }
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
