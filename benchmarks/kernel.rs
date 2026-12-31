use matchopt_core::CemGrid;
use std::{
    hint::black_box,
    io::{self, Read, Write},
    time::Instant,
};
fn main() {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().unwrap().parse().unwrap();
    let reps: usize = args.next().unwrap().parse().unwrap();
    let audit = args.next().as_deref() == Some("audit");
    let mut stats = [0.; 6];
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).unwrap();
    assert_eq!(data.len(), 24 + 9 * n);
    let (numbers, t) = data.split_at(24 + 8 * n);
    let buf: Vec<_> = numbers
        .as_chunks::<4>()
        .0
        .iter()
        .map(|a| i32::from_le_bytes(*a))
        .collect();
    let a = <[i32; 3]>::try_from(&buf[..3]).unwrap();
    let b = <[i32; 3]>::try_from(&buf[3..6]).unwrap();
    let (x, y) = buf[6..].split_at(n);
    let mut grid = CemGrid::new(x, y, t).unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for i in 0..12 {
        let start = Instant::now();
        for _ in 0..reps {
            if audit {
                stats = black_box(grid.fit_audited(black_box(a), black_box(b)).unwrap());
                black_box(grid.weights());
            } else {
                black_box(grid.fit(black_box(a), black_box(b)).unwrap());
            }
        }
        let ms = start.elapsed().as_secs_f64() * 1e3 / reps as f64;
        if i >= 3 {
            out.write_all(&ms.to_le_bytes()).unwrap();
        }
    }
    for v in grid.weights() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    if audit {
        for v in stats {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
