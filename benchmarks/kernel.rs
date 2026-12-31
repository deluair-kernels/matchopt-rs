use matchopt_core::moments;
use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};
fn main() {
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).unwrap();
    let buf: Vec<_> = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| f64::from_le_bytes(*a))
        .collect();
    let (x, w) = buf.split_at(buf.len() / 2);
    let mut result = [0.; 4];
    for i in 0..12 {
        let start = Instant::now();
        for _ in 0..300 {
            result = black_box(moments(black_box(x), black_box(w)).unwrap());
        }
        let ns = start.elapsed().as_nanos() as f64 / 300.;
        if i >= 3 {
            println!("{ns}")
        }
    }
    println!("{result:?}");
}
