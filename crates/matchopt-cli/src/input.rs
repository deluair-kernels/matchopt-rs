use matchopt_core::Result;
use std::{
    fs::File,
    io::{self, Read},
};

#[derive(Default)]
pub struct Input {
    pub file: Option<String>,
    columns: Option<String>,
    pub stratum: Option<String>,
    pub cluster: Option<String>,
    weights: Option<String>,
    pub drop_missing: bool,
    pub args: Vec<String>,
}
pub struct Table {
    pub ids: Vec<usize>,
    pub rows: Vec<Vec<f64>>,
    pub group: Vec<usize>,
}
fn parse(v: &str) -> Result<Option<f64>> {
    let s = v.trim();
    if s.is_empty()
        || s == "."
        || ["NA", "NaN", "null", "N/A"]
            .iter()
            .any(|k| s.eq_ignore_ascii_case(k))
    {
        return Ok(None);
    }
    let x = s.parse::<f64>().map_err(|_| "invalid numeric field")?;
    if !x.is_finite() {
        return Err("nonfinite field");
    }
    Ok(Some(x))
}
impl Input {
    pub fn options() -> Result<Self> {
        let mut opts = Self::default();
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let dest = match arg.as_str() {
                "--input" => &mut opts.file,
                "--columns" => &mut opts.columns,
                "--strata" => &mut opts.stratum,
                "--cluster" => &mut opts.cluster,
                "--weights" => &mut opts.weights,
                "--drop-missing" => {
                    opts.drop_missing = true;
                    continue;
                }
                _ => {
                    opts.args.push(arg);
                    continue;
                }
            };
            if dest.is_some() {
                return Err("duplicate option");
            }
            *dest = Some(it.next().ok_or("missing option value")?);
        }
        Ok(opts)
    }
    pub fn read(&self, method: &str) -> Result<Table> {
        let grouping = self.stratum.as_ref().or(self.cluster.as_ref());
        if self.file.is_some() != self.columns.is_some()
            || self.file.is_none() && (grouping.is_some() || self.weights.is_some())
        {
            return Err("use --input and --columns together for named fields");
        }
        if self.weights.is_some() && !matches!(method, "audit" | "effect") {
            return Err("unexpected weights file");
        }
        let mut names: Vec<_> = self
            .columns
            .iter()
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .collect();
        if let Some(g) = grouping {
            names.push(g);
        }
        let mut table = Table {
            rows: vec![],
            ids: vec![],
            group: vec![],
        };
        let mut dropped = 0;
        let mut add = |i: usize, values: Vec<Option<f64>>| -> Result<()> {
            if values.contains(&None) {
                if !self.drop_missing {
                    return Err("missing value (use --drop-missing for complete cases)");
                }
                dropped += 1;
                return Ok(());
            }
            let mut row: Vec<_> = values.into_iter().flatten().collect();
            if grouping.is_some() {
                let g = row.pop().ok_or("missing group")?;
                if g < 0. || g.fract() != 0. || g > 9007199254740991. {
                    return Err("expected nonnegative integer group ID");
                }
                table.group.push(g as usize);
            }
            table.rows.push(row);
            table.ids.push(i);
            Ok(())
        };
        if let Some(path) = &self.file
            && path.ends_with(".json")
        {
            let json: serde_json::Value =
                serde_json::from_reader(File::open(path).map_err(|_| "cannot open input")?)
                    .map_err(|_| "invalid JSON")?;
            for (i, record) in json
                .as_array()
                .ok_or("expected JSON array")?
                .iter()
                .enumerate()
            {
                let obj = record.as_object().ok_or("expected JSON object")?;
                add(
                    i,
                    names
                        .iter()
                        .map(|&k| match obj.get(k) {
                            Some(serde_json::Value::Number(v)) => {
                                v.as_f64().map(Some).ok_or("invalid JSON number")
                            }
                            Some(serde_json::Value::String(s)) => parse(s),
                            Some(serde_json::Value::Null) | None => Ok(None),
                            _ => Err("expected numeric JSON fields"),
                        })
                        .collect::<Result<_>>()?,
                )?;
            }
        } else {
            let source: Box<dyn Read> = match &self.file {
                Some(path) => Box::new(File::open(path).map_err(|_| "cannot open input")?),
                None => Box::new(io::stdin().lock()),
            };
            let mut reader = csv::ReaderBuilder::new()
                .has_headers(self.file.is_some())
                .from_reader(source);
            let mut indices = vec![];
            if self.file.is_some() {
                let header = reader.headers().map_err(|_| "invalid header")?;
                for name in names {
                    let mut hits = header.iter().enumerate().filter(|(_, h)| h.trim() == name);
                    indices.push(hits.next().ok_or("unknown field")?.0);
                    if hits.next().is_some() {
                        return Err("ambiguous field");
                    }
                }
            }
            for (i, record) in reader.records().enumerate() {
                let row = record.map_err(|_| "invalid CSV or ragged row")?;
                if indices.is_empty() {
                    indices.extend(0..row.len());
                }
                add(
                    i,
                    indices
                        .iter()
                        .map(|&k| parse(&row[k]))
                        .collect::<Result<_>>()?,
                )?;
            }
        }
        if table.ids.is_empty() {
            return Err("no complete rows");
        }
        if dropped > 0 {
            eprintln!("excluded {dropped} incomplete records");
        }
        if let Some(path) = &self.weights {
            let mut reader = csv::Reader::from_path(path).map_err(|_| "cannot open weights")?;
            if !reader
                .headers()
                .map_err(|_| "invalid weights header")?
                .iter()
                .eq(["row", "weight"])
            {
                return Err("expected row,weight header");
            }
            let mut records = reader.records();
            for (&i, row) in table.ids.iter().zip(&mut table.rows) {
                let r = records
                    .next()
                    .ok_or("short weights file")?
                    .map_err(|_| "invalid weight record")?;
                if r[0].parse() != Ok(i) {
                    return Err("weights and sample row IDs disagree");
                }
                row.insert(1, parse(&r[1])?.ok_or("missing weight")?);
            }
            if records.next().is_some() {
                return Err("extra weight records");
            }
        }
        Ok(table)
    }
}
