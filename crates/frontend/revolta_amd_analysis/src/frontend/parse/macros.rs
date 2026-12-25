use super::{BTreeMap, signed_integer, word};

struct Definition<'a> {
    params: &'a str,
    body: &'a [&'a str],
}

#[derive(Default)]
struct Expansion<'a> {
    definitions: BTreeMap<&'a str, Definition<'a>>,
    output: Vec<(&'a str, String)>,
    steps: usize,
}

pub(super) fn expand<'a>(lines: &'a [&'a str]) -> Result<Vec<(&'a str, String)>, String> {
    let mut expansion = Expansion::default();
    expansion.block(lines, &BTreeMap::new(), None, 0)?;
    Ok(expansion.output)
}

fn substitute(line: &str, bindings: &BTreeMap<String, String>) -> Result<String, String> {
    let mut parts = line.split('\\');
    let mut result = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let end = part
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(part.len());
        let (name, suffix) = part.split_at(end);
        result.push_str(
            bindings
                .get(name)
                .ok_or_else(|| format!("unknown macro argument {name}"))?,
        );
        result.push_str(suffix);
    }
    Ok(result)
}

fn condition(expression: &str) -> Result<bool, String> {
    let integer = |s: &str| {
        signed_integer(s.trim())
            .ok_or_else(|| format!("invalid integer macro condition {expression:?}"))
    };
    if let Some((lhs, rhs)) = expression.split_once("==") {
        return Ok(integer(lhs)? == integer(rhs)?);
    }
    Ok(integer(expression)? != 0)
}

fn take_block<'a>(lines: &mut &'a [&'a str], end: &str) -> Result<&'a [&'a str], String> {
    let n = lines
        .iter()
        .position(|&line| line == end)
        .ok_or_else(|| format!("missing {end}"))?;
    let body = &lines[..n];
    *lines = &lines[n + 1..];
    Ok(body)
}

impl<'a> Expansion<'a> {
    fn block(
        &mut self,
        mut lines: &'a [&'a str],
        bindings: &BTreeMap<String, String>,
        origin: Option<&'a str>,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 32 {
            return Err("macro nesting limit exceeded".into());
        }
        while let Some((&source, tail)) = lines.split_first() {
            lines = tail;
            self.steps += 1;
            if self.steps > 1_000_000 {
                return Err("assembly expansion limit exceeded".into());
            }
            let site = origin.unwrap_or(source);
            let (op, args) = word(source);
            match op {
                ".macro" if depth == 0 => {
                    let (name, params) = word(args);
                    let body = take_block(&mut lines, ".endm")?;
                    if self
                        .definitions
                        .insert(name, Definition { params, body })
                        .is_some()
                    {
                        return Err(format!("duplicate macro {name}"));
                    }
                }
                ".purgem" => {
                    self.definitions
                        .remove(args)
                        .ok_or_else(|| format!("unknown macro {args}"))?;
                }
                ".if" => {
                    let value = substitute(args, bindings)?;
                    let enabled = condition(&value)?;
                    let body = take_block(&mut lines, ".endif")?;
                    if body.iter().any(|line| word(line).0 == ".if") {
                        return Err("nested .if is unsupported".into());
                    }
                    let mut branches = body.split(|&line| line == ".else");
                    let yes = branches.next().unwrap_or_default();
                    let no = branches.next().unwrap_or_default();
                    if branches.next().is_some() {
                        return Err("multiple .else directives".into());
                    }
                    self.block(
                        if enabled { yes } else { no },
                        bindings,
                        Some(site),
                        depth + 1,
                    )?;
                }
                ".irp" => {
                    let body = take_block(&mut lines, ".endr")?;
                    let (name, values) = args.split_once(',').ok_or("expected .irp values")?;
                    let mut inner = bindings.clone();
                    for value in values.split(',') {
                        inner.insert(name.trim().into(), substitute(value.trim(), bindings)?);
                        self.block(body, &inner, Some(site), depth + 1)?;
                    }
                }
                _ => {
                    let Some(&Definition { params, body }) = self.definitions.get(op) else {
                        self.output.push((site, substitute(source, bindings)?));
                        continue;
                    };
                    let mut values = args.split(',').map(str::trim);
                    let mut inner = BTreeMap::new();
                    for arg in params.split(',').map(str::trim) {
                        let (name, default) = arg.split_once('=').unwrap_or((arg, ""));
                        let value = values.next().filter(|s| !s.is_empty()).unwrap_or(default);
                        if value.is_empty() || value.len() > 1024 {
                            return Err(format!("invalid argument {name} for {op}"));
                        }
                        inner.insert(name.to_owned(), substitute(value, bindings)?);
                    }
                    if values.next().is_some() {
                        return Err(format!("too many arguments for {op}"));
                    }
                    self.block(body, &inner, Some(site), depth + 1)?;
                }
            }
        }
        Ok(())
    }
}
