use std::collections::BTreeMap;

use super::{signed_integer, word};

const MAX_NESTING: usize = 32;
const MAX_EXPANSION_STEPS: usize = 1_000_000;
const MAX_ARGUMENT_BYTES: usize = 1024;

type Lines<'a> = &'a [&'a str];
type Bindings = BTreeMap<String, String>;

struct Definition<'a> {
    parameters: &'a str,
    body: Lines<'a>,
}

#[derive(Default)]
struct Expansion<'a> {
    definitions: BTreeMap<&'a str, Definition<'a>>,
    output: Vec<(&'a str, String)>,
    steps: usize,
}

pub(super) fn expand<'a>(lines: Lines<'a>) -> Result<Vec<(&'a str, String)>, String> {
    let mut expansion = Expansion::default();
    expansion.expand_block(lines, &Bindings::new(), None, 0)?;

    Ok(expansion.output)
}

impl<'a> Expansion<'a> {
    fn expand_block(
        &mut self,
        mut lines: Lines<'a>,
        bindings: &Bindings,
        invocation: Option<&'a str>,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_NESTING {
            return Err("macro nesting limit exceeded".into());
        }

        while let Some(&source) = lines.split_off_first() {
            self.steps += 1;
            if self.steps > MAX_EXPANSION_STEPS {
                return Err("assembly expansion limit exceeded".into());
            }

            let site = invocation.unwrap_or(source);
            let (opcode, args) = word(source);

            match opcode {
                ".macro" if depth == 0 => {
                    let body = take_block(&mut lines, ".endm")?;
                    self.define_macro(args, body)?;
                }
                ".purgem" => {
                    self.definitions
                        .remove(args)
                        .ok_or_else(|| format!("unknown macro {args}"))?;
                }
                ".if" => {
                    let branch = take_branch(&mut lines, args, bindings)?;
                    self.expand_block(branch, bindings, Some(site), depth + 1)?;
                }
                ".irp" => {
                    let body = take_block(&mut lines, ".endr")?;
                    self.expand_irp(args, body, bindings, site, depth + 1)?;
                }
                name if let Some(definition) = self.definitions.get(name) => {
                    let arguments = definition.bind_arguments(name, args, bindings)?;
                    self.expand_block(definition.body, &arguments, Some(site), depth + 1)?;
                }
                _ => {
                    let instruction = substitute(source, bindings)?;
                    self.output.push((site, instruction));
                }
            }
        }

        Ok(())
    }

    fn define_macro(&mut self, header: &'a str, body: Lines<'a>) -> Result<(), String> {
        let (name, parameters) = word(header);
        let definition = Definition { parameters, body };

        if self.definitions.insert(name, definition).is_some() {
            return Err(format!("duplicate macro {name}"));
        }

        Ok(())
    }

    fn expand_irp(
        &mut self,
        args: &str,
        body: Lines<'a>,
        bindings: &Bindings,
        site: &'a str,
        depth: usize,
    ) -> Result<(), String> {
        let (parameter, values) = args.split_once(',').ok_or("expected .irp values")?;
        let mut loop_bindings = bindings.clone();

        for value in values.split(',').map(str::trim) {
            let argument = substitute(value, bindings)?;
            loop_bindings.insert(parameter.trim().to_owned(), argument);
            self.expand_block(body, &loop_bindings, Some(site), depth)?;
        }

        Ok(())
    }
}

impl Definition<'_> {
    fn bind_arguments(
        &self,
        macro_name: &str,
        args: &str,
        caller: &Bindings,
    ) -> Result<Bindings, String> {
        let mut values = args.split(',').map(str::trim);
        let mut bindings = Bindings::new();

        for parameter in self.parameters.split(',').map(str::trim) {
            let (name, default) = parameter.split_once('=').unwrap_or((parameter, ""));
            let value = match values.next() {
                None | Some("") => default,
                Some(value) => value,
            };

            if value.is_empty() || value.len() > MAX_ARGUMENT_BYTES {
                return Err(format!("invalid argument {name} for {macro_name}"));
            }

            let argument = substitute(value, caller)?;
            bindings.insert(name.to_owned(), argument);
        }

        if values.next().is_some() {
            return Err(format!("too many arguments for {macro_name}"));
        }

        Ok(bindings)
    }
}

fn take_branch<'a>(
    lines: &mut Lines<'a>,
    condition: &str,
    bindings: &Bindings,
) -> Result<Lines<'a>, String> {
    let condition = substitute(condition, bindings)?;
    let integer = |s: &str| signed_integer(s.trim()).ok_or("expected an integer macro condition");
    let enabled = match condition.split_once("==") {
        Some((lhs, rhs)) => integer(lhs)? == integer(rhs)?,
        None => integer(&condition)? != 0,
    };

    let body = take_block(lines, ".endif")?;
    if body.iter().any(|line| word(line).0 == ".if") {
        return Err("nested .if is unsupported".into());
    }

    let mut branches = body.split(|&line| line == ".else");

    let then_branch = branches.next().unwrap_or_default();
    let else_branch = branches.next().unwrap_or_default();

    if branches.next().is_some() {
        return Err("multiple .else directives".into());
    }

    Ok(if enabled { then_branch } else { else_branch })
}

fn take_block<'a>(lines: &mut Lines<'a>, terminator: &str) -> Result<Lines<'a>, String> {
    let end = lines
        .iter()
        .position(|&line| line == terminator)
        .ok_or_else(|| format!("missing {terminator}"))?;

    let body = &lines[..end];
    *lines = &lines[end + 1..];
    Ok(body)
}

fn substitute(text: &str, bindings: &Bindings) -> Result<String, String> {
    let mut parts = text.split('\\');
    let mut result = parts.next().unwrap_or_default().to_owned();

    for part in parts {
        let end = part
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(part.len());

        let (name, suffix) = part.split_at(end);

        let value = bindings
            .get(name)
            .ok_or_else(|| format!("unknown macro argument {name}"))?;

        result.push_str(value);
        result.push_str(suffix);
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{MAX_ARGUMENT_BYTES, expand};
    use crate::frontend::parse::code_lines;

    fn assert_expansion(source: &str, expected: &[(&str, &str)]) {
        let lines: Vec<_> = code_lines(source).collect();
        let expanded = expand(&lines).unwrap();
        let actual: Vec<_> = expanded
            .iter()
            .map(|(site, line)| (*site, line.as_str()))
            .collect();

        assert_eq!(actual, expected, "{source}");
    }

    fn assert_error(source: &str, expected: &str) {
        let lines: Vec<_> = code_lines(source).collect();
        assert_eq!(expand(&lines).unwrap_err(), expected, "{source}");
    }

    #[test]
    fn expands_macros_and_preserves_the_outer_invocation_site() {
        let source = r".macro init dst, clear=0
                          .if \clear
                              v_mov_b32_e32 v[\dst], 0
                          .else
                              v_mov_b32_e32 v[\dst], v0
                          .endif
                      .endm

                      init 1, 1
                      .irp dst, 2, 3
                          init \dst
                      .endr";

        assert_expansion(
            source,
            &[
                ("init 1, 1", "v_mov_b32_e32 v[1], 0"),
                (".irp dst, 2, 3", "v_mov_b32_e32 v[2], v0"),
                (".irp dst, 2, 3", "v_mov_b32_e32 v[3], v0"),
            ],
        );
    }

    #[test]
    fn forwards_register_expressions_to_nested_macros() {
        let source = r".macro copy dst, src
                          v_mov_b32_e32 v[\dst], v[\src]
                      .endm
                      .macro copy_pair dst, src
                          copy \dst, \src
                          copy \dst+1, \src+1
                      .endm
                      copy_pair 4, 8";

        assert_expansion(
            source,
            &[
                ("copy_pair 4, 8", "v_mov_b32_e32 v[4], v[8]"),
                ("copy_pair 4, 8", "v_mov_b32_e32 v[4+1], v[8+1]"),
            ],
        );
    }

    #[test]
    fn irp_only_shadows_the_macro_parameter_inside_the_loop() {
        let source = r".macro clear dst
                          .irp dst, 1, 2
                              v_mov_b32_e32 v[\dst], 0
                          .endr
                          v_mov_b32_e32 v[\dst], 0
                      .endm
                      clear 7";

        assert_expansion(
            source,
            &[
                ("clear 7", "v_mov_b32_e32 v[1], 0"),
                ("clear 7", "v_mov_b32_e32 v[2], 0"),
                ("clear 7", "v_mov_b32_e32 v[7], 0"),
            ],
        );
    }

    #[test]
    fn purgem_allows_redefining_a_macro() {
        let source = r".macro init dst
                          v_mov_b32_e32 v[\dst], 0
                      .endm
                      init 1
                      .purgem init
                      .macro init dst
                          v_mov_b32_e32 v[\dst], 1
                      .endm
                      init 2";

        assert_expansion(
            source,
            &[
                ("init 1", "v_mov_b32_e32 v[1], 0"),
                ("init 2", "v_mov_b32_e32 v[2], 1"),
            ],
        );
    }

    #[test]
    fn rejects_duplicate_definitions_and_unknown_purges() {
        assert_error(
            ".macro init dst\n.endm\n.macro init dst\n.endm",
            "duplicate macro init",
        );
        assert_error(".purgem missing", "unknown macro missing");
    }

    #[test]
    fn rejects_missing_extra_and_unknown_arguments() {
        let definition = r".macro copy dst, src
                              v_mov_b32_e32 v[\dst], v[\src]
                          .endm";

        for (call, expected) in [
            ("copy 1", "invalid argument src for copy"),
            ("copy 1, 2, 3", "too many arguments for copy"),
            (r"copy 1, \missing", "unknown macro argument missing"),
        ] {
            assert_error(&format!("{definition}\n{call}"), expected);
        }
    }

    #[test]
    fn enforces_the_argument_size_limit() {
        let definition = ".macro emit value\ns_nop \\value\n.endm";
        let value = "0".repeat(MAX_ARGUMENT_BYTES);
        let call = format!("emit {value}");
        let source = format!("{definition}\n{call}");

        assert_expansion(&source, &[(&call, &format!("s_nop {value}"))]);
        assert_error(&format!("{source}0"), "invalid argument value for emit");
    }

    #[test]
    fn reports_the_missing_terminator_for_each_directive() {
        assert_error(".macro copy dst, src", "missing .endm");
        assert_error(".if 1", "missing .endif");
        assert_error(".irp dst, 1, 2", "missing .endr");
    }

    #[test]
    fn rejects_invalid_conditions_and_branches() {
        assert_error(".if v0\n.endif", "expected an integer macro condition");
        assert_error(".if 1\n.if 0\n.endif\n.endif", "nested .if is unsupported");
        assert_error(".if 1\n.else\n.else\n.endif", "multiple .else directives");
    }

    #[test]
    fn stops_recursive_macro_calls_at_the_nesting_limit() {
        let source = r".macro recurse dst
                          recurse \dst
                      .endm
                      recurse 1";

        assert_error(source, "macro nesting limit exceeded");
    }
}
