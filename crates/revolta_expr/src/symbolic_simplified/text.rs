//! The `.vexpr` text format for [`SymbolicOutputs`]: one numbered node per line, children first
//! (preserving DAG sharing), followed by `out "array" index nK` lines. Parsing rebuilds nodes
//! verbatim without constant folding.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Write};

use id_collections::Id;

use super::{ExprArena, ExprId, ExprNode, Real, RealRepr, StringId, SymbolId};
use crate::outputs::SymbolicOutputs;

/// A malformed `.vexpr` input, located by 1-based line number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for TextError {}

/// Write `outputs` as `.vexpr` text: every node reachable from an output root, emitted in arena
/// order and renumbered densely.
pub fn write_text(out: &mut impl Write, outputs: &SymbolicOutputs) -> io::Result<()> {
    let arena = &outputs.arena;
    let node_count = arena.node_count();
    let mut is_reachable = vec![false; node_count];
    for &(_, root) in outputs.outputs.iter().flat_map(|(_, elements)| elements) {
        is_reachable[root.to_index() as usize] = true;
    }
    for index in (0..node_count).rev() {
        if is_reachable[index] {
            arena.node(ExprId(index as u32)).for_each_child(|child_id| {
                is_reachable[child_id.to_index() as usize] = true;
            });
        }
    }

    writeln!(out, "{HEADER}")?;
    let mut renumbered: Vec<Option<usize>> = vec![None; node_count];
    let reachable_indices = is_reachable
        .iter()
        .enumerate()
        .filter_map(|(index, &reached)| reached.then_some(index));

    for (dense_id, arena_index) in reachable_indices.enumerate() {
        let node = arena.node(ExprId(arena_index as u32));
        write!(out, "n{dense_id} = {}", op_name(node))?;
        write_node_operands(out, arena, node, &renumbered)?;
        writeln!(out)?;
        renumbered[arena_index] = Some(dense_id);
    }

    for (array_name, elements) in &outputs.outputs {
        for &(index, root) in elements {
            let dense_id = renumbered[root.to_index() as usize].expect("roots are reachable");
            write!(out, "out")?;
            write_quoted_arg(out, array_name)?;
            writeln!(out, " {index} n{dense_id}")?;
        }
    }
    Ok(())
}

pub fn to_text(outputs: &SymbolicOutputs) -> String {
    let mut bytes = Vec::new();
    write_text(&mut bytes, outputs).expect("writing to a Vec cannot fail");
    String::from_utf8(bytes).expect("the writer emits UTF-8")
}

/// Parse `.vexpr` text, ignoring blank lines and `#` comments. Validates DAG ordering and requires
/// strictly ascending element indices per output array.
pub fn read_text(source: &str) -> Result<SymbolicOutputs, TextError> {
    let mut reader = Reader {
        arena: ExprArena::new(),
        strings: HashMap::new(),
        outputs: Vec::new(),
        line: 0,
    };
    let mut saw_header = false;
    for (line_index, raw_line) in source.lines().enumerate() {
        reader.line = line_index + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header {
            if trimmed != HEADER {
                return Err(reader.error(format!("expected header `{HEADER}`, found `{trimmed}`")));
            }
            saw_header = true;
            continue;
        }
        let tokens = tokenize(trimmed).map_err(|msg| reader.error(msg))?;
        reader.statement(&tokens)?;
    }
    if !saw_header {
        return Err(TextError {
            line: 0,
            message: format!("empty input (missing header `{HEADER}`)"),
        });
    }
    let outputs = SymbolicOutputs {
        arena: reader.arena,
        outputs: reader.outputs,
    };
    outputs
        .validate()
        .map_err(|message| TextError { line: 0, message })?;
    Ok(outputs)
}

macro_rules! child_ops {
    (
        1: $( $u_name:literal => $u_var:ident ),* ;
        2: $( $b_name:literal => $b_var:ident ),* ;
        3: $( $t_name:literal => $t_var:ident ),* ;
    ) => {
        /// The `.vexpr` operation name for `node`. Exhaustive over [`ExprNode`].
        pub fn op_name(node: &ExprNode) -> &'static str {
            use ExprNode::*;
            match node {
                IntConst(_) => "int",
                RealConst(_) => "real",
                BoolConst(_) => "bool",
                Symbol(_) => "sym",
                ParamSymbol(_) => "param",
                InputElement { .. } => "elem",
                SymbolicRead { .. } => "read",
                Discarded => "discarded",
                Undefined => "undefined",
                $( $u_var(_) => $u_name, )*
                $( $b_var(..) => $b_name, )*
                $( $t_var(..) => $t_name, )*
            }
        }

        fn parse_child_op(op: &str, args: &[ExprId]) -> Result<Option<ExprNode>, ()> {
            Ok(Some(match (op, args) {
                $( ($u_name, &[first]) => ExprNode::$u_var(first), )*
                $( ($b_name, &[first, second]) => ExprNode::$b_var(first, second), )*
                $( ($t_name, &[first, second, third]) => ExprNode::$t_var(first, second, third), )*
                ($( $u_name )|* | $( $b_name )|* | $( $t_name )|*, _) => return Err(()),
                _ => return Ok(None),
            }))
        }
    };
}

child_ops! {
    1: "neg" => Neg, "exp" => Exp, "log" => Log, "sqrt" => Sqrt, "abs" => Abs, "sign" => Sign,
       "erf" => Erf, "gelu" => Gelu, "rint" => RoundEven, "trunc" => Trunc, "floor" => Floor,
       "bitnot" => BitNot, "popc" => Popc, "not" => Not, "tofloat" => ToFloat;
    2: "add" => Add, "sub" => Sub, "mul" => Mul, "div" => Div, "rem" => Rem, "max" => Max,
       "min" => Min, "bitand" => BitAnd, "bitor" => BitOr, "bitxor" => BitXor, "shl" => Shl,
       "shr" => Shr, "lshr" => LShr, "eq" => Eq, "ne" => Ne, "lt" => Lt, "le" => Le, "gt" => Gt,
       "ge" => Ge, "and" => And, "or" => Or;
    3: "select" => Select;
}

const HEADER: &str = "revolta-expr 2";

fn write_node_operands(
    out: &mut impl Write,
    arena: &ExprArena,
    node: &ExprNode,
    renumbered: &[Option<usize>],
) -> io::Result<()> {
    let child_num = |child_id: ExprId| {
        renumbered[child_id.to_index() as usize].expect("children precede parents")
    };
    match node {
        ExprNode::IntConst(value) => write!(out, " {value}"),
        ExprNode::RealConst(real) => match real.repr() {
            RealRepr::NegInf => write!(out, " -inf"),
            RealRepr::PosInf => write!(out, " inf"),
            RealRepr::Rational(rational) => write!(out, " {rational}"),
        },
        ExprNode::BoolConst(value) => write!(out, " {value}"),
        ExprNode::Symbol(symbol) => write!(out, " {}", symbol.0),
        ExprNode::ParamSymbol(name_id) => write_quoted_arg(out, arena.string(*name_id)),
        ExprNode::InputElement { array, index } => {
            write_quoted_arg(out, arena.string(*array))?;
            write!(out, " {index}")
        }
        ExprNode::SymbolicRead { array, index } => {
            write_quoted_arg(out, arena.string(*array))?;
            write!(out, " n{}", child_num(*index))
        }
        ExprNode::Discarded | ExprNode::Undefined => Ok(()),
        _ => {
            let mut status = Ok(());
            node.for_each_child(|child_id| {
                if status.is_ok() {
                    status = write!(out, " n{}", child_num(child_id));
                }
            });
            status
        }
    }
}

fn write_quoted_arg(out: &mut impl Write, text: &str) -> io::Result<()> {
    write!(out, " \"")?;
    for ch in text.chars() {
        if ch == '"' || ch == '\\' {
            write!(out, "\\")?;
        }
        write!(out, "{ch}")?;
    }
    write!(out, "\"")
}

#[derive(Debug, PartialEq)]
enum Token {
    Word(String),
    Quoted(String),
}

fn tokenize(line: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
        } else if ch == '"' {
            chars.next();
            let mut text = String::new();
            loop {
                match chars.next() {
                    Some('"') => break,
                    Some('\\') => text.push(chars.next().ok_or("unterminated escape")?),
                    Some(escaped) => text.push(escaped),
                    None => return Err("unterminated string".to_string()),
                }
            }
            tokens.push(Token::Quoted(text));
        } else {
            let mut word = String::new();
            while let Some(&next_ch) = chars.peek() {
                if next_ch.is_whitespace() || next_ch == '"' {
                    break;
                }
                word.push(next_ch);
                chars.next();
            }
            tokens.push(Token::Word(word));
        }
    }
    Ok(tokens)
}

struct Reader {
    arena: ExprArena,
    strings: HashMap<String, StringId>,
    outputs: Vec<(String, Vec<(u64, ExprId)>)>,
    line: usize,
}

impl Reader {
    fn error(&self, message: impl Into<String>) -> TextError {
        TextError {
            line: self.line,
            message: message.into(),
        }
    }

    fn statement(&mut self, tokens: &[Token]) -> Result<(), TextError> {
        match tokens {
            [
                Token::Word(keyword),
                Token::Quoted(array_name),
                Token::Word(index_word),
                Token::Word(root_word),
            ] if keyword == "out" => {
                let index = self.parse_literal(index_word)?;
                let root = self.parse_child(root_word)?;
                self.record_output(array_name, index, root)
            }
            [
                Token::Word(node_label),
                Token::Word(equals),
                Token::Word(op),
                operands @ ..,
            ] if equals == "=" => {
                let expected = format!("n{}", self.arena.node_count());
                if *node_label != expected {
                    return Err(
                        self.error(format!("expected node `{expected}`, found `{node_label}`"))
                    );
                }
                let node = self.parse_node(op, operands)?;
                self.arena.push(node);
                Ok(())
            }
            _ => Err(self.error("expected `nK = op operands...` or `out \"array\" index nK`")),
        }
    }

    fn record_output(
        &mut self,
        array_name: &str,
        index: u64,
        root: ExprId,
    ) -> Result<(), TextError> {
        let slot = match self.outputs.iter().position(|(name, _)| name == array_name) {
            Some(slot) => slot,
            None => {
                self.outputs.push((array_name.to_string(), Vec::new()));
                self.outputs.len() - 1
            }
        };
        let elements = &mut self.outputs[slot].1;
        if elements
            .last()
            .is_some_and(|&(prev_index, _)| prev_index >= index)
        {
            return Err(self.error(format!(
                "`{array_name}` elements must be listed in strictly ascending index order"
            )));
        }
        elements.push((index, root));
        Ok(())
    }

    fn parse_node(&mut self, op: &str, operands: &[Token]) -> Result<ExprNode, TextError> {
        let wrong_operands = |reader: &Self| reader.error(format!("wrong operands for `{op}`"));
        let node = match (op, operands) {
            ("int", [Token::Word(word)]) => ExprNode::IntConst(self.parse_literal(word)?),
            ("real", [Token::Word(word)]) => ExprNode::RealConst(self.parse_real(word)?),
            ("bool", [Token::Word(word)]) => ExprNode::BoolConst(self.parse_literal(word)?),
            ("sym", [Token::Word(word)]) => ExprNode::Symbol(SymbolId(self.parse_literal(word)?)),
            ("param", [Token::Quoted(name)]) => ExprNode::ParamSymbol(self.intern(name)),
            ("elem", [Token::Quoted(array_name), Token::Word(index_word)]) => {
                ExprNode::InputElement {
                    array: self.intern(array_name),
                    index: self.parse_literal(index_word)?,
                }
            }
            ("read", [Token::Quoted(array_name), Token::Word(index_word)]) => {
                ExprNode::SymbolicRead {
                    array: self.intern(array_name),
                    index: self.parse_child(index_word)?,
                }
            }
            ("discarded", []) => ExprNode::Discarded,
            ("undefined", []) => ExprNode::Undefined,
            _ => {
                let children = operands
                    .iter()
                    .map(|token| match token {
                        Token::Word(word) => self.parse_child(word),
                        Token::Quoted(_) => Err(wrong_operands(self)),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                match parse_child_op(op, &children) {
                    Ok(Some(node)) => node,
                    Ok(None) => return Err(self.error(format!("unknown operation `{op}`"))),
                    Err(()) => return Err(wrong_operands(self)),
                }
            }
        };
        Ok(node)
    }

    fn intern(&mut self, name: &str) -> StringId {
        if let Some(&id) = self.strings.get(name) {
            return id;
        }
        let id = self.arena.intern_string(name);
        self.strings.insert(name.to_string(), id);
        id
    }

    fn parse_child(&self, word: &str) -> Result<ExprId, TextError> {
        let index: u32 = word
            .strip_prefix('n')
            .and_then(|digits| digits.parse().ok())
            .ok_or_else(|| self.error(format!("expected a node reference `nK`, found `{word}`")))?;
        if index as usize >= self.arena.node_count() {
            return Err(self.error(format!("`{word}` is not defined yet")));
        }
        Ok(ExprId(index))
    }

    fn parse_literal<T: std::str::FromStr>(&self, word: &str) -> Result<T, TextError> {
        word.parse()
            .map_err(|_| self.error(format!("invalid literal `{word}`")))
    }

    fn parse_real(&self, word: &str) -> Result<Real, TextError> {
        let infinity = |value: f64| Real::from_f64(value).expect("infinities are not NaN");
        match word {
            "inf" => Ok(infinity(f64::INFINITY)),
            "-inf" => Ok(infinity(f64::NEG_INFINITY)),
            _ => Ok(Real::from_rational(
                self.parse_literal::<rug::Rational>(word)?,
            )),
        }
    }
}
