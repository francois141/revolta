//! Tokens to the syntax tree, by recursive descent. Operators bind as in Python.

use revolta_common::span::Span;

use super::ast::{
    Argument, BinaryOperator, DeclKind, Expr, ExprKind, ForRange, Generator, Ident, Parameter,
    SpecAst, Statement, SubscriptItem, TensorShape, UnaryOperator,
};
use super::lexer::tokenize;
use super::token::{Token, TokenKind};
use crate::core::{Comparison, Padding};
use crate::error::{ErrorKind, SpecError};
use crate::limits::{MAX_EXPRESSION_DEPTH, MAX_FOR_CLAUSES, MAX_NESTING, MAX_OPERATOR_CHAIN};

pub fn parse(source: &str) -> Result<SpecAst, SpecError> {
    let tokens = tokenize(source)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        nesting: 0,
    };

    let mut statements = Vec::new();
    while parser.peek().kind != TokenKind::Eof {
        statements.push(parser.statement()?);
    }
    Ok(SpecAst { statements })
}

/// The binding strength of a binary operator, from `|` (0) to `*` and `@` (5).
fn binary_operator(kind: &TokenKind) -> Option<(u8, BinaryOperator)> {
    let operator = match kind {
        TokenKind::Pipe => (0, BinaryOperator::BitOr),
        TokenKind::Caret => (1, BinaryOperator::BitXor),
        TokenKind::Ampersand => (2, BinaryOperator::BitAnd),
        TokenKind::ShiftLeft => (3, BinaryOperator::Shl),
        TokenKind::ShiftRight => (3, BinaryOperator::Shr),
        TokenKind::Plus => (4, BinaryOperator::Add),
        TokenKind::Minus => (4, BinaryOperator::Sub),
        TokenKind::Star => (5, BinaryOperator::Mul),
        TokenKind::Slash => (5, BinaryOperator::Div),
        TokenKind::DoubleSlash => (5, BinaryOperator::FloorDiv),
        TokenKind::Percent => (5, BinaryOperator::Mod),
        TokenKind::At => (5, BinaryOperator::MatMul),
        _ => return None,
    };
    Some(operator)
}

fn comparison(kind: &TokenKind) -> Option<Comparison> {
    match kind {
        TokenKind::Greater => Some(Comparison::Greater),
        TokenKind::GreaterEq => Some(Comparison::GreaterEq),
        TokenKind::Less => Some(Comparison::Less),
        TokenKind::LessEq => Some(Comparison::LessEq),
        TokenKind::Equal => Some(Comparison::Equal),
        TokenKind::NotEqual => Some(Comparison::NotEqual),
        _ => None,
    }
}

fn joined(first: Span, last: Span) -> Span {
    Span::new(first.start, last.end)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// How many operands enclose the one being parsed: each bracket, call argument and
    /// unary operator nests one more.
    nesting: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_at(&self, offset: usize) -> &TokenKind {
        let last = self.tokens.len() - 1;
        &self.tokens[(self.pos + offset).min(last)].kind
    }

    fn bump(&mut self) -> Token {
        let token = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        token
    }

    fn previous_span(&self) -> Span {
        self.tokens[self.pos.saturating_sub(1)].span
    }

    fn unexpected(&self, expected: &str) -> SpecError {
        let found = self.peek().kind.to_string();
        let expected = expected.to_string();
        SpecError::at(
            self.peek().span,
            ErrorKind::UnexpectedToken { expected, found },
        )
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        let matches = &self.peek().kind == kind;
        if matches {
            self.bump();
        }
        matches
    }

    fn expect(&mut self, kind: TokenKind) -> Result<Token, SpecError> {
        if self.peek().kind == kind {
            Ok(self.bump())
        } else {
            Err(self.unexpected(&kind.to_string()))
        }
    }

    fn at_word(&self, word: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(name) if name == word)
    }

    fn ident(&mut self) -> Result<Ident, SpecError> {
        match self.peek().kind.clone() {
            TokenKind::Ident(name) => Ok(Ident {
                name,
                span: self.bump().span,
            }),
            _ => Err(self.unexpected("a name")),
        }
    }

    fn word(&mut self, word: &str) -> Result<(), SpecError> {
        if !self.at_word(word) {
            return Err(self.unexpected(&format!("'{word}'")));
        }
        self.bump();
        Ok(())
    }

    fn ident_list(&mut self) -> Result<Vec<Ident>, SpecError> {
        let mut idents = vec![self.ident()?];
        while self.eat(&TokenKind::Comma) {
            idents.push(self.ident()?);
        }
        Ok(idents)
    }

    /// A declaration's word starts one only when a name follows, so `dims`, `input` and
    /// the others stay usable as names, as in `input = x + 1`.
    fn statement(&mut self) -> Result<Statement, SpecError> {
        let keyword = self.ident()?;
        let followed_by_name = matches!(self.peek().kind, TokenKind::Ident(_));

        let statement = match keyword.name.as_str() {
            "dims" if followed_by_name => Statement::Dims(self.ident_list()?),
            "param" if followed_by_name => Statement::Params(self.ident_list()?),
            "input" if followed_by_name => {
                let padded =
                    self.at_word("padded") && matches!(self.peek_at(1), TokenKind::Ident(_));
                let padding = match padded {
                    true => Padding::Zero,
                    false => Padding::None,
                };
                if padded {
                    self.bump();
                }
                self.declaration(DeclKind::Input(padding))?
            }
            "index" if followed_by_name => self.declaration(DeclKind::Index)?,
            "output" if followed_by_name => self.declaration(DeclKind::Output)?,
            _ => self.definition(keyword)?,
        };

        match self.peek().kind {
            TokenKind::Newline => {
                self.bump();
            }
            TokenKind::Eof => {}
            _ => return Err(self.unexpected("the end of the line")),
        }
        Ok(statement)
    }

    fn declaration(&mut self, kind: DeclKind) -> Result<Statement, SpecError> {
        let mut tensors = vec![self.tensor_shape()?];
        while self.eat(&TokenKind::Comma) {
            tensors.push(self.tensor_shape()?);
        }
        Ok(Statement::Declare { kind, tensors })
    }

    fn tensor_shape(&mut self) -> Result<TensorShape, SpecError> {
        let name = self.ident()?;
        let mut extents = Vec::new();

        if self.eat(&TokenKind::LBracket) {
            extents.push(self.expr()?);
            while self.eat(&TokenKind::Comma) {
                extents.push(self.expr()?);
            }
            self.expect(TokenKind::RBracket)?;
        }
        Ok(TensorShape { name, extents })
    }

    fn definition(&mut self, name: Ident) -> Result<Statement, SpecError> {
        if self.eat(&TokenKind::LParen) {
            let params = self.parameters()?;
            self.expect(TokenKind::Assign)?;
            let body = self.expr()?;
            return Ok(Statement::Function { name, params, body });
        }

        let vars = match self.eat(&TokenKind::LBracket) {
            true => {
                let vars = self.ident_list()?;
                self.expect(TokenKind::RBracket)?;
                Some(vars)
            }
            false => None,
        };

        self.expect(TokenKind::Assign)?;
        let body = self.expr()?;
        Ok(Statement::Define { name, vars, body })
    }

    fn parameters(&mut self) -> Result<Vec<Parameter>, SpecError> {
        let mut params = Vec::new();
        while !self.eat(&TokenKind::RParen) {
            if !params.is_empty() {
                self.expect(TokenKind::Comma)?;
            }

            let name = self.ident()?;
            let default = match self.eat(&TokenKind::Assign) {
                true => Some(self.expr()?),
                false => None,
            };
            params.push(Parameter { name, default });
        }
        Ok(params)
    }

    fn expr(&mut self) -> Result<Expr, SpecError> {
        let expr = self.comparison()?;
        if expr.deeper_than(MAX_EXPRESSION_DEPTH) {
            return Err(SpecError::at(expr.span, ErrorKind::WrittenTooDeep));
        }
        Ok(expr)
    }

    fn comparison(&mut self) -> Result<Expr, SpecError> {
        let left = self.binary(0)?;
        let Some(op) = comparison(&self.peek().kind) else {
            return Ok(left);
        };

        self.bump();
        let right = self.binary(0)?;
        let span = joined(left.span, right.span);
        let kind = ExprKind::Compare(op, Box::new(left), Box::new(right));
        Ok(Expr { kind, span })
    }

    fn binary(&mut self, min_level: u8) -> Result<Expr, SpecError> {
        let mut left = self.unary()?;

        let mut links = 0;
        while let Some((level, op)) = binary_operator(&self.peek().kind)
            && level >= min_level
        {
            links = self.chained(links)?;
            self.bump();
            let right = self.binary(level + 1)?;
            let span = joined(left.span, right.span);
            let kind = ExprKind::Binary(op, Box::new(left), Box::new(right));
            left = Expr { kind, span };
        }
        Ok(left)
    }

    /// Counts one more operator in a chain, so that a long chain is rejected before it is
    /// built.
    fn chained(&self, links: usize) -> Result<usize, SpecError> {
        match links {
            MAX_OPERATOR_CHAIN => Err(SpecError::at(self.peek().span, ErrorKind::WrittenTooDeep)),
            _ => Ok(links + 1),
        }
    }

    fn unary(&mut self) -> Result<Expr, SpecError> {
        if self.nesting == MAX_NESTING {
            return Err(SpecError::at(self.peek().span, ErrorKind::WrittenTooDeep));
        }
        self.nesting += 1;
        let operand = self.unary_operand();
        self.nesting -= 1;
        operand
    }

    fn unary_operand(&mut self) -> Result<Expr, SpecError> {
        let start = self.peek().span;
        let op = match self.peek().kind {
            TokenKind::Minus => UnaryOperator::Neg,
            TokenKind::Tilde => UnaryOperator::Invert,
            TokenKind::Plus => {
                self.bump();
                return self.unary();
            }
            _ => return self.power(),
        };

        self.bump();
        let operand = self.unary()?;
        let span = joined(start, operand.span);
        let kind = ExprKind::Unary(op, Box::new(operand));
        Ok(Expr { kind, span })
    }

    fn power(&mut self) -> Result<Expr, SpecError> {
        let base = self.postfix()?;
        if !self.eat(&TokenKind::DoubleStar) {
            return Ok(base);
        }

        let exponent = self.unary()?;
        let span = joined(base.span, exponent.span);
        let kind = ExprKind::Binary(BinaryOperator::Pow, Box::new(base), Box::new(exponent));
        Ok(Expr { kind, span })
    }

    fn postfix(&mut self) -> Result<Expr, SpecError> {
        let mut expr = self.atom()?;
        let mut links = 0;
        loop {
            if matches!(
                self.peek().kind,
                TokenKind::LBracket | TokenKind::Dot | TokenKind::LParen
            ) {
                links = self.chained(links)?;
            }
            let kind = match self.peek().kind {
                TokenKind::LBracket => {
                    self.bump();
                    let items = self.subscript_items()?;
                    ExprKind::Subscript {
                        base: Box::new(expr),
                        items,
                    }
                }
                TokenKind::Dot => {
                    self.bump();
                    let name = self.ident()?;
                    ExprKind::Attribute {
                        base: Box::new(expr),
                        name,
                    }
                }
                TokenKind::LParen => {
                    self.bump();
                    let (args, generators) = self.call_arguments()?;
                    ExprKind::Call {
                        callee: Box::new(expr),
                        args,
                        generators,
                    }
                }
                _ => return Ok(expr),
            };

            let span = joined(expr_start(&kind), self.previous_span());
            expr = Expr { kind, span };
        }
    }

    fn subscript_items(&mut self) -> Result<Vec<SubscriptItem>, SpecError> {
        let mut items = Vec::new();
        loop {
            let start = match self.peek().kind {
                TokenKind::Colon => None,
                _ => Some(self.expr()?),
            };

            let item = match (self.eat(&TokenKind::Colon), start) {
                (false, Some(at)) => SubscriptItem::At(at),
                (false, None) => unreachable!("a subscript without ':' starts with an expression"),
                (true, start) => {
                    let end = match self.peek().kind {
                        TokenKind::Comma | TokenKind::RBracket => None,
                        _ => Some(self.expr()?),
                    };
                    SubscriptItem::Slice { start, end }
                }
            };
            items.push(item);

            if !self.eat(&TokenKind::Comma) {
                self.expect(TokenKind::RBracket)?;
                return Ok(items);
            }
        }
    }

    fn call_arguments(&mut self) -> Result<(Vec<Argument>, Vec<Generator>), SpecError> {
        let mut args = Vec::new();
        let mut generators = Vec::new();

        while !self.eat(&TokenKind::RParen) {
            if !args.is_empty() {
                self.expect(TokenKind::Comma)?;
            }

            let keyword = match (&self.peek().kind, self.peek_at(1)) {
                (TokenKind::Ident(_), TokenKind::Assign) => {
                    let keyword = self.ident()?;
                    self.bump();
                    Some(keyword)
                }
                _ => None,
            };
            args.push(Argument {
                keyword,
                value: self.expr()?,
            });

            while self.at_word("for") {
                if generators.len() == MAX_FOR_CLAUSES {
                    return Err(SpecError::at(
                        self.peek().span,
                        ErrorKind::TooManyForClauses,
                    ));
                }
                generators.push(self.generator()?);
            }
            if !generators.is_empty() {
                self.expect(TokenKind::RParen)?;
                break;
            }
        }
        Ok((args, generators))
    }

    fn generator(&mut self) -> Result<Generator, SpecError> {
        let start = self.bump().span;
        let var = self.ident()?;

        let range = match self.at_word("in") {
            true => {
                self.bump();
                self.word("range")?;
                self.expect(TokenKind::LParen)?;
                let first = self.expr()?;
                let range = match self.eat(&TokenKind::Comma) {
                    true => ForRange::Between(first, self.expr()?),
                    false => ForRange::To(first),
                };
                self.expect(TokenKind::RParen)?;
                range
            }
            false => ForRange::Inferred,
        };

        let span = joined(start, self.previous_span());
        Ok(Generator { var, range, span })
    }

    fn atom(&mut self) -> Result<Expr, SpecError> {
        let token = self.peek().clone();
        let kind = match token.kind {
            TokenKind::Int(value) => ExprKind::Int(value),
            TokenKind::Float(value) => ExprKind::Float(value),
            TokenKind::Ident(name) => ExprKind::Name(name),
            TokenKind::LParen => return self.parenthesized(),
            _ => return Err(self.unexpected("a number, a name or '('")),
        };

        self.bump();
        Ok(Expr {
            kind,
            span: token.span,
        })
    }

    fn parenthesized(&mut self) -> Result<Expr, SpecError> {
        let start = self.bump().span;
        let mut items = vec![self.expr()?];
        while self.eat(&TokenKind::Comma) {
            items.push(self.expr()?);
        }
        let end = self.expect(TokenKind::RParen)?.span;

        match items.len() {
            1 => Ok(items.pop().expect("one item")),
            _ => Ok(Expr {
                kind: ExprKind::Tuple(items),
                span: joined(start, end),
            }),
        }
    }
}

/// Where a postfix expression starts: where its innermost base starts.
fn expr_start(kind: &ExprKind) -> Span {
    match kind {
        ExprKind::Subscript { base, .. }
        | ExprKind::Attribute { base, .. }
        | ExprKind::Call { callee: base, .. } => base.span,
        _ => unreachable!("only postfix expressions extend a base"),
    }
}
