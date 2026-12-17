//! Source text to tokens. A line break ends a statement, except inside brackets, after a
//! token that expects more, or before a line that starts with a binary operator.

use revolta_common::span::Span;

use super::token::{Token, TokenKind};
use crate::error::{ErrorKind, SpecError};

pub fn tokenize(source: &str) -> Result<Vec<Token>, SpecError> {
    let mut lexer = Lexer {
        source,
        bytes: source.as_bytes(),
        pos: 0,
    };

    let mut raw = Vec::new();
    loop {
        let token = lexer.next_token()?;
        let at_end = token.kind == TokenKind::Eof;
        raw.push(token);
        if at_end {
            break;
        }
    }

    Ok(statement_breaks(raw))
}

/// Keeps a line break only where it ends a statement: outside brackets, after a token
/// that can end one, and before a line that does not continue it.
fn statement_breaks(raw: Vec<Token>) -> Vec<Token> {
    let mut tokens: Vec<Token> = Vec::with_capacity(raw.len());
    let mut depth = 0usize;
    let mut pending_break: Option<Token> = None;

    for token in raw {
        match token.kind {
            TokenKind::Newline => {
                let ends_statement =
                    depth == 0 && tokens.last().is_some_and(|last| !last.kind.expects_more());
                if ends_statement && pending_break.is_none() {
                    pending_break = Some(token);
                }
                continue;
            }
            TokenKind::LBracket | TokenKind::LParen => depth += 1,
            TokenKind::RBracket | TokenKind::RParen => depth = depth.saturating_sub(1),
            _ => {}
        }

        if let Some(line_break) = pending_break.take()
            && !token.kind.continues_line()
        {
            tokens.push(line_break);
        }
        tokens.push(token);
    }

    tokens
}

struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl Lexer<'_> {
    fn peek(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn skip_blanks_and_comments(&mut self) {
        loop {
            match self.peek(0) {
                Some(b' ' | b'\t' | b'\r') => self.pos += 1,
                Some(b'#') => {
                    while !matches!(self.peek(0), None | Some(b'\n')) {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn next_token(&mut self) -> Result<Token, SpecError> {
        self.skip_blanks_and_comments();
        let start = self.pos;

        let kind = match self.peek(0) {
            None => TokenKind::Eof,
            Some(b'0'..=b'9') => self.number()?,
            Some(b'.') if matches!(self.peek(1), Some(b'0'..=b'9')) => self.number()?,
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'_') => self.identifier(),
            Some(_) => self.symbol()?,
        };

        Ok(Token {
            kind,
            span: Span::new(start, self.pos),
        })
    }

    fn identifier(&mut self) -> TokenKind {
        let start = self.pos;
        while matches!(
            self.peek(0),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_')
        ) {
            self.pos += 1;
        }
        TokenKind::Ident(self.source[start..self.pos].to_string())
    }

    fn digits(&mut self) {
        while matches!(self.peek(0), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
    }

    /// Whether an exponent such as `e5` or `E-3` starts `offset` bytes ahead.
    fn exponent_at(&self, offset: usize) -> bool {
        let sign = matches!(self.peek(offset + 1), Some(b'+' | b'-')) as usize;
        matches!(self.peek(offset), Some(b'e' | b'E'))
            && matches!(self.peek(offset + 1 + sign), Some(b'0'..=b'9'))
    }

    fn number(&mut self) -> Result<TokenKind, SpecError> {
        let start = self.pos;
        self.digits();

        // `1.` and `1.e5` are floats, but `x.T` and a method's `.` follow names, never
        // numbers.
        let mut is_float = false;
        let letter_follows = matches!(self.peek(1), Some(b'a'..=b'z' | b'A'..=b'Z' | b'_'));
        if self.peek(0) == Some(b'.') && (!letter_follows || self.exponent_at(1)) {
            is_float = true;
            self.pos += 1;
            self.digits();
        }

        if self.exponent_at(0) {
            is_float = true;
            let sign = matches!(self.peek(1), Some(b'+' | b'-')) as usize;
            self.pos += 1 + sign;
            self.digits();
        }

        let text = &self.source[start..self.pos];
        let invalid = || {
            SpecError::at(
                Span::new(start, self.pos),
                ErrorKind::InvalidNumber(text.to_string()),
            )
        };
        match is_float {
            true => match text.parse::<f64>() {
                Ok(value) if value.is_finite() => Ok(TokenKind::Float(value)),
                _ => Err(invalid()),
            },
            false => text.parse().map(TokenKind::Int).map_err(|_| invalid()),
        }
    }

    fn symbol(&mut self) -> Result<TokenKind, SpecError> {
        let (kind, len) = match (self.bytes[self.pos], self.peek(1)) {
            (b'\n', _) => (TokenKind::Newline, 1),
            (b'/', Some(b'/')) => (TokenKind::DoubleSlash, 2),
            (b'*', Some(b'*')) => (TokenKind::DoubleStar, 2),
            (b'<', Some(b'<')) => (TokenKind::ShiftLeft, 2),
            (b'>', Some(b'>')) => (TokenKind::ShiftRight, 2),
            (b'=', Some(b'=')) => (TokenKind::Equal, 2),
            (b'!', Some(b'=')) => (TokenKind::NotEqual, 2),
            (b'<', Some(b'=')) => (TokenKind::LessEq, 2),
            (b'>', Some(b'=')) => (TokenKind::GreaterEq, 2),
            (b'[', _) => (TokenKind::LBracket, 1),
            (b']', _) => (TokenKind::RBracket, 1),
            (b'(', _) => (TokenKind::LParen, 1),
            (b')', _) => (TokenKind::RParen, 1),
            (b',', _) => (TokenKind::Comma, 1),
            (b':', _) => (TokenKind::Colon, 1),
            (b'.', _) => (TokenKind::Dot, 1),
            (b'=', _) => (TokenKind::Assign, 1),
            (b'+', _) => (TokenKind::Plus, 1),
            (b'-', _) => (TokenKind::Minus, 1),
            (b'*', _) => (TokenKind::Star, 1),
            (b'/', _) => (TokenKind::Slash, 1),
            (b'%', _) => (TokenKind::Percent, 1),
            (b'@', _) => (TokenKind::At, 1),
            (b'&', _) => (TokenKind::Ampersand, 1),
            (b'|', _) => (TokenKind::Pipe, 1),
            (b'^', _) => (TokenKind::Caret, 1),
            (b'~', _) => (TokenKind::Tilde, 1),
            (b'<', _) => (TokenKind::Less, 1),
            (b'>', _) => (TokenKind::Greater, 1),
            _ => {
                let c = self.source[self.pos..].chars().next().unwrap_or('?');
                let span = Span::new(self.pos, self.pos + c.len_utf8());
                return Err(SpecError::at(span, ErrorKind::UnexpectedChar(c)));
            }
        };

        self.pos += len;
        Ok(kind)
    }
}
