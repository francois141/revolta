use std::fmt;

use revolta_common::span::Span;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Int(u64),
    Float(f64),
    LBracket,
    RBracket,
    LParen,
    RParen,
    Comma,
    Colon,
    Dot,
    Assign,
    Plus,
    Minus,
    Star,
    Slash,
    DoubleSlash,
    Percent,
    DoubleStar,
    At,
    Ampersand,
    Pipe,
    Caret,
    Tilde,
    ShiftLeft,
    ShiftRight,
    Equal,
    NotEqual,
    Less,
    LessEq,
    Greater,
    GreaterEq,
    /// The end of a statement: a line break outside brackets.
    Newline,
    Eof,
}

impl TokenKind {
    /// Whether a line ending with this token continues on the next, as no statement
    /// ends with an operator, `=`, `,`, `:` or `.`.
    pub fn expects_more(&self) -> bool {
        matches!(self, Self::Assign | Self::Comma | Self::Colon | Self::Dot)
            || self.is_binary_operator()
    }

    /// Whether a line starting with this token continues the statement above, as no
    /// statement starts with a binary operator.
    pub fn continues_line(&self) -> bool {
        self.is_binary_operator()
    }

    fn is_binary_operator(&self) -> bool {
        matches!(
            self,
            Self::Plus
                | Self::Minus
                | Self::Star
                | Self::Slash
                | Self::DoubleSlash
                | Self::Percent
                | Self::DoubleStar
                | Self::At
                | Self::Ampersand
                | Self::Pipe
                | Self::Caret
                | Self::ShiftLeft
                | Self::ShiftRight
                | Self::Equal
                | Self::NotEqual
                | Self::Less
                | Self::LessEq
                | Self::Greater
                | Self::GreaterEq
        )
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let symbol = match self {
            Self::Ident(name) => return write!(f, "'{name}'"),
            Self::Int(value) => return write!(f, "'{value}'"),
            Self::Float(value) => return write!(f, "'{value}'"),
            Self::Newline => return write!(f, "the end of the line"),
            Self::Eof => return write!(f, "the end of the file"),
            Self::LBracket => "[",
            Self::RBracket => "]",
            Self::LParen => "(",
            Self::RParen => ")",
            Self::Comma => ",",
            Self::Colon => ":",
            Self::Dot => ".",
            Self::Assign => "=",
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Star => "*",
            Self::Slash => "/",
            Self::DoubleSlash => "//",
            Self::Percent => "%",
            Self::DoubleStar => "**",
            Self::At => "@",
            Self::Ampersand => "&",
            Self::Pipe => "|",
            Self::Caret => "^",
            Self::Tilde => "~",
            Self::ShiftLeft => "<<",
            Self::ShiftRight => ">>",
            Self::Equal => "==",
            Self::NotEqual => "!=",
            Self::Less => "<",
            Self::LessEq => "<=",
            Self::Greater => ">",
            Self::GreaterEq => ">=",
        };
        write!(f, "'{symbol}'")
    }
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}
