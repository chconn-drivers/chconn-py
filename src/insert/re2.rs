//! `SKIP REGEXP` patterns, matched as the server's RE2 matches them. The
//! `regex` crate shares most of RE2's syntax; what it reads in another way
//! is put in RE2's meaning, or refused.

use regex::bytes::Regex;
use regex_syntax::ast::{self, Ast, ClassPerlKind, ClassSetBinaryOp, ClassSetItem, Visitor};

/// The letters whose other case the crate knows and the server's older
/// Unicode tables do not.
const NEWER_CASES: [(char, char); 7] = [
    ('\u{19b}', '\u{19b}'),
    ('\u{264}', '\u{264}'),
    ('\u{1c89}', '\u{1c8a}'),
    ('\u{a7cb}', '\u{a7cd}'),
    ('\u{a7da}', '\u{a7dc}'),
    ('\u{10d50}', '\u{10d65}'),
    ('\u{10d70}', '\u{10d85}'),
];

pub struct Re2 {
    re: Regex,
    /// It matches the empty path, that of the row's object: all is skipped.
    root: bool,
    any_case: bool,
}

impl Re2 {
    /// `pattern`, to match anywhere in a path (`search`) or a whole path.
    /// An error says what in it is not read as the server reads it.
    pub fn new(pattern: &str, search: bool) -> Result<Re2, String> {
        let ast = ast::parse::Parser::new()
            .parse(pattern)
            .map_err(|e| e.kind().to_string())?;
        let t = ast::visit(
            &ast,
            Translate {
                pattern,
                out: String::new(),
                done: 0,
                any_case: false,
            },
        )?;
        let re = match search {
            true => t.out,
            false => format!(r"\A(?:{})\z", t.out),
        };
        let re = Regex::new(&re).map_err(|e| e.to_string())?;
        Ok(Re2 {
            root: re.is_match(b""),
            re,
            any_case: t.any_case,
        })
    }

    /// Whether `path` is skipped; an error when the server may differ.
    pub fn matches(&self, path: &str) -> Result<bool, String> {
        if self.root {
            return Ok(true);
        }
        if self.any_case
            && let Some(c) = path
                .chars()
                .find(|c| NEWER_CASES.iter().any(|(a, b)| (a..=b).contains(&c)))
        {
            return Err(format!("the other case of '{c}' is new in Unicode"));
        }
        Ok(self.re.is_match(path.as_bytes()))
    }
}

/// Copies a pattern, with the parts that differ in RE2's meaning.
struct Translate<'a> {
    pattern: &'a str,
    out: String,
    /// How much of `pattern` is in `out`.
    done: usize,
    any_case: bool,
}

impl Translate<'_> {
    fn put(&mut self, span: &ast::Span, new: &str) {
        self.out
            .push_str(&self.pattern[self.done..span.start.offset]);
        self.out.push_str(new);
        self.done = span.end.offset;
    }

    /// `\d`, `\s` and `\w` are ASCII in RE2, and `\s` has no `\v`.
    fn perl(&mut self, c: &ast::ClassPerl) {
        let not = if c.negated { "^" } else { "" };
        let set = match c.kind {
            ClassPerlKind::Digit => "0-9",
            ClassPerlKind::Space => r"\t\n\f\r ",
            ClassPerlKind::Word => "0-9A-Za-z_",
        };
        self.put(&c.span, &format!("[{not}{set}]"));
    }

    fn flags(&mut self, flags: &ast::Flags) -> Result<(), String> {
        use ast::Flag as F;
        for item in &flags.items {
            match item.kind {
                ast::FlagsItemKind::Flag(F::CaseInsensitive) => self.any_case = true,
                ast::FlagsItemKind::Negation
                | ast::FlagsItemKind::Flag(F::MultiLine | F::DotMatchesNewLine | F::SwapGreed) => {}
                ast::FlagsItemKind::Flag(_) => return Err(self.what(&item.span)),
            }
        }
        Ok(())
    }

    fn what(&self, span: &ast::Span) -> String {
        format!("'{}'", &self.pattern[span.start.offset..span.end.offset])
    }
}

/// Whether RE2 reads `s` as a counted repetition: `{n}`, `{n,}` or `{n,m}`,
/// with no spaces and no leading zeros. It takes others as text.
fn counted(s: &str) -> bool {
    let number = |n: &str| {
        n.bytes().all(|c| c.is_ascii_digit()) && !n.is_empty() && (n == "0" || !n.starts_with('0'))
    };
    let s = s.strip_suffix('?').unwrap_or(s);
    match s.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        Some(s) => match s.split_once(',') {
            Some((n, m)) => number(n) && (m.is_empty() || number(m)),
            None => number(s),
        },
        None => false,
    }
}

impl Visitor for Translate<'_> {
    type Output = Self;
    type Err = String;

    fn finish(mut self) -> Result<Self, String> {
        self.out.push_str(&self.pattern[self.done..]);
        Ok(self)
    }

    fn visit_pre(&mut self, ast: &Ast) -> Result<(), String> {
        use ast::AssertionKind as A;
        match ast {
            Ast::ClassPerl(c) => self.perl(c),
            Ast::Assertion(a) => match a.kind {
                A::StartLine | A::EndLine | A::StartText | A::EndText => {}
                A::WordBoundary => self.put(&a.span, r"(?-u:\b)"),
                A::NotWordBoundary => self.put(&a.span, r"(?-u:\B)"),
                _ => return Err(self.what(&a.span)),
            },
            Ast::Repetition(r)
                if matches!(r.op.kind, ast::RepetitionKind::Range(_))
                    && !counted(&self.pattern[r.op.span.start.offset..r.op.span.end.offset]) =>
            {
                return Err(self.what(&r.op.span));
            }
            Ast::Flags(f) => self.flags(&f.flags)?,
            Ast::Group(g) => {
                if let ast::GroupKind::NonCapturing(f) = &g.kind {
                    self.flags(f)?;
                }
            }
            // In RE2 these begin a range.
            Ast::ClassBracketed(c) => {
                let set = &self.pattern[c.span.start.offset + 1..c.span.end.offset];
                let set = set.strip_prefix('^').unwrap_or(set);
                if set.starts_with("]-") || set.starts_with("--") {
                    return Err(self.what(&c.span));
                }
            }
            // The server's Unicode tables are older.
            Ast::ClassUnicode(c) => return Err(self.what(&c.span)),
            _ => {}
        }
        Ok(())
    }

    fn visit_class_set_item_pre(&mut self, item: &ClassSetItem) -> Result<(), String> {
        match item {
            ClassSetItem::Perl(c) => self.perl(c),
            ClassSetItem::Unicode(c) => return Err(self.what(&c.span)),
            // A `[` in a class is a plain character in RE2.
            ClassSetItem::Bracketed(c) => return Err(self.what(&c.span)),
            _ => {}
        }
        Ok(())
    }

    /// `&&`, `--` and `~~` are plain characters in RE2.
    fn visit_class_set_binary_op_pre(&mut self, op: &ClassSetBinaryOp) -> Result<(), String> {
        Err(self.what(&op.span))
    }
}
