//! A JSON row's paths as nested objects: `a.b` is key `b` of object `a`.

use std::collections::BTreeMap;

/// The most segments a path is nested by; a longer path stays one dotted
/// key of the top object. The same as the deepest nesting an insert takes.
pub const MAX_DEPTH: usize = 1000;

/// A value, or an object of keys and their nodes, in key order.
pub enum Node<T> {
    Leaf(T),
    Obj(Vec<(String, Node<T>)>),
}

/// The paths of a row, put in with [`Paths::insert`].
pub struct Paths<T> {
    root: Trie<T>,
    /// Paths of more than [`MAX_DEPTH`] segments.
    long: Vec<(String, T)>,
}

struct Trie<T> {
    value: Option<T>,
    kids: BTreeMap<String, Trie<T>>,
}

impl<T> Trie<T> {
    fn new() -> Trie<T> {
        Trie {
            value: None,
            kids: BTreeMap::new(),
        }
    }
}

impl<T> Default for Paths<T> {
    fn default() -> Self {
        Paths {
            root: Trie::new(),
            long: Vec::new(),
        }
    }
}

impl<T> Paths<T> {
    /// Puts `v` at the dotted `path`.
    pub fn insert(&mut self, path: &str, v: T) {
        if path.split('.').nth(MAX_DEPTH).is_some() {
            self.long.push((path.to_string(), v));
            return;
        }
        let mut t = &mut self.root;
        for s in path.split('.') {
            t = t.kids.entry(s.to_string()).or_insert_with(Trie::new);
        }
        t.value = Some(v);
    }

    /// The top object. A path that has both a value and paths below it
    /// keeps its value under its key, and each path below goes under its
    /// dotted key beside it: `{"a": 1, "a.b": 2}`.
    pub fn into_obj(self) -> Vec<(String, Node<T>)> {
        let mut out = Vec::new();
        objects(self.root.kids, &mut out);
        out.extend(self.long.into_iter().map(|(k, v)| (k, Node::Leaf(v))));
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

/// The entries of an object whose keys are `kids`.
fn objects<T>(kids: BTreeMap<String, Trie<T>>, out: &mut Vec<(String, Node<T>)>) {
    for (k, t) in kids {
        match t.value {
            None => {
                let mut o = Vec::new();
                objects(t.kids, &mut o);
                out.push((k, Node::Obj(o)));
            }
            Some(v) => {
                out.push((k.clone(), Node::Leaf(v)));
                dotted(&k, t.kids, out);
            }
        }
    }
}

/// The paths of `kids` below `prefix`, each a leaf under its dotted key.
fn dotted<T>(prefix: &str, kids: BTreeMap<String, Trie<T>>, out: &mut Vec<(String, Node<T>)>) {
    for (k, t) in kids {
        let p = format!("{prefix}.{k}");
        if let Some(v) = t.value {
            out.push((p.clone(), Node::Leaf(v)));
        }
        dotted(&p, t.kids, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn show(m: &[(String, Node<i32>)]) -> String {
        let parts: Vec<String> = m
            .iter()
            .map(|(k, n)| match n {
                Node::Leaf(v) => format!("{k}={v}"),
                Node::Obj(o) => format!("{k}:{{{}}}", show(o)),
            })
            .collect();
        parts.join(",")
    }

    fn of(paths: &[(&str, i32)]) -> String {
        let mut p = Paths::default();
        for &(k, v) in paths {
            p.insert(k, v);
        }
        show(&p.into_obj())
    }

    #[test]
    fn a_value_and_paths_below_are_both_kept() {
        assert_eq!(of(&[("x", 1), ("x.y", 2)]), "x=1,x.y=2");
        assert_eq!(of(&[("x.y", 2), ("x", 1)]), "x=1,x.y=2");
        assert_eq!(
            of(&[("q.x", 1), ("q.x.y.z", 2), ("q.x.w", 3), ("q.v", 4)]),
            "q:{v=4,x=1,x.w=3,x.y.z=2}"
        );
    }

    #[test]
    fn odd_segments_are_keys() {
        assert_eq!(
            of(&[("", 1), ("a..b", 2), ("a b.c", 3)]),
            "=1,a:{:{b=2}},a b:{c=3}"
        );
    }

    #[test]
    fn a_path_past_the_depth_limit_is_one_key() {
        let at = vec!["a"; MAX_DEPTH].join(".");
        let past = vec!["b"; MAX_DEPTH + 1].join(".");
        let mut p = Paths::default();
        p.insert(&at, 1);
        p.insert(&past, 2);
        let o = p.into_obj();
        assert_eq!(o.len(), 2);
        assert!(matches!(&o[1], (k, Node::Leaf(2)) if *k == past));
        let mut n = &o[0];
        for _ in 1..MAX_DEPTH {
            let Node::Obj(m) = &n.1 else { panic!() };
            n = &m[0];
        }
        assert!(matches!(n, (k, Node::Leaf(1)) if k == "a"));
    }
}
