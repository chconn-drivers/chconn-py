//! A JSON row's paths as nested objects: `a.b` is key `b` of object `a`.

use std::collections::BTreeMap;

/// A value, or an object of paths below.
pub enum Node<T> {
    Leaf(T),
    Obj(BTreeMap<String, Node<T>>),
}

/// Puts `v` at the dotted `path` of `root`. A path that has both a value
/// and paths below it is an object: the value is dropped, whichever came
/// first.
pub fn insert<T>(root: &mut BTreeMap<String, Node<T>>, path: &str, v: T) {
    let mut segs = path.split('.');
    // `split` gives at least one part, the empty path's "".
    let last = segs.next_back().unwrap_or_default();
    let mut map = root;
    for s in segs {
        let node = map
            .entry(s.to_string())
            .or_insert_with(|| Node::Obj(BTreeMap::new()));
        if let Node::Leaf(_) = node {
            *node = Node::Obj(BTreeMap::new());
        }
        let Node::Obj(m) = node else {
            unreachable!("made an object above")
        };
        map = m;
    }
    if !matches!(map.get(last), Some(Node::Obj(_))) {
        map.insert(last.to_string(), Node::Leaf(v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn show(m: &BTreeMap<String, Node<i32>>) -> String {
        let parts: Vec<String> = m
            .iter()
            .map(|(k, n)| match n {
                Node::Leaf(v) => format!("{k}={v}"),
                Node::Obj(o) => format!("{k}:{{{}}}", show(o)),
            })
            .collect();
        parts.join(",")
    }

    #[test]
    fn the_object_wins_in_either_order() {
        let mut a = BTreeMap::new();
        insert(&mut a, "x", 1);
        insert(&mut a, "x.y", 2);
        let mut b = BTreeMap::new();
        insert(&mut b, "x.y", 2);
        insert(&mut b, "x", 1);
        assert_eq!(show(&a), "x:{y=2}");
        assert_eq!(show(&b), "x:{y=2}");
    }

    #[test]
    fn odd_segments_are_keys() {
        let mut m = BTreeMap::new();
        insert(&mut m, "", 1);
        insert(&mut m, "a..b", 2);
        insert(&mut m, "a b.c", 3);
        assert_eq!(show(&m), "=1,a:{:{b=2}},a b:{c=3}");
    }
}
