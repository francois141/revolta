use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Node(pub usize);

#[derive(Debug)]
pub struct Cut {
    source_side: Vec<bool>,
}

impl Cut {
    pub fn on_source_side(&self, node: Node) -> bool {
        self.source_side[node.0]
    }
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    to: Node,
    capacity: u128,
}

// Each edge and its residual occupy consecutive slots so `e ^ 1` selects the reverse edge.
#[derive(Debug)]
pub struct Network {
    edges: Vec<Edge>,
    out: Vec<Vec<usize>>,
}

impl Network {
    pub fn new(nodes: usize) -> Network {
        Network {
            edges: Vec::new(),
            out: vec![Vec::new(); nodes],
        }
    }

    pub fn add(&mut self, from: Node, to: Node, capacity: u128) {
        self.out[from.0].push(self.edges.len());
        self.edges.push(Edge { to, capacity });
        self.out[to.0].push(self.edges.len());
        self.edges.push(Edge {
            to: from,
            capacity: 0,
        });
    }

    pub fn min_cut(mut self, source: Node, sink: Node) -> Cut {
        assert_ne!(source, sink);

        while let Some(level) = self.levels(source, sink) {
            let mut next = vec![0usize; self.out.len()];
            while self.augment(source, sink, u128::MAX, &level, &mut next) > 0 {}
        }

        Cut {
            source_side: self.reachable(source),
        }
    }

    fn levels(&self, source: Node, sink: Node) -> Option<Vec<Option<u32>>> {
        let mut level = vec![None; self.out.len()];
        level[source.0] = Some(0);
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            let depth = level[u.0].expect("queued nodes have a level");
            for &e in &self.out[u.0] {
                let Edge { to, capacity } = self.edges[e];
                if capacity > 0 && level[to.0].is_none() {
                    level[to.0] = Some(depth + 1);
                    queue.push_back(to);
                }
            }
        }
        level[sink.0].map(|_| level)
    }

    fn augment(
        &mut self,
        u: Node,
        sink: Node,
        limit: u128,
        level: &[Option<u32>],
        next: &mut [usize],
    ) -> u128 {
        if u == sink {
            return limit;
        }
        while next[u.0] < self.out[u.0].len() {
            let e = self.out[u.0][next[u.0]];
            let Edge { to, capacity } = self.edges[e];
            let deeper = matches!((level[u.0], level[to.0]), (Some(a), Some(b)) if b == a + 1);
            if capacity > 0 && deeper {
                let pushed = self.augment(to, sink, limit.min(capacity), level, next);
                if pushed > 0 {
                    self.edges[e].capacity -= pushed;
                    self.edges[e ^ 1].capacity += pushed;
                    return pushed;
                }
            }
            next[u.0] += 1;
        }
        0
    }

    fn reachable(&self, source: Node) -> Vec<bool> {
        let mut seen = vec![false; self.out.len()];
        seen[source.0] = true;
        let mut stack = vec![source];
        while let Some(u) = stack.pop() {
            for &e in &self.out[u.0] {
                let Edge { to, capacity } = self.edges[e];
                if capacity > 0 && !seen[to.0] {
                    seen[to.0] = true;
                    stack.push(to);
                }
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_cut_reroutes_flow_through_a_reverse_edge() {
        let [source, a, b, c, d, sink] = [0, 1, 2, 3, 4, 5].map(Node);
        let mut network = Network::new(6);
        network.add(source, a, 1);
        network.add(source, b, 2);

        network.add(a, c, 1);
        network.add(a, d, 1);
        network.add(b, c, 2);
        network.add(c, sink, 1);
        network.add(d, sink, 1);

        let cut = network.min_cut(source, sink);
        assert!([source, b, c].into_iter().all(|v| cut.on_source_side(v)));
        assert!([a, d, sink].into_iter().all(|v| !cut.on_source_side(v)));
    }
}
