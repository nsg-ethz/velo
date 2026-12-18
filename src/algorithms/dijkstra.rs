//! Re-implementation of the dijkstra algorithm that returns a NodeList.

use std::{cmp::Ordering, collections::BinaryHeap};

use fixedbitset::FixedBitSet;
use petgraph::{
    algo::BoundedMeasure,
    graph::IndexType,
    prelude::*,
    visit::{VisitMap, Visitable},
    EdgeType,
};

use super::{
    shortest_path_dag::DagNode,
    shortest_path_tree::{DestinationSpt, DestinationSptNode, SourceSpt, SourceSptNode},
    EdgeList, GraphList, NodeList, ShortestPathDag,
};

/// Compute the shortest-path tree sourced at `root`.
pub fn shortest_path_tree<N, E: BoundedMeasure + Copy, D: EdgeType, Ix: IndexType>(
    graph: &Graph<N, E, D, Ix>,
    root: NodeIndex<Ix>,
) -> SourceSpt<E, Ix> {
    let mut d: NodeList<SourceSptNode<E, Ix>, Ix> = NodeList::new(graph);

    let mut visited = graph.visit_map();
    let mut visit_next = BinaryHeap::new();
    d[root].cost = E::min();
    d[root].dist = 0;
    visit_next.push(MinScored(E::min(), (root, 0)));

    while let Some(MinScored(node_score, (node, dist))) = visit_next.pop() {
        if visited.is_visited(&node) {
            continue;
        }
        for edge in graph.edges(node) {
            let next = edge.target();
            if visited.is_visited(&next) {
                continue;
            }
            let next_cost = node_score + *edge.weight();
            let old_score = d[next].cost;
            if old_score < E::max() {
                // occupied
                if next_cost < old_score {
                    d[next].cost = next_cost;
                    d[next].prev = Some(node);
                    d[next].dist = dist + 1;
                    visit_next.push(MinScored(next_cost, (next, dist + 1)));
                    //predecessor.insert(next.clone(), node.clone());
                }
            } else {
                // vacant
                d[next].cost = next_cost;
                d[next].prev = Some(node);
                d[next].dist = dist + 1;
                visit_next.push(MinScored(next_cost, (next, dist + 1)));
                //predecessor.insert(next.clone(), node.clone());
            }
        }
        visited.visit(node);
    }

    // compute next
    for n in d.idx() {
        if let Some(p) = d[n].prev {
            d[p].next.push(n)
        }
    }

    SourceSpt::from_raw(d, root)
}

/// Compute the shortest-path tree rooted at destination `root`.
pub fn shortest_path_dst_tree<N, E: BoundedMeasure + Copy, D: EdgeType, Ix: IndexType>(
    graph: &Graph<N, E, D, Ix>,
    root: NodeIndex<Ix>,
) -> DestinationSpt<E, Ix> {
    let mut d: NodeList<DestinationSptNode<E, Ix>, Ix> = NodeList::new(graph);

    let mut visited = graph.visit_map();
    let mut visit_next = BinaryHeap::new();
    d[root].cost = E::min();
    d[root].dist = 0;
    visit_next.push(MinScored(E::min(), (root, 0)));

    while let Some(MinScored(node_score, (node, dist))) = visit_next.pop() {
        if visited.is_visited(&node) {
            continue;
        }
        // walk the incoming edges
        for edge in graph.edges_directed(node, Direction::Incoming) {
            let next = edge.source();
            if visited.is_visited(&next) {
                continue;
            }
            let next_cost = node_score + *edge.weight();
            let old_score = d[next].cost;
            if old_score < E::max() {
                // occupied
                if next_cost < old_score {
                    d[next].cost = next_cost;
                    d[next].next = Some(node);
                    d[next].dist = dist + 1;
                    visit_next.push(MinScored(next_cost, (next, dist + 1)));
                    //predecessor.insert(next.clone(), node.clone());
                }
            } else {
                // vacant
                d[next].cost = next_cost;
                d[next].next = Some(node);
                d[next].dist = dist + 1;
                visit_next.push(MinScored(next_cost, (next, dist + 1)));
                //predecessor.insert(next.clone(), node.clone());
            }
        }
        visited.visit(node);
    }

    // compute prev
    for n in d.idx() {
        if let Some(p) = d[n].next {
            d[p].prev.push(n)
        }
    }

    DestinationSpt::from_raw(d, root)
}

/// Compute the shortest-path DAG towards destination `root`.
pub fn shortest_path_dag<N, E: BoundedMeasure + Copy, D: EdgeType, Ix: IndexType>(
    graph: &Graph<N, E, D, Ix>,
    root: NodeIndex<Ix>,
    failures: &EdgeList<bool, Ix>,
) -> ShortestPathDag<E, Ix> {
    let mut d: NodeList<DagNode<E, Ix>, Ix> = NodeList::new(graph);
    let mut toposort: Vec<NodeIndex<Ix>> = Vec::with_capacity(graph.node_count());

    // fill all nodes to point to the root
    d.iter_mut().for_each(|d| d.root = Some(root));

    let mut visited = graph.visit_map();
    let mut visit_next = BinaryHeap::new();
    d[root].cost = E::min();
    d[root].dist = 0;
    toposort.push(root);
    visit_next.push(MinScored(E::min(), root));

    _shortest_path_dag_dijkstra(
        graph,
        failures,
        &mut d,
        &mut toposort,
        &mut visited,
        &mut visit_next,
    );

    toposort.reverse();
    toposort.sort_by(|a, b| d[b].dist.cmp(&d[a].dist));
    ShortestPathDag::from_raw(d, vec![root], toposort)
}

/// The inner (reversed) dijkstra algorithm to compute the shortest-path DAG.
pub fn _shortest_path_dag_dijkstra<N, E: BoundedMeasure + Copy, D: EdgeType, Ix: IndexType>(
    graph: &Graph<N, E, D, Ix>,
    failures: &EdgeList<bool, Ix>,
    d: &mut NodeList<DagNode<E, Ix>, Ix>,
    toposort: &mut Vec<NodeIndex<Ix>>,
    visited: &mut FixedBitSet,
    visit_next: &mut BinaryHeap<MinScored<E, NodeIndex<Ix>>>,
) {
    while let Some(MinScored(node_score, node)) = visit_next.pop() {
        let dist = d[node].dist;
        if visited.is_visited(&node) {
            continue;
        }
        // walk the incoming edges
        for edge in graph.edges_directed(node, Direction::Incoming) {
            let e = edge.id();
            // ignore failed edges
            if failures[e] {
                continue;
            }
            let next = edge.source();
            if visited.is_visited(&next) {
                continue;
            }
            let next_cost = node_score + *edge.weight();
            let old_score = d[next].cost;
            if old_score < E::max() {
                // occupied
                if next_cost < old_score {
                    d[next].cost = next_cost;
                    d[next].next.clear();
                    d[next].next.push((node, e));
                    d[next].dist = dist + 1;
                    visit_next.push(MinScored(next_cost, next));
                } else if next_cost == old_score {
                    d[next].next.push((node, e));
                    d[next].dist = d[next].dist.max(dist + 1);
                }
            } else {
                // vacant
                d[next].cost = next_cost;
                d[next].next.push((node, e));
                d[next].dist = dist + 1;
                visit_next.push(MinScored(next_cost, next));
                // push the node in the toposort at the end (probably higher than all the others.)
                toposort.push(next);
            }
        }
        visited.visit(node);
    }
}

/// Compute the shortest-path DAG towards destination `root`. with the given set of failures.
///
/// The original DAG `source` must be created with a subset of the `failures`, i.e., it cannot
/// contain a failure that is not in `failures`.
pub fn add_failures<N, E: BoundedMeasure + Copy, D: EdgeType, Ix: IndexType>(
    source: &ShortestPathDag<E, Ix>,
    graph: &Graph<N, E, D, Ix>,
    failures: &EdgeList<bool, Ix>,
) -> (ShortestPathDag<E, Ix>, bool) {
    let mut d: NodeList<DagNode<E, Ix>, Ix> = NodeList::new(graph);
    let roots = source.roots().to_vec();
    assert_eq!(roots.len(), 1); // Add failure only on DAGS with a single root!
    let root = roots[0];

    let mut changed = graph.visit_map();
    let mut toposort: Vec<NodeIndex<Ix>> = Vec::with_capacity(graph.node_count());

    // fill all nodes to point to the root
    d.iter_mut().for_each(|d| d.root = Some(root));

    // go through the source DAG and remember all nodes that remain unchanged
    for &r in source.toposort().iter().rev() {
        let old_info = &source.d[r];
        // if next is empty, but `r` is in the toposort, that means that r is a root.
        if old_info.next.is_empty() {
            debug_assert_eq!(old_info.cost, E::default());
            // just insert the same info and continue with the next node
            d[r] = old_info.clone();
            // also add it to the toposort
            toposort.push(r);
            continue;
        }
        // construct the new next-hop list by only taking those that didn't change themselves, or
        // that idn't fail.
        let next = old_info
            .next
            .iter()
            .copied()
            .filter(|(nh, e)| !failures[*e] && !changed[nh.index()])
            .collect::<Vec<_>>();
        // check if the next-hop has changed
        if next.is_empty() {
            // all next-hops have either changed or the link to them failed! That means this node
            // must change as well.
            changed.insert(r.index());
        } else {
            // keep the same info in the tree
            let dist = next.iter().map(|(nh, _)| d[*nh].dist).max().unwrap() + 1;
            d[r] = DagNode {
                next,
                cost: old_info.cost,
                dist,
                root: old_info.root,
            };
            toposort.push(r);
        }
    }

    // changed now contains all routers that have changed. If nothing has changed, then we can
    // early-return here.
    if changed.is_clear() {
        // clone the toposort, will remain the same
        return (
            ShortestPathDag::from_raw(d, roots, source.toposort().to_vec()),
            false,
        );
    }

    // if something has changed, we need to repeat the dijkstra, but only with edges that go to
    // nodes that have changed.

    // all nodes that have changed, we consider not yet visited.
    let mut visited = changed.clone();
    visited.toggle_range(..);
    // construct the visit_next from all nodes that we have visited
    let mut visit_next = BinaryHeap::new();

    // go through all nodes in the current toposort and put their next-hops into the visit_next
    // (assuming they are not changed.)
    for nh in toposort.clone() {
        let nh_node = &d[nh];
        let (nh_cost, nh_dist, nh_root) = (nh_node.cost, nh_node.dist, nh_node.root);
        // go through all incoming edges of nh
        for edge in graph.edges_directed(nh, Direction::Incoming) {
            let (n, e, weight) = (edge.source(), edge.id(), *edge.weight());
            if !changed.contains(n.index()) {
                continue; // skip if next-hop was never changed
            }
            if failures[e] {
                continue; // skip if edge has failed
            }
            // update the next hop
            let new_cost = nh_cost + weight;
            let node = &mut d[n];
            let cur_cost = if node.has_nh() { node.cost } else { E::max() };
            if node.has_nh() && node.cost < new_cost {
                continue; // skip, current cost is better
            }
            if !node.has_nh() {
                toposort.push(n); // add the node to the toposort
            }
            match new_cost.partial_cmp(&cur_cost).unwrap() {
                Ordering::Less => {
                    node.root = nh_root;
                    node.cost = new_cost;
                    node.dist = nh_dist + 1;
                    node.next = vec![(nh, e)];
                    // visit that node next
                    visit_next.push(MinScored(new_cost, n))
                }
                Ordering::Equal => {
                    // update the information
                    node.next.push((nh, e));
                    node.dist = node.dist.max(nh_dist + 1);
                    node.root = nh_root;
                    // no need to visit that node next, we already did so.
                }
                Ordering::Greater => {} // nothing to update
            }
        }
    }

    _shortest_path_dag_dijkstra(
        graph,
        failures,
        &mut d,
        &mut toposort,
        &mut visited,
        &mut visit_next,
    );

    toposort.reverse();
    toposort.sort_by(|a, b| d[b].dist.cmp(&d[a].dist));
    (ShortestPathDag::from_raw(d, roots, toposort), true)
}

/// `MinScored<K, T>` holds a score `K` and a scored object `T` in
/// a pair for use with a `BinaryHeap`.
///
/// `MinScored` compares in reverse order by the score, so that we can
/// use `BinaryHeap` as a min-heap to extract the score-value pair with the
/// least score.
///
/// **Note:** `MinScored` implements a total order (`Ord`), so that it is
/// possible to use float types as scores.
#[derive(Copy, Clone, Debug)]
pub struct MinScored<K, T>(pub K, pub T);

impl<K: PartialOrd, T> PartialEq for MinScored<K, T> {
    #[inline]
    fn eq(&self, other: &MinScored<K, T>) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<K: PartialOrd, T> Eq for MinScored<K, T> {}

impl<K: PartialOrd, T> PartialOrd for MinScored<K, T> {
    #[inline]
    fn partial_cmp(&self, other: &MinScored<K, T>) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: PartialOrd, T> Ord for MinScored<K, T> {
    #[inline]
    fn cmp(&self, other: &MinScored<K, T>) -> Ordering {
        let a = &self.0;
        let b = &other.0;
        if a == b {
            Ordering::Equal
        } else if a < b {
            Ordering::Greater
        } else if a > b {
            Ordering::Less
        } else if a.ne(a) && b.ne(b) {
            // these are the NaN cases
            Ordering::Equal
        } else if a.ne(a) {
            // Order NaN less, so that it is last in the MinScore order
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }
}
