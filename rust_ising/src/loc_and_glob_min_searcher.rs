/* our import */
use crate::ising::*;

/* std */
use std::collections::HashMap;

/* other */
use bitvec::prelude::*;
use anyhow::{ensure, bail, Result};

pub struct Basins {
  ids: HashMap<BitVec, usize>,
  memo: HashMap<BitVec, Vec<(usize, f64)>>,
}

impl Basins{
  pub fn new(ground_state: &BitVec) -> Self {
    let mut ids = HashMap::new();
    ids.insert(ground_state.clone(), 0);
    Basins { ids, memo: HashMap::new() }
  }
  pub fn id_of(&mut self, m: &BitVec) -> usize {
    let next = self.ids.len();
    *self.ids.entry(m.clone()).or_insert(next)
  }
}

fn absorb<I: Ising + ?Sized>(
  ising: &mut I, conf: &BitVec, basin_opt: &mut Basins
 ) -> Vec<(usize, f64)> {
  if let Some(basin) = basin_opt.memo.get(conf) { return basin.clone(); }
  let n = ising.n_points();
  ising.set_spins(conf);
  let down: Vec<usize> = (0..n)
    .filter(|&r| ising.cost_diff(r) < 0.0)
    .collect();
  let dist = if down.is_empty() {
    vec![(basin_opt.id_of(conf), 1.0)]
  } else {
    let mut acc: HashMap<usize, f64> = HashMap::new();
    for &r in &down {
      let mut child = conf.clone();
      let bit = child[r];
      child.set(r, !bit);
      for (j, h) in absorb(ising, &child, basin_opt) {
        *acc.entry(j).or_insert(0.0) += h/down.len() as f64;
      }
    }
    acc.into_iter().collect()
  };
  basin_opt.memo.insert(conf.clone(), dist.clone());
  dist
}

pub fn q_row <I:Ising + ?Sized> (ising: &mut I, m_i:&BitVec, temperature: f64,
  basins: &mut Basins) -> HashMap<usize, f64>{
  let n = ising.n_points();
  ising.set_spins(m_i);
  let moves: Vec<f64> = (0..n)
    .map(|v| ising.cost_diff(v))
    .collect();
  let mut q = HashMap::new();
  for (vertex, delta) in moves.into_iter().enumerate() {
    let p = (-delta.max(0.0)/temperature).exp() /n as f64;
    let mut y = m_i.clone();
    let bit = y[vertex];
    y.set(vertex, !bit);
    for (j, h) in absorb(ising, &y, basins){
      *q.entry(j).or_insert(0.0) += p*h;
    }
  }
  q
}

pub fn greedy<I:Ising>(
  ising:&mut I, 
  inner_sweeps:usize, 
  outer_sweeps:usize
  ) -> (BitVec, f64)
{
  let mut results = Vec::new();
  for _ in 0..outer_sweeps{
    ising.init_spins();
    ising.init_cost();
    let mut new_cost = ising.cost();
    for _ in 0..inner_sweeps{
      let mut changed=false;
      
      for node in 0..ising.n_points() {
        let delta = ising.cost_diff(node);
        if delta < 0.0 {
          ising.flip_spin(node, delta);
          changed=true;
        }
      }
      new_cost = ising.cost();
      if !changed{
        break
      }
    }
    results.push((ising.config_to_bitvec(), new_cost));
  }
  results.into_iter()
    .min_by(|(_,cost_a), (_, cost_b)| cost_a.total_cmp(cost_b))
    .unwrap()
}

pub fn local_global_min_approx<I:Ising>(
  ising: &mut I,
  outer_sweeps:usize,
  inner_sweeps:usize,
  loc_min_retries:usize,
  loc_min_recursive:bool) -> (BitVec, BitVec){
  let (first_state, first_cost) = 
    greedy(ising, inner_sweeps, outer_sweeps);
  let mut second_state = first_state.clone();
  let mut second_cost = first_cost;
  let mut retries = 0;
  let mut inner_sweeps_loc = inner_sweeps;
  let mut outer_sweeps_loc = outer_sweeps;
  while inner_sweeps_loc > 0 && outer_sweeps_loc > 0{
    while second_state == first_state && retries < loc_min_retries{
      (second_state, second_cost) = greedy(
        ising, inner_sweeps_loc, outer_sweeps_loc
      );
      retries += 1;
    }
    if !loc_min_recursive{
      outer_sweeps_loc = 0;
    } else {
      inner_sweeps_loc -= 1;
      outer_sweeps_loc -=1;
    }
  }
    if second_cost < first_cost {
      (second_state, first_state)
    } else {
      (first_state, second_state)
    }
}

fn is_local_min<I:Ising>(ising: &mut I) -> bool{
  (0..ising.n_points()).all(|r| ising.cost_diff(r) > 0.0)
}

fn record(c: f64, conf: BitVec, 
  best: &mut (f64, BitVec), loc: &mut (f64, BitVec)) {
  if c < best.0 {
    std::mem::swap(best, loc);        // old best becomes the runner-up
    *best = (c, conf);
  } else if c < loc.0 {
    *loc = (c, conf);
  }
}

pub fn precise_loc_and_glob_min<I:Ising>(ising: &mut I)
-> Result<(BitVec, BitVec)>{
  let n = ising.n_points();
  ensure!(n!=0 && n <= 40, "greedy.rs: brute force needs 0 < n <= 40");
  let zeros = bitvec![0; n];
  let mut best = (f64::INFINITY, zeros.clone());
  let mut loc = (f64::INFINITY, zeros.clone());
  ising.set_spins(&zeros);
  ising.init_cost();
  let mut cost = ising.cost();
  if is_local_min(ising) {
    record(cost, zeros, &mut best, &mut loc);
  }
  for k in 1u64 .. 1u64 << n{
    let r = k.trailing_zeros() as usize;
    let cost_diff = ising.cost_diff(r);
    cost+=cost_diff;
    ising.flip_spin(r, cost_diff);

    if k & ((1 << 20) - 1) == 0 {               // resync against drift
      let snapshot = ising.config_to_bitvec();
      cost = ising.config_cost(&snapshot);
    }

    if cost_diff < 0.0 && cost < loc.0 && is_local_min(ising) {
      record(cost, ising.config_to_bitvec(), &mut best, &mut loc);
    }
  }
  if !loc.0.is_finite(){
    bail!("greedy.rs: found fewer than two local minima");
  }
  Ok((best.1, loc.1))
}

pub fn all_loc_and_glob_min<I:Ising>(ising: &mut I) -> 
Result<(Vec<BitVec>,BitVec, BitVec)>
{
  let n = ising.n_points();
  ensure!(n!=0 && n <= 64, "greedy.rs: need 0 < n <=64");
  let zeros = bitvec![0; n];
  ising.set_spins(&zeros);
  ising.init_cost();
  let mut loc_mins:Vec<BitVec> = Vec::new();
  let mut best = (f64::INFINITY, zeros.clone());
  let mut loc = (f64::INFINITY, zeros.clone());
  let mut cost = ising.config_cost(&zeros);
  if is_local_min(ising){
    loc_mins.push(zeros.clone());
    record(cost, zeros, &mut best, &mut loc);
  }
  for k in 1u64 .. 1u64 << n {
    let r = k.trailing_zeros() as usize;
    let cost_diff = ising.cost_diff(r);
    ising.flip_spin(r, cost_diff);
    cost+=cost_diff;

    if k & ((1 << 20) - 1) == 0 {               // resync against drift
      let snapshot = ising.config_to_bitvec();
      cost = ising.config_cost(&snapshot);
    }

    if cost_diff < 0.0 && is_local_min(ising) {
      let conf=ising.config_to_bitvec();

      loc_mins.push(conf.clone());
      if cost < loc.0 { record(cost, conf, &mut best, &mut loc); }
    }
  }
  if !loc.0.is_finite(){
    bail!("greedy.rs: found fewer than two local minima");
  }
  Ok((loc_mins, best.1, loc.1))
}
