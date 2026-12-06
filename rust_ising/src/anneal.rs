/* our import */
use crate::ising::*;
use crate::ising_io::checkpoint;

/* std */
use std::path::PathBuf;

/* other */
use bitvec::prelude::*;
use anyhow::{bail, Result};

const RECORD_EPS: f64 = 1e-9;
const RECOMPUTE_INTERVAL: usize = 1 << 20;
const BIAS:f64 = 0.1;
pub const LOW_TEMP_BIAS:f64 = 1.0;

pub struct CheckpointState{
  pub step:usize, pub max_steps:usize,
  pub temperature:f64, pub best_conf:BitVec, pub hit:usize
}

struct HighTempParts{ sum:f64, boundary:f64, avg_weight:f64 }
pub struct LowTempParts{ pub center:f64, pub lower_bound:f64, 
  pub upper_bound:f64}

fn high_temp_parts<I:Ising, F:Fn(f64, f64)->f64 + Copy>(
  ising: &mut I, ground_state : &BitVec, temperature:f64, 
  weight_func :F,
) -> HighTempParts {
  let deg = ising.deg();
  let n = ising.n_points();
  let (mut sum, mut sum_w, mut w_count) = (0.0, 0.0, 0usize);
  for node in 0..n{
    let ground_state_cluster: BitVec = ising.neighbours(node)
      .iter()
      .map(|&nb| ground_state[nb])
      .collect();
    let ground_state_center = ground_state[node];
    for cluster_index in 0..1usize<<deg{
      let cluster = &cluster_index.view_bits::<LocalBits>()[..deg];
      let (cost, w) = ising.cluster_cost_weighted(
        temperature,
        node,
        cluster,
        &ground_state_cluster,
        ground_state_center,
        weight_func);
      sum += cost;
      sum_w += w;
      w_count += 1;
    }
  }
  let (boundary, w_boundary) = ising.boundary_term_weighted(ground_state,
    temperature, weight_func);
  HighTempParts{
    sum, boundary, avg_weight: (sum_w - w_boundary) / (w_count - n) as f64,
  }
}

pub fn stationary_infinite_temperature_optimise<I:Ising>(
  ising: &mut I,
  max_steps:usize) -> (BitVec, f64, usize){
  let mut step = 0;
  (0..max_steps).fold(
    (ising.config_to_bitvec(), ising.cost(),0),
    |(min_conf, min_cost, hit), _|{
      ising.inf_anneal();
      if step % RECOMPUTE_INTERVAL == 0{
        ising.init_cost();
      }
      step += 1;
      if ising.cost() < min_cost - RECORD_EPS{
        (ising.config_to_bitvec(), ising.cost(), step)
      } else {
        (min_conf, min_cost, hit)
      }
    })
}

pub fn stationary_infinite_temperature_hit<I:Ising>(
  ising: &mut I, 
  ground_state: &BitVec,
  max_steps:usize) -> Option<usize>{
  let mut hitting_time = 0;
  while hitting_time < max_steps{
    if ising.config_eq(ground_state){
      return Some(hitting_time)
    }
    ising.inf_anneal();
    hitting_time += 1;
  }
  if ising.config_eq(ground_state){
    return Some(hitting_time)
  }
  None
}

pub fn high_temp_theoretical_rate<I:Ising>(
  ising: &mut I,
  ground_state: &BitVec,
  temperature:f64) -> f64{
  let mut sum = 0.0;
  let deg = ising.deg();
  for node in 0..ising.n_points(){
    let ground_state_cluster: BitVec = ising.neighbours(node)
      .iter()
      .map(|&nb| ground_state[nb])
      .collect();
    let ground_state_center:bool = ground_state[node];
    let mut node_sum = 0.0;
    for cluster_index in 0 .. 1 << deg{
      let cluster = &cluster_index.view_bits::<LocalBits>()[..ising.deg()];
      node_sum += ising.cluster_cost(
        temperature,
        node, 
        cluster,
        &ground_state_cluster,
        ground_state_center);
    }
    #[cfg(debug_assertions)]
    println!("node:{} : sum = {}", node, node_sum);
    sum += node_sum;
  }
  #[cfg(debug_assertions)]
  println!("total sum:{}", sum);
  let boundary=ising.boundary_term(&ground_state, temperature);
  #[cfg(debug_assertions)]
  println!("boundary term:{}", boundary);
  let n = ising.n_points() as f64;
  1.0-(-n).exp2()-(1.0-(1.0/n))*((-n-deg as f64-1.0).exp2()) * (sum + 
    boundary)
} 

pub fn log_high_temp_theoretical_perturbation_naive<I:Ising>(
  ising: &mut I,
  ground_state: &BitVec,
  temperature: f64
  )->(bool, f64){
  /* since $N/2^{2N+1}$ is quite a tiny number, *
   * we will to change the method.  */
  let mut sum = 0.0;
  let mut sign = false;
  for node in 0..ising.n_points(){
    let ground_state_cluster: BitVec = ising.neighbours(node)
      .iter()
      .map(|&nb| ground_state[nb])
      .collect();
    let ground_state_center:bool = ground_state_cluster[node];
    let mut node_sum = 0.0;
    for cluster_index in 0 .. 1<<ising.deg(){
      let cluster = &cluster_index.view_bits::<LocalBits>()[..ising.deg()]; 
      node_sum += ising.cluster_cost(
        temperature,
        node,
        cluster,
        &ground_state_cluster,
        ground_state_center);
    }
    #[cfg(debug_assertions)]
    println!("node: {}: sum = {}", node, node_sum);
    sum += node_sum;
  }
  if sum < 0.0{
    sign = true;
    sum = -1.0 * sum;
  }
  let n = ising.n_points() as f64;
  let log2_corr = -(1.0/n).ln_1p() * std::f64::consts::LOG2_E;
  (
    sign,
    sum.log2()-((ising.n_points() + 1+ising.deg()) as f64) +
      n.log2() + log2_corr
  )
}

pub fn stationary_finite_temperature_optimise<I:Ising>(
  ising: &mut I,
  mut max_steps:usize,
  mut temperature:f64,
  checkpoint_file_opt:Option<&PathBuf>,
  checkpoint_interval:usize,
  resume_opt:Option<CheckpointState>
  )->Result<(BitVec, f64, usize)>{
  let bk_file = if let Some(checkpoint_file) = checkpoint_file_opt{
    let mut s = checkpoint_file.clone().into_os_string();
    s.push("bk");
    Some(PathBuf::from(s))
  } else {
    None
  };
  let mut best_conf:BitVec;
  let mut best_cost:f64;
  let init_step:usize;
  let mut hit:usize;
  match resume_opt {
    Some(resume) => {
      best_conf   = resume.best_conf;
      best_cost   = ising.config_cost(&best_conf);
      hit         = resume.hit;
      init_step   = resume.step;
      max_steps   = resume.max_steps;
      temperature = resume.temperature;
    } 
    None =>{
      best_conf = ising.config_to_bitvec();
      best_cost = ising.cost();
      init_step = 0;
      hit = 0;
      }
  }
  // to print the right value of steps done into the file, we add 1 
  #[cfg(debug_assertions)]
  println!("before first anneal: {}", 
    serde_json::to_string(ising.non_mut_get_rng())?);
  for step in init_step+1..=max_steps{
    ising.anneal(temperature);
    if step % RECOMPUTE_INTERVAL == 0{
      ising.init_cost();
    }
    if ising.cost() < best_cost - RECORD_EPS{
      ising.init_cost();
      best_conf = ising.config_to_bitvec();
      best_cost = ising.cost();
      hit = step;
    }
    if let Some(checkpoint_file) = checkpoint_file_opt{
      if checkpoint_interval > 0 && step % checkpoint_interval == 0{
        checkpoint(checkpoint_file, bk_file.as_ref(), ising, step, 
          max_steps, temperature, &best_conf, hit)?;
      }
    }
  }
  Ok((best_conf, best_cost, hit))
}

pub fn stationary_finite_temperature_hit<I:Ising>(
  ising: &mut I,
  ground_state: &BitVec,
  max_steps:usize,
  temperature:f64) -> Option<usize>
{
  let mut hitting_time = 0;
  while hitting_time < max_steps{
    if ising.config_eq(ground_state){
      return Some(hitting_time)
    }
    ising.anneal(temperature);
    hitting_time += 1;
  }
  if ising.config_eq(ground_state){
    return Some(hitting_time)
  }
  None
}

pub fn approx_num_steps_for_percent(
  percent:f64,
  perturbation_opt:Option<f64>,
  ) -> Result<usize> {
  let perturbation = match perturbation_opt{
    Some(p) => { p },
    None => {
        bail!("anneal.rs: approx_num_steps_for_percent without precomputing \
          perturbation not implemented yet");
        }
      };
    if percent >= 1.0 || percent <= 0.0 {
      bail!(format!("anneal.rs: percentage {percent} outside (0,1)"));
    }
    if perturbation < 0.0 || perturbation > 1.0 {
      bail!(format!("anneal.rs: computer perturbation = {perturbation} \
          outside of range  [-1, 0] - perturbation may not be physically \
          meaningful"));
    }
    let ln_q = (-perturbation).ln_1p();
    let ln_fail_target = (-percent).ln_1p();
    let t = ln_fail_target / ln_q;
    Ok(t as usize)
}

pub fn approx_num_steps_for_percent_log_perturbation<I:Ising>(
  ising: &mut I,
  percent:f64,
  temperature_opt:Option<f64>,
  log_2_perturbation_and_sign_opt: Option<(bool, f64)>,
  ground_state_opt:Option<&BitVec>,
  ) -> Result<usize> {
  /* We will have to use some rust things to do this in *
   * a numerically stable way                           */
  let log_2_perturbation:f64;
  let sign:bool;
  if let Some(log_2_perturbation_and_sign) = log_2_perturbation_and_sign_opt{
    sign=log_2_perturbation_and_sign.0;
    log_2_perturbation = log_2_perturbation_and_sign.1;
    if ground_state_opt.is_some(){
    eprintln!("anneal.rs warning: Ground State provided to \
      approx_num_steps_for_percent is being ignored");
    } 
    if temperature_opt.is_some(){
      eprintln!("anneal.rs warning: Temperature \
      provided to approx_num_steps_for_percent is being ignored");
    }
  } else {
    match temperature_opt{
      None => {
      bail!("anneal.rs: neither log_2_perturbation nor \
        temperature was provided to \
        approx_num_steps_for_percent_log_perturbation. Cannot \
        compute without at least one of these being present.");
      }
      Some(temperature) => {
        println!("anneal.rs warning: approx_num_steps_for_percent \
          with no given perturbation uses the high temperature perturbation.");
      (sign, log_2_perturbation)= log_high_temp_theoretical_perturbation_naive(
      ising,
      ground_state_opt.expect("anneal.rs: ground state required if no given \
        perturbation"),
      temperature);
      }
    }
  }
   /* Now we will implement $1-(1-x)^t=p$ for p as the target percent. Here, *
    * we can solve and this gives $t=\ln(1-target)/\ln(1-x)$. We use log2    *
    * since we are given values in log base 2 anyway rather than ln.         *
    *                                                                        *
    * We borrow rust's ln_1p here which is optimized for logarithms of       *
    * numbers close to 1 and then solve.                                     */
  if percent >= 1.0 || percent <= 0.0{
    bail!(format!("anneal.rs error: percentage {percent} outside [0,1], \
    something must have gone wrong."));
  }
  let log2_1p = |y:f64| y.ln_1p() * std::f64::consts::LOG2_E;
  let x = log_2_perturbation.exp2()
    .copysign(if sign {-1.0} else {1.0}) - (-(ising.n_points() as f64)).exp2();
  
  let log2_q = log2_1p(x);
  let log2_fail_target = log2_1p(-percent);

  let t = log2_fail_target/log2_q;
  if x > 0.0 || x < -1.0 {
    bail!(format!("anneal.rs error: computed per-step rate x = {x} \
        outside [0,1] — perturbation may exceed base rate; result may not be \
        physically meaningful."));
  }
  Ok(t as usize)
}

fn blend_gap(g_high: f64, g_low: f64, temp: f64, e_high: f64, d_low: f64,
  high_bias:f64) -> f64 {
  if !g_high.is_finite() { return g_low; }
  if !g_low.is_finite() { return g_high; }
  let ln_abs = |g: f64| g.abs().max(f64::MIN_POSITIVE).ln();
  let z = ln_abs(g_high) + 2.0 * (e_high / temp).ln() - ln_abs(g_low) + 
    d_low / temp - high_bias.ln();
  let w_low = 1.0 / (1.0 + (-z).exp());
  if w_low == 0.0 { g_high } else if w_low == 1.0 { g_low }
  else { (1.0 - w_low) * g_high + w_low * g_low }
}

pub fn asymptotic_matching<I:Ising>(
  ising: &mut I,
  second_local_min: &BitVec,
  local_minima:&[BitVec],
  ground_state: &BitVec,
  temperature: f64,
  ) -> Result<f64>{
  let p = high_temp_parts(ising, ground_state, temperature, 
    |_, _| 1.0f64);
  let n = ising.n_points() as f64;
  let deg = ising.deg() as f64;
  let low_temp_contrib = ising.low_temp_pert(
    ground_state,
    local_minima,
    temperature)?.center;
  let high_temp_contrib = (-n).exp2() * p.avg_weight + 
    (1.0 - 1.0/n) * (-(n+deg+1.0)).exp2() * (p.sum + p.boundary);
  ising.set_spins(ground_state);
  let e_high = (0..ising.n_points())
    .map(|r| ising.cost_diff(r).abs())
    .fold(0.0, f64::max);
  let d_low = ising.config_cost(second_local_min) - 
    ising.config_cost(ground_state);
  Ok(blend_gap(high_temp_contrib, low_temp_contrib, temperature, e_high, d_low,
    BIAS))
}

