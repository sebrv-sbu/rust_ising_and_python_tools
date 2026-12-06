/* std */
use std::sync::OnceLock;

/* other */
use anyhow::{Context, Result};
fn binomial(n:usize, k:usize) -> usize{
  if k > n { return 0; }
  let k = if k > n - k { n - k } else { k };
  let mut result = 1usize;
  let mut i = 0;
  while i < k {
    result = result * (n - i) / (i + 1);
    i+=1;
  }
  result
}

fn kravchuck(r:usize, l:usize, n:usize) -> i64{
  (0..=r.min(l)).map(|m| {
    let summand = (binomial(l, m) * binomial(n - l, r - m)) as i64;
    if m % 2 == 1 { -summand } else { summand }
  })
  .sum()
}

fn integral_weight_precompute(omega_k_c:usize, d:usize) -> f64{
  (0..=2*d).fold(0.0, |sum, m|{ 
    sum + kravchuck(m, omega_k_c, 2*d) as f64 / ((m + 1) as f64)
  })
}

fn make_integral_weight_table(d:usize) -> Box<[f64]> {
  (0..=2*d).map(|m| integral_weight_precompute(m, d))
    .collect::<Vec<_>>()
    .into_boxed_slice()
}

pub static INTEGRAL_WEIGHTS: OnceLock<(usize, Box<[f64]>)>=OnceLock::new();

pub fn init_integral_weights(d:usize){
  let(stored, _) = INTEGRAL_WEIGHTS
    .get_or_init(|| (2*d+1, make_integral_weight_table(d)));
  assert_eq!(*stored, 2*d+1);
}
pub fn integral_weight(m:usize) -> Result<f64>{
  let (deg, table) = INTEGRAL_WEIGHTS
    .get()
    .context("cluster_weights.rs: integral_weight called before \
      init_integral_weights")?;
  table.get(m)
    .copied()
    .with_context(|| format!("cluster_weight.rs: m={m} out of range for deg = \
      {deg} (table has {} entries, valid m is 0..={})",
      table.len(), table.len().saturating_sub(1)))
}


