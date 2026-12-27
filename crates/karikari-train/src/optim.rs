//! Minimal AdamW optimizer for pure-Rust training loops.

#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step_num: u32,
    m: Vec<f32>,
    v: Vec<f32>,
}

struct Rates {
    lr: f32,
    decay: f32,
    eps: f32,
    betas: [f32; 2],
    corrections: [f32; 2],
}

widest! {
    fn update(r: &Rates, grads: &[f32], m: &mut [f32], v: &mut [f32], params: &mut [f32]) => update_inner
}

#[inline(always)]
fn update_inner<const FMA: bool, const LANES: usize>(
    r: &Rates,
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    params: &mut [f32],
) {
    let ([beta1, beta2], [bc1, bc2]) = (r.betas, r.corrections);
    for (((p, &g), m), v) in params.iter_mut().zip(grads).zip(m).zip(v) {
        *m = beta1 * *m + (1.0 - beta1) * g;
        *v = beta2 * *v + (1.0 - beta2) * g * g;
        let (m_hat, v_hat) = (*m / bc1, *v / bc2);
        *p -= r.lr * (m_hat / (v_hat.sqrt() + r.eps) + r.decay * *p);
    }
}

impl AdamW {
    pub fn new(num_params: usize, lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step_num: 0,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    #[optimize(speed)]
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), self.m.len());
        assert_eq!(grads.len(), self.m.len());
        self.step_num += 1;
        let t = self.step_num as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);

        let rates = Rates {
            lr: self.lr,
            decay: self.weight_decay,
            eps: self.eps,
            betas: [self.beta1, self.beta2],
            corrections: [bc1, bc2],
        };
        update(&rates, grads, &mut self.m, &mut self.v, params);
    }

    /// Everything a run needs to go on from here, as little-endian words.
    pub fn snapshot(&self, params: &[f32], running_loss: f32, total_steps: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + params.len() * 12);
        out.extend_from_slice(&(total_steps as u32).to_le_bytes());
        out.extend_from_slice(&self.step_num.to_le_bytes());
        out.extend_from_slice(&running_loss.to_le_bytes());
        for v in params.iter().chain(&self.m).chain(&self.v) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Takes over a [`snapshot`](Self::snapshot) and returns its step and running loss. A snapshot of
    /// another model or of a run of another length is left alone.
    pub fn restore(
        &mut self,
        params: &mut [f32],
        saved: &[u8],
        total_steps: usize,
    ) -> Option<(usize, f32)> {
        let (words, rest) = saved.as_chunks::<4>();
        let n = params.len();
        if !rest.is_empty()
            || words.len() != 3 + 3 * n
            || u32::from_le_bytes(words[0]) as usize != total_steps
        {
            return None;
        }
        self.step_num = u32::from_le_bytes(words[1]);
        let mut values = words[3..].iter().map(|&w| f32::from_le_bytes(w));
        for slot in params.iter_mut().chain(&mut self.m).chain(&mut self.v) {
            *slot = values.next()?;
        }
        Some((self.step_num as usize, f32::from_le_bytes(words[2])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_restored_run_takes_the_same_steps() {
        let grads = [0.3, -0.2, 0.05];
        let mut opt = AdamW::new(3, 1e-2, 0.0);
        let mut params = [1.0f32, 2.0, 3.0];
        opt.step(&mut params, &grads);
        let saved = opt.snapshot(&params, 0.5, 10);
        opt.step(&mut params, &grads);

        let mut other = AdamW::new(3, 1e-2, 0.0);
        let mut again = [0.0f32; 3];
        assert_eq!(other.restore(&mut again, &saved, 11), None);
        assert_eq!(other.restore(&mut again, &saved, 10), Some((1, 0.5)));
        other.step(&mut again, &grads);
        assert_eq!(again, params);
    }
}
