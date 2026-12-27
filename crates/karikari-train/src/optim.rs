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

        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -=
                self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * params[i]);
        }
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
