//! A model as a list of operations, from which [`crate::engine::Engine`] derives the GPU work of a
//! training step.
//!
//! The operations are the parts that the student models are made of, not a general tensor library: each
//! one is a single shader forward and a few backward. A new model shape is a new list; only a new kind of
//! layer needs a new shader.

/// Rows of a tensor belong to a domain: a set of sequences packed one after another without padding.
/// A model has one (frames), or two when a part of it runs on tokens.
pub type Domain = usize;
/// How many domains the shaders' header has room for.
pub const MAX_DOMAINS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tensor(pub(crate) usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Param(pub(crate) usize);

/// How the forward pass sees a matrix. The gradient goes straight through to the `f32` weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    None,
    /// `{-1, 0, 1}` times the mean magnitude of the matrix (`BitLinear`).
    Ternary,
    /// `-7..=7` times a scale per row (`Int4Linear`).
    Int4,
}

/// What a matrix product does to its result before writing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    Nothing,
    Silu,
    /// `base + y * (1 + film[0]) + film[1]`
    FilmResidual {
        film: Param,
        base: Tensor,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct ParamInfo {
    pub rows: usize,
    pub cols: usize,
    pub init: Vec<f32>,
    pub quant: Quant,
    /// Gradients of recurrent weights are summed per sequence, all others per chunk of rows.
    pub recurrent: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TensorInfo {
    pub domain: Domain,
    pub width: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum Op {
    Embed { tables: Vec<(Param, usize)>, add: Option<Tensor>, out: Tensor },
    MatMul { x: Tensor, weight: Param, bias: Option<Param>, after: After, out: Tensor },
    Conv { x: Tensor, weight: Param, bias: Param, dilation: usize, out: Tensor },
    Recur { x: Tensor, weight: Param, reverse: bool, out: Tensor },
    Norm { x: Tensor, gamma: Param, out: Tensor },
    Gather { x: Tensor, base: Tensor, out: Tensor },
}

/// The loss of one row, as WGSL.
///
/// `source` defines `fn row_loss() -> f32`, which reads `p` (prediction) and `t` (target), both
/// `array<f32, WIDTH>`, and adds the gradient to `g`, which starts at zero. The engine takes the mean over
/// the rows of each sequence and then over the sequences.
#[derive(Clone, Debug)]
pub struct Loss {
    pub(crate) pred: Tensor,
    pub(crate) source: String,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(crate) params: Vec<ParamInfo>,
    pub(crate) tensors: Vec<TensorInfo>,
    pub(crate) ops: Vec<Op>,
    pub(crate) inputs: Vec<Tensor>,
    pub(crate) loss: Option<Loss>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// A row-major matrix of trainable weights. The order of these calls is the order of the flat
    /// parameter and gradient vectors that the engine takes and gives.
    pub fn param(&mut self, rows: usize, cols: usize, init: &[f32], quant: Quant) -> Param {
        assert_eq!(init.len(), rows * cols, "initial values do not match {rows}x{cols}");
        self.params.push(ParamInfo { rows, cols, init: init.to_vec(), quant, recurrent: false });
        Param(self.params.len() - 1)
    }

    fn tensor(&mut self, domain: Domain, width: usize) -> Tensor {
        assert!(domain < MAX_DOMAINS);
        self.tensors.push(TensorInfo { domain, width });
        Tensor(self.tensors.len() - 1)
    }

    fn shape(&self, p: Param) -> (usize, usize) {
        (self.params[p.0].rows, self.params[p.0].cols)
    }

    /// Values that come with each batch and need no gradient.
    pub fn input(&mut self, domain: Domain, width: usize) -> Tensor {
        let t = self.tensor(domain, width);
        self.inputs.push(t);
        t
    }

    /// `add + sum of table[ids]`, each table with the index of its id stream in the domain.
    pub fn embed(
        &mut self,
        domain: Domain,
        tables: &[(Param, usize)],
        add: Option<Tensor>,
    ) -> Tensor {
        let width = self.shape(tables[0].0).1;
        assert!(tables.iter().all(|t| self.shape(t.0).1 == width));
        assert!(add.is_none_or(|a| self.tensors[a.0].width == width));
        let out = self.tensor(domain, width);
        self.ops.push(Op::Embed { tables: tables.to_vec(), add, out });
        out
    }

    /// `after(x * weight^T + bias)`, `weight` being `[out, in]`.
    pub fn matmul(
        &mut self,
        x: Tensor,
        weight: Param,
        bias: Option<Param>,
        after: After,
    ) -> Tensor {
        let (rows, cols) = self.shape(weight);
        let info = self.tensors[x.0];
        assert_eq!(info.width, cols);
        assert!(bias.is_none_or(|b| self.shape(b) == (1, rows)));
        if let After::FilmResidual { film, base } = after {
            assert_eq!(self.shape(film), (2, rows));
            assert_eq!(self.tensors[base.0].width, rows);
        }
        let out = self.tensor(info.domain, rows);
        self.ops.push(Op::MatMul { x, weight, bias, after, out });
        out
    }

    /// Centered depthwise convolution, `weight` being `[kernel, channels]`.
    pub fn conv(&mut self, x: Tensor, weight: Param, bias: Param, dilation: usize) -> Tensor {
        let info = self.tensors[x.0];
        let (kernel, channels) = self.shape(weight);
        assert_eq!(info.width, channels);
        assert_eq!(kernel % 2, 1);
        let out = self.tensor(info.domain, channels);
        self.ops.push(Op::Conv { x, weight, bias, dilation, out });
        out
    }

    /// `x + rglru(x)`, `weight` being the rows `w_r, b_r, w_i, b_i, a_param`. `reverse` runs each
    /// sequence from its end.
    pub fn recur(&mut self, x: Tensor, weight: Param, reverse: bool) -> Tensor {
        let info = self.tensors[x.0];
        assert_eq!(self.shape(weight), (5, info.width));
        self.params[weight.0].recurrent = true;
        let out = self.tensor(info.domain, info.width);
        self.ops.push(Op::Recur { x, weight, reverse, out });
        out
    }

    /// `x / rms(x) * gamma` over each row.
    pub fn norm(&mut self, x: Tensor, gamma: Param) -> Tensor {
        let info = self.tensors[x.0];
        assert_eq!(self.shape(gamma), (1, info.width));
        let out = self.tensor(info.domain, info.width);
        self.ops.push(Op::Norm { x, gamma, out });
        out
    }

    /// `base` plus, for each of its rows, the row of `x` that it belongs to (tokens to frames). Which one
    /// that is comes with the batch, in order. A row of `x` may have none.
    pub fn gather(&mut self, x: Tensor, base: Tensor) -> Tensor {
        let info = self.tensors[base.0];
        assert_eq!(info.width, self.tensors[x.0].width);
        let out = self.tensor(info.domain, info.width);
        self.ops.push(Op::Gather { x, base, out });
        out
    }

    pub fn loss(&mut self, pred: Tensor, source: impl Into<String>) {
        self.loss = Some(Loss { pred, source: source.into() });
    }
}
