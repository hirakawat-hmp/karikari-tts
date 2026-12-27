//! Runs a [`Graph`] on a GPU: forward, backward, clipping and AdamW, all without a round trip.
//!
//! Everything is laid out once, for the largest batch that will come: buffers, shaders and the order of the
//! dispatches. A step only uploads the batch and replays them. The CPU does not wait for a step to end;
//! losses pile up on the GPU until [`Engine::stats`] asks for them.

use std::collections::{HashMap, HashSet, VecDeque};

use wgpu::util::DeviceExt;

use crate::graph::{After, Graph, MAX_DOMAINS, Op, Param, Quant, Tensor};
use crate::kernels::{self as k, Count, Kernel, Matrix, Tail, Tuning};

/// Steps whose loss is kept until it is read.
pub const STATS: usize = 1024;
/// Submitted steps that may be waiting on the GPU.
const IN_FLIGHT: usize = 3;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    /// The adapter is a program on the CPU, so that its speed says nothing about a GPU.
    pub software: bool,
    timestamps: bool,
}

impl Gpu {
    /// The fastest adapter, or the one that `WGPU_BACKEND` and `WGPU_ADAPTER_NAME` ask for.
    ///
    /// Do not call it on several threads at once: with debug assertions on, wgpu names its objects, which
    /// the Vulkan loader does not guard against instances and devices that are being created.
    pub fn new() -> Result<Self, Error> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        if let Some(backends) = wgpu::Backends::from_env() {
            descriptor.backends = backends;
        }
        let instance = wgpu::Instance::new(descriptor);
        let adapter =
            match pollster::block_on(wgpu::util::initialize_adapter_from_env(&instance, None)) {
                Ok(adapter) => adapter,
                Err(_) => {
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        ..Default::default()
                    }))?
                }
            };
        let info = adapter.get_info();
        let wanted = wgpu::Features::TIMESTAMP_QUERY;
        let features = adapter.features() & wanted;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                // Activations of a large batch are beyond the default limits.
                required_limits: adapter.limits(),
                ..Default::default()
            }))?;
        Ok(Self {
            device,
            queue,
            name: format!("{} ({:?})", info.name, info.backend),
            software: info.device_type == wgpu::DeviceType::Cpu,
            timestamps: features.contains(wanted),
        })
    }

    fn buffer(&self, label: &str, bytes: usize) -> Result<wgpu::Buffer, Error> {
        let limit = self.device.limits().max_storage_buffer_binding_size;
        // At least one element of any type, in a multiple of its size.
        let bytes = (bytes as u64).max(16).next_multiple_of(16);
        if bytes > limit {
            return Err(format!(
                "{label} needs {bytes} bytes, but this GPU allows {limit}: use a smaller batch"
            )
            .into());
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn wait(&self, submission: Option<wgpu::SubmissionIndex>) -> Result<(), Error> {
        self.device.poll(wgpu::PollType::Wait { submission_index: submission, timeout: None })?;
        Ok(())
    }

    fn read<T: bytemuck::Pod>(&self, from: &wgpu::Buffer) -> Result<Vec<T>, Error> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: from.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, 0, &staging, 0, from.size());
        self.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        self.wait(None)?;
        receive.recv()??;
        let view = staging.get_mapped_range(..)?;
        Ok(bytemuck::pod_collect_to_vec(&view[..]))
    }
}

/// The most that a batch may hold.
#[derive(Clone, Debug)]
pub struct Capacity {
    /// Rows of each domain.
    pub rows: Vec<usize>,
    pub sequences: usize,
}

/// The rows of one domain in a batch.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    /// Length of each sequence.
    pub lengths: Vec<usize>,
    /// The id streams that [`Graph::embed`] refers to.
    pub ids: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub domains: Vec<Rows>,
    /// Values of each [`Graph::input`], without padding.
    pub inputs: Vec<Vec<f32>>,
    /// For a graph with [`Graph::gather`]: the row of the source for each row.
    pub owner: Vec<u32>,
    /// Half-precision targets, without padding.
    pub target: Vec<u16>,
}

/// Settings of AdamW. The learning rate comes with each step.
#[derive(Clone, Copy, Debug)]
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Largest norm of all gradients. 0 turns clipping off.
    pub clip: f32,
}

impl Default for AdamW {
    /// The settings of `run_ablation_experiment`.
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.99, eps: 1e-8, weight_decay: 0.0, clip: 2.0 }
    }
}

/// GPU time of all dispatches of one kind of shader.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub label: &'static str,
    pub count: usize,
    pub ms: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Head {
    rows: [u32; MAX_DOMAINS],
    seqs: [u32; MAX_DOMAINS],
    slot: [u32; 4],
    schedule: [f32; 4],
    adam: [f32; 4],
}

struct Pass {
    label: &'static str,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    count: [Count; 3],
    /// Belongs to the optimizer, not to the gradients.
    update: bool,
}

struct Place {
    rows: usize,
    cols: usize,
    /// Offset in `vec4`s.
    at: usize,
}

struct DomainBuffers {
    /// First row and end of the sequence that each row is in.
    spans: wgpu::Buffer,
    /// First row and end of each sequence.
    seqs: wgpu::Buffer,
    ids: wgpu::Buffer,
    streams: usize,
    /// Number of ids that the smallest table of each stream has.
    vocab: Vec<usize>,
}

pub struct Engine<'g> {
    gpu: &'g Gpu,
    capacity: Capacity,
    places: Vec<Place>,
    passes: Vec<Pass>,
    head: wgpu::Buffer,
    params: wgpu::Buffer,
    grads: wgpu::Buffer,
    moments: [wgpu::Buffer; 2],
    sums: [wgpu::Buffer; 2],
    stats: wgpu::Buffer,
    domains: Vec<DomainBuffers>,
    inputs: Vec<(wgpu::Buffer, usize, usize)>,
    gather: Option<Gathered>,
    target: (wgpu::Buffer, usize, usize),
    pub adam: AdamW,
    steps: usize,
    runs: usize,
    unread: usize,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
    /// Bytes of GPU memory taken.
    pub memory: u64,
}

#[derive(Clone)]
struct Gathered {
    source: usize,
    domain: usize,
    index: wgpu::Buffer,
    owned: wgpu::Buffer,
}

/// Collects the passes while going through the graph.
struct Builder<'g> {
    gpu: &'g Gpu,
    head: wgpu::Buffer,
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    passes: Vec<Pass>,
    checks: bool,
    update: bool,
    /// Rows of each domain, rounded up so that whole blocks fit.
    rows: Vec<usize>,
    free: HashMap<usize, Vec<wgpu::Buffer>>,
    memory: u64,
}

impl Builder<'_> {
    fn push(&mut self, kernel: Kernel, buffers: &[&wgpu::Buffer]) {
        assert_eq!(kernel.writes.len(), buffers.len(), "{}", kernel.label);
        let device = &self.gpu.device;
        let checks = self.checks;
        let pipeline = self.pipelines.entry(kernel.source).or_insert_with_key(|source| {
            let entry = |binding: usize, ty| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
            for (i, &write) in kernel.writes.iter().enumerate() {
                let ty = wgpu::BufferBindingType::Storage { read_only: !write };
                entries.push(entry(i + 1, ty));
            }
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(kernel.label),
                entries: &entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(kernel.label),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            let runtime = if checks {
                wgpu::ShaderRuntimeChecks::checked()
            } else {
                wgpu::ShaderRuntimeChecks::unchecked()
            };
            let descriptor = wgpu::ShaderModuleDescriptor {
                label: Some(kernel.label),
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            };
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            // SAFETY: every loop is over a fixed or uploaded count, and every index is below a size that
            // `Engine::new` allocated and `Engine::upload` checks each batch against. The tests run the
            // same shaders with the checks on.
            let module = unsafe { device.create_shader_module_trusted(descriptor, runtime) };
            if pollster::block_on(scope.pop()).is_some() {
                let info = pollster::block_on(module.get_compilation_info());
                panic!("{}: {:#?}\n{source}", kernel.label, info.messages);
            }
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            })
        });
        let entries: Vec<_> = std::iter::once(&self.head)
            .chain(buffers.iter().copied())
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        self.passes.push(Pass {
            label: kernel.label,
            pipeline: pipeline.clone(),
            bind,
            count: kernel.count,
            update: self.update,
        });
    }

    fn buffer(&mut self, label: &str, bytes: usize) -> Result<wgpu::Buffer, Error> {
        let buffer = self.gpu.buffer(label, bytes)?;
        self.memory += buffer.size();
        Ok(buffer)
    }

    fn rows(&mut self, label: &str, domain: usize, w4: usize) -> Result<wgpu::Buffer, Error> {
        self.buffer(label, self.rows[domain] * w4 * 16)
    }

    /// A gradient that lives until [`Self::release`].
    fn borrow(&mut self, domain: usize, w4: usize) -> Result<wgpu::Buffer, Error> {
        let vectors = self.rows[domain] * w4;
        match self.free.get_mut(&vectors).and_then(Vec::pop) {
            Some(buffer) => Ok(buffer),
            None => self.buffer("gradient", vectors * 16),
        }
    }

    fn release(&mut self, buffer: wgpu::Buffer) {
        self.free.entry(buffer.size() as usize / 16).or_default().push(buffer);
    }
}

impl<'g> Engine<'g> {
    pub fn new(
        gpu: &'g Gpu,
        graph: &Graph,
        capacity: &Capacity,
        tuning: Tuning,
        checks: bool,
    ) -> Result<Self, Error> {
        assert!([2, 4, 8].contains(&tuning.rows) && [4, 8, 16].contains(&tuning.cols));
        assert!(tuning.chunks > 0);
        let loss = graph.loss.as_ref().ok_or("the graph has no loss")?;
        assert!(graph.tensors.iter().all(|t| t.domain < capacity.rows.len()));

        // Recurrent weights first, so that their gradients are one range.
        let mut places: Vec<Place> =
            graph.params.iter().map(|p| Place { rows: p.rows, cols: p.cols, at: 0 }).collect();
        let mut end = 0;
        let mut recurrent4 = 0;
        for recurrent in [true, false] {
            for (place, info) in places.iter_mut().zip(&graph.params) {
                if info.recurrent == recurrent {
                    place.at = end;
                    // Whole blocks of four outputs are read, so the rows are padded as well.
                    end += place.rows.next_multiple_of(4) * place.cols.div_ceil(4);
                }
            }
            if recurrent {
                recurrent4 = end;
            }
        }
        let params4 = end;

        let head = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("head"),
            size: size_of::<Head>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut b = Builder {
            gpu,
            head: head.clone(),
            pipelines: HashMap::new(),
            passes: Vec::new(),
            checks,
            update: false,
            rows: capacity.rows.iter().map(|r| r.next_multiple_of(8)).collect(),
            free: HashMap::new(),
            memory: 0,
        };
        let params = b.buffer("params", params4 * 16)?;
        let quantized = b.buffer("quantized", params4 * 16)?;
        let grads = b.buffer("grads", params4 * 16)?;
        let moments =
            [b.buffer("first moment", params4 * 16)?, b.buffer("second moment", params4 * 16)?];
        let sums = b.buffer("gradient sums", params4 * 16 * tuning.chunks)?;
        let recurrent_sums =
            b.buffer("recurrent gradient sums", recurrent4 * 16 * capacity.sequences)?;
        let stats = b.buffer("stats", STATS * 8)?;
        let scales = b.buffer("scales", graph.params.len() * 4)?;

        let mut domains = Vec::new();
        for domain in 0..capacity.rows.len() {
            let mut vocab = Vec::new();
            for op in &graph.ops {
                if let Op::Embed { tables, out, .. } = op
                    && graph.tensors[out.0].domain == domain
                {
                    for &(table, stream) in tables {
                        if vocab.len() <= stream {
                            vocab.resize(stream + 1, usize::MAX);
                        }
                        vocab[stream] = vocab[stream].min(places[table.0].rows);
                    }
                }
            }
            let rows = b.rows[domain];
            domains.push(DomainBuffers {
                spans: b.buffer("spans", rows * 8)?,
                seqs: b.buffer("sequences", capacity.sequences * 8)?,
                ids: b.buffer("ids", rows * vocab.len() * 4)?,
                streams: vocab.len(),
                vocab,
            });
        }

        // Values of all tensors, and what an operation keeps for its backward pass.
        let mut values = Vec::new();
        for t in &graph.tensors {
            values.push(b.rows("values", t.domain, t.width.div_ceil(4))?);
        }
        let mut kept: Vec<Option<wgpu::Buffer>> = Vec::new();
        for op in &graph.ops {
            let shape =
                |t: Tensor| (graph.tensors[t.0].domain, graph.tensors[t.0].width.div_ceil(4));
            kept.push(match op {
                Op::MatMul { after: After::Nothing, .. } | Op::Embed { .. } => None,
                Op::MatMul { out, .. } | Op::Recur { out, .. } => {
                    let (domain, w4) = shape(*out);
                    Some(b.rows("kept", domain, w4)?)
                }
                Op::Norm { x, .. } => {
                    let rows = b.rows[shape(*x).0];
                    Some(b.buffer("inverse rms", rows * 4)?)
                }
                Op::Conv { .. } | Op::Gather { .. } => None,
            });
        }
        let mut gather: Option<Gathered> = None;
        for op in &graph.ops {
            if let Op::Gather { x, out, .. } = op {
                let (source, domain) = (graph.tensors[x.0].domain, graph.tensors[out.0].domain);
                match &gather {
                    Some(g) => assert_eq!((g.source, g.domain), (source, domain)),
                    None => {
                        let index = b.buffer("index", b.rows[domain] * 4)?;
                        let owned = b.buffer("owned", b.rows[source] * 8)?;
                        gather = Some(Gathered { source, domain, index, owned });
                    }
                }
            }
        }

        let matrix = |p: Param| Matrix {
            outputs: places[p.0].rows,
            inputs: places[p.0].cols,
            at: places[p.0].at,
        };
        let weights = |p: Param| match graph.params[p.0].quant {
            Quant::None => &params,
            _ => &quantized,
        };

        for (i, info) in graph.params.iter().enumerate() {
            let m = matrix(Param(i));
            match info.quant {
                Quant::None => {}
                Quant::Ternary => {
                    b.push(k::ternary_scale(m, i), &[&params, &scales]);
                    b.push(k::ternary(m, i), &[&params, &scales, &quantized]);
                }
                Quant::Int4 => b.push(k::int4(m), &[&params, &quantized]),
            }
        }

        // Forward.
        for (op, kept) in graph.ops.iter().zip(&kept) {
            match op {
                Op::Embed { tables, add, out } => {
                    let info = graph.tensors[out.0];
                    let at: Vec<_> = tables.iter().map(|t| (places[t.0.0].at, t.1)).collect();
                    let w4 = info.width.div_ceil(4);
                    let kernel = k::embed(info.domain, w4, &at, b.rows[info.domain], add.is_some());
                    let mut buffers = vec![&params, &domains[info.domain].ids, &values[out.0]];
                    buffers.extend(add.map(|a| &values[a.0]));
                    b.push(kernel, &buffers);
                }
                Op::MatMul { x, weight, bias, after, out } => {
                    let tail = match after {
                        After::Nothing => Tail::Nothing,
                        After::Silu => Tail::Silu,
                        After::FilmResidual { film, .. } => Tail::Film { at: places[film.0].at },
                    };
                    let bias = bias.map(|p| places[p.0].at);
                    let domain = graph.tensors[x.0].domain;
                    let kernel = k::matmul(tuning, domain, matrix(*weight), bias, tail);
                    let mut buffers = vec![&values[x.0], weights(*weight), &params, &values[out.0]];
                    buffers.extend(kept);
                    if let After::FilmResidual { base, .. } = after {
                        buffers.push(&values[base.0]);
                    }
                    b.push(kernel, &buffers);
                }
                Op::Conv { x, weight, bias, dilation, out } => {
                    let domain = graph.tensors[x.0].domain;
                    let shape = conv_shape(&places, *weight, *bias, *dilation);
                    b.push(
                        k::conv(domain, shape),
                        &[&values[x.0], &params, &domains[domain].spans, &values[out.0]],
                    );
                }
                Op::Recur { x, weight, reverse, out } => {
                    let info = graph.tensors[x.0];
                    let state = kept.as_ref().expect("kept above");
                    b.push(
                        k::recur(
                            info.domain,
                            info.width.div_ceil(4),
                            places[weight.0].at,
                            *reverse,
                        ),
                        &[&values[x.0], &params, &domains[info.domain].seqs, &values[out.0], state],
                    );
                }
                Op::Norm { x, gamma, out } => {
                    let info = graph.tensors[x.0];
                    let inverse = kept.as_ref().expect("kept above");
                    b.push(
                        k::norm(info.domain, info.width, places[gamma.0].at),
                        &[&values[x.0], &params, &values[out.0], inverse],
                    );
                }
                Op::Gather { x, base, out } => {
                    let info = graph.tensors[out.0];
                    let index = &gather.as_ref().expect("made above").index;
                    b.push(
                        k::gather(info.domain, info.width.div_ceil(4)),
                        &[&values[x.0], index, &values[base.0], &values[out.0]],
                    );
                }
            }
        }

        // Loss.
        let info = graph.tensors[loss.pred.0];
        let (domain, w4) = (info.domain, info.width.div_ceil(4));
        let target = b.buffer("target", b.rows[domain] * w4 * 8)?;
        let losses = b.buffer("losses", b.rows[domain] * 4)?;
        let gradient = b.borrow(domain, w4)?;
        b.push(
            k::loss(domain, info.width, &loss.source),
            &[&values[loss.pred.0], &target, &domains[domain].spans, &gradient, &losses],
        );
        b.push(k::loss_sum(domain), &[&losses, &stats]);

        // Backward. `gradients` holds what has been summed up so far for each tensor.
        let mut gradients: HashMap<Tensor, wgpu::Buffer> = HashMap::new();
        gradients.insert(loss.pred, gradient);
        let constant: HashSet<Tensor> = graph.inputs.iter().copied().collect();
        // Values from before the activation, for tensors that one product alone reads.
        let mut activated: HashMap<Tensor, &wgpu::Buffer> = HashMap::new();
        for (op, kept) in graph.ops.iter().zip(&kept) {
            if let Op::MatMul { after: After::Silu, out, .. } = op {
                let readers = graph.ops.iter().filter(|op| reads(op, *out)).count();
                let by_product =
                    graph.ops.iter().any(|op| matches!(op, Op::MatMul { x, .. } if x == out));
                if readers == 1 && by_product && loss.pred != *out {
                    activated.insert(*out, kept.as_ref().expect("kept above"));
                }
            }
        }
        for (op, kept) in graph.ops.iter().zip(&kept).rev() {
            let out = output(op);
            let Some(gy) = gradients.remove(&out) else {
                return Err("an operation does not lead to the loss".into());
            };
            // The buffer for the gradient of `x`, and whether it already holds a part of it.
            macro_rules! towards {
                ($x:expr) => {{
                    let info = graph.tensors[$x.0];
                    match gradients.get(&$x) {
                        Some(gx) => (gx.clone(), true),
                        None => {
                            let gx = b.borrow(info.domain, info.width.div_ceil(4))?;
                            gradients.insert($x, gx.clone());
                            (gx, false)
                        }
                    }
                }};
            }
            // Hands the gradient of the result on to `x` as it is.
            macro_rules! pass_on {
                ($x:expr, $g:expr) => {{
                    let info = graph.tensors[$x.0];
                    match gradients.get(&$x) {
                        Some(gx) => {
                            b.push(k::add(info.domain, info.width.div_ceil(4)), &[&$g, gx]);
                            b.release($g);
                        }
                        None => {
                            gradients.insert($x, $g);
                        }
                    }
                }};
            }
            match op {
                Op::Embed { tables, add, out } => {
                    let info = graph.tensors[out.0];
                    let at: Vec<_> = tables.iter().map(|t| (places[t.0.0].at, t.1)).collect();
                    let (w4, rows) = (info.width.div_ceil(4), b.rows[info.domain]);
                    b.push(
                        k::embed_grad(tuning, info.domain, w4, &at, rows, params4),
                        &[&gy, &domains[info.domain].ids, &sums],
                    );
                    match add {
                        Some(a) => pass_on!(*a, gy),
                        None => b.release(gy),
                    }
                }
                Op::MatMul { x, weight, bias, after, out } => {
                    let info = graph.tensors[out.0];
                    let (domain, w4) = (info.domain, info.width.div_ceil(4));
                    let gy = match after {
                        After::Nothing => gy,
                        After::Silu => {
                            if !activated.contains_key(out) {
                                let before = kept.as_ref().expect("kept above");
                                b.push(k::silu_back(domain, w4), &[before, &gy]);
                            }
                            gy
                        }
                        After::FilmResidual { film, base } => {
                            let product = kept.as_ref().expect("kept above");
                            let inner = b.borrow(domain, w4)?;
                            b.push(
                                k::film_back(tuning, domain, w4, places[film.0].at, params4),
                                &[product, &gy, &params, &inner, &sums],
                            );
                            pass_on!(*base, gy);
                            inner
                        }
                    };
                    let bias = bias.map(|p| places[p.0].at);
                    b.push(
                        k::matmul_grad(tuning, domain, matrix(*weight), bias, params4),
                        &[&gy, &values[x.0], &sums],
                    );
                    if !constant.contains(x) {
                        let (gx, add) = towards!(*x);
                        let before = activated.get(x).copied();
                        let kernel =
                            k::matmul_back(tuning, domain, matrix(*weight), before.is_some(), add);
                        let mut buffers = vec![&gy, weights(*weight), &gx];
                        buffers.extend(before);
                        b.push(kernel, &buffers);
                    }
                    b.release(gy);
                }
                Op::Conv { x, weight, bias, dilation, .. } => {
                    let domain = graph.tensors[x.0].domain;
                    let shape = conv_shape(&places, *weight, *bias, *dilation);
                    let spans = &domains[domain].spans;
                    b.push(
                        k::conv_grad(tuning, domain, shape, params4),
                        &[&gy, &values[x.0], spans, &sums],
                    );
                    if !constant.contains(x) {
                        let (gx, add) = towards!(*x);
                        b.push(k::conv_back(domain, shape, add), &[&gy, &params, spans, &gx]);
                    }
                    b.release(gy);
                }
                Op::Recur { x, weight, reverse, .. } => {
                    let info = graph.tensors[x.0];
                    let state = kept.as_ref().expect("kept above");
                    let (gx, add) = towards!(*x);
                    b.push(
                        k::recur_back(
                            info.domain,
                            info.width.div_ceil(4),
                            places[weight.0].at,
                            *reverse,
                            recurrent4,
                            add,
                        ),
                        &[
                            &values[x.0],
                            state,
                            &gy,
                            &params,
                            &domains[info.domain].seqs,
                            &gx,
                            &recurrent_sums,
                        ],
                    );
                    b.release(gy);
                }
                Op::Norm { x, gamma, .. } => {
                    let info = graph.tensors[x.0];
                    let inverse = kept.as_ref().expect("kept above");
                    let at = places[gamma.0].at;
                    b.push(
                        k::norm_grad(tuning, info.domain, info.width.div_ceil(4), at, params4),
                        &[&values[x.0], inverse, &gy, &sums],
                    );
                    let (gx, add) = towards!(*x);
                    b.push(
                        k::norm_back(info.domain, info.width, at, add),
                        &[&values[x.0], inverse, &gy, &params, &gx],
                    );
                    b.release(gy);
                }
                Op::Gather { x, base, .. } => {
                    let info = graph.tensors[x.0];
                    let owned = &gather.as_ref().expect("made above").owned;
                    let (gx, add) = towards!(*x);
                    b.push(
                        k::gather_back(info.domain, info.width.div_ceil(4), add),
                        &[&gy, owned, &gx],
                    );
                    pass_on!(*base, gy);
                }
            }
        }

        if recurrent4 > 0 {
            let kernel = k::reduce(0, recurrent4, Count::Seqs(0), recurrent4);
            b.push(kernel, &[&recurrent_sums, &grads]);
        }
        let kernel = k::reduce(recurrent4, params4, Count::Fixed(tuning.chunks), params4);
        b.push(kernel, &[&sums, &grads]);
        b.push(k::grad_norm(params4), &[&grads, &stats]);
        b.update = true;
        b.push(k::adamw(params4), &[&grads, &stats, &moments[0], &moments[1], &params]);

        let engine = Self {
            gpu,
            capacity: capacity.clone(),
            passes: b.passes,
            head,
            params,
            grads,
            moments,
            sums: [sums, recurrent_sums],
            stats,
            domains,
            inputs: graph
                .inputs
                .iter()
                .map(|t| (values[t.0].clone(), graph.tensors[t.0].domain, graph.tensors[t.0].width))
                .collect(),
            gather,
            target: (target, domain, info.width),
            places,
            adam: AdamW::default(),
            steps: 0,
            runs: 0,
            unread: 0,
            in_flight: VecDeque::new(),
            memory: b.memory,
        };
        let flat: Vec<f32> = graph.params.iter().flat_map(|p| p.init.iter().copied()).collect();
        engine.set_params(&flat);
        Ok(engine)
    }

    /// Length of the flat parameter vector.
    pub fn param_count(&self) -> usize {
        self.places.iter().map(|p| p.rows * p.cols).sum()
    }

    /// Dispatches in a step.
    pub fn dispatches(&self) -> usize {
        self.passes.len()
    }

    /// Weights in the order of the [`Graph::param`] calls.
    pub fn set_params(&self, flat: &[f32]) {
        assert_eq!(flat.len(), self.param_count());
        let mut padded = vec![0.0f32; self.params.size() as usize / 4];
        let mut rest = flat;
        for p in &self.places {
            let stride = p.cols.next_multiple_of(4);
            for r in 0..p.rows {
                let (row, tail) = rest.split_at(p.cols);
                padded[4 * p.at + r * stride..][..p.cols].copy_from_slice(row);
                rest = tail;
            }
        }
        self.gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&padded));
    }

    fn unpadded(&self, buffer: &wgpu::Buffer) -> Result<Vec<f32>, Error> {
        let padded: Vec<f32> = self.gpu.read(buffer)?;
        let mut flat = Vec::with_capacity(self.param_count());
        for p in &self.places {
            let stride = p.cols.next_multiple_of(4);
            for r in 0..p.rows {
                flat.extend_from_slice(&padded[4 * p.at + r * stride..][..p.cols]);
            }
        }
        Ok(flat)
    }

    pub fn params(&self) -> Result<Vec<f32>, Error> {
        self.unpadded(&self.params)
    }

    /// Forgets the optimizer's moments and step count.
    pub fn reset_optimizer(&mut self) {
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.moments.iter().for_each(|m| encoder.clear_buffer(m, 0, None));
        self.gpu.queue.submit([encoder.finish()]);
        self.steps = 0;
    }

    /// Sends a batch, after checking everything that the shaders rely on.
    fn upload(&self, batch: &Batch) -> Result<Head, Error> {
        if batch.domains.len() != self.domains.len() || batch.inputs.len() != self.inputs.len() {
            return Err("the batch does not have the domains and inputs of the graph".into());
        }
        let sequences = batch.domains[0].lengths.len();
        if sequences == 0 || sequences > self.capacity.sequences {
            return Err(format!(
                "a batch of {sequences}, but there is room for 1 to {}",
                self.capacity.sequences
            )
            .into());
        }
        let queue = &self.gpu.queue;
        let mut head = Head::default();
        for (d, (rows, buffers)) in batch.domains.iter().zip(&self.domains).enumerate() {
            let total: usize = rows.lengths.iter().sum();
            if rows.lengths.len() != sequences || rows.lengths.contains(&0) {
                return Err("every domain needs the same sequences, none of them empty".into());
            }
            if total > self.capacity.rows[d] {
                return Err(format!(
                    "{total} rows in a batch, but there is room for {}",
                    self.capacity.rows[d]
                )
                .into());
            }
            if rows.ids.len() != buffers.streams {
                return Err("the batch does not have the id streams of the graph".into());
            }
            let stride = 4 * self.capacity.rows[d].next_multiple_of(8);
            for (s, (ids, &vocab)) in rows.ids.iter().zip(&buffers.vocab).enumerate() {
                if ids.len() != total || ids.iter().any(|&id| id as usize >= vocab) {
                    return Err(format!("id stream {s} is not {total} ids below {vocab}").into());
                }
                queue.write_buffer(&buffers.ids, (s * stride) as u64, bytemuck::cast_slice(ids));
            }
            let mut seqs = Vec::with_capacity(sequences);
            let mut spans = Vec::with_capacity(total);
            let mut from = 0;
            for &len in &rows.lengths {
                let span = [from, from + len as u32];
                seqs.push(span);
                spans.resize(spans.len() + len, span);
                from = span[1];
            }
            queue.write_buffer(&buffers.seqs, 0, bytemuck::cast_slice(&seqs));
            queue.write_buffer(&buffers.spans, 0, bytemuck::cast_slice(&spans));
            head.rows[d] = total as u32;
            head.seqs[d] = sequences as u32;
        }
        for (values, (buffer, domain, width)) in batch.inputs.iter().zip(&self.inputs) {
            if values.len() != head.rows[*domain] as usize * width {
                return Err("an input does not match the rows of its domain".into());
            }
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&pad(values, *width)));
        }
        if let Some(g) = &self.gather {
            let (rows, sources) = (head.rows[g.domain] as usize, head.rows[g.source] as usize);
            let mut owned = vec![[0u32; 2]; sources];
            let mut last = 0;
            for (f, &s) in batch.owner.iter().enumerate() {
                if s as usize >= sources || s < last {
                    return Err(
                        "the rows of a gather must be in order and within the source".into()
                    );
                }
                last = s;
                if owned[s as usize][1] == 0 {
                    owned[s as usize][0] = f as u32;
                }
                owned[s as usize][1] = f as u32 + 1;
            }
            if batch.owner.len() != rows {
                return Err("a gather needs a source row for every row".into());
            }
            queue.write_buffer(&g.index, 0, bytemuck::cast_slice(&batch.owner));
            queue.write_buffer(&g.owned, 0, bytemuck::cast_slice(&owned));
        }
        let (buffer, domain, width) = &self.target;
        if batch.target.len() != head.rows[*domain] as usize * width {
            return Err("the target does not match the rows of the prediction".into());
        }
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&pad(&batch.target, *width)));
        Ok(head)
    }

    fn submit(
        &mut self,
        batch: &Batch,
        lr: Option<f32>,
        queries: Option<&wgpu::QuerySet>,
    ) -> Result<(), Error> {
        let mut head = self.upload(batch)?;
        head.slot[0] = (self.runs % STATS) as u32;
        if let Some(lr) = lr {
            self.steps += 1;
            let AdamW { beta1, beta2, eps, weight_decay, clip } = self.adam;
            let t = self.steps as i32;
            head.schedule = [lr, 1.0 - beta1.powi(t), 1.0 - beta2.powi(t), clip];
            head.adam = [beta1, beta2, eps, weight_decay];
        }
        self.gpu.queue.write_buffer(&self.head, 0, bytemuck::bytes_of(&head));

        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.sums.iter().for_each(|s| encoder.clear_buffer(s, 0, None));
        let run = |compute: &mut wgpu::ComputePass, pass: &Pass| {
            let [x, y, z] = pass.count.map(|c| match c {
                Count::Fixed(n) => n as u32,
                Count::Rows(d, per) => head.rows[d].div_ceil(per as u32),
                Count::Seqs(d) => head.seqs[d],
            });
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, &pass.bind, &[]);
            compute.dispatch_workgroups(x, y, z);
        };
        let passes = || self.passes.iter().filter(|p| lr.is_some() || !p.update);
        match queries {
            Some(queries) => {
                for (i, pass) in passes().enumerate() {
                    let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(pass.label),
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: queries,
                            beginning_of_pass_write_index: Some(2 * i as u32),
                            end_of_pass_write_index: Some(2 * i as u32 + 1),
                        }),
                    });
                    run(&mut compute, pass);
                }
            }
            None => {
                let mut compute = encoder.begin_compute_pass(&Default::default());
                passes().for_each(|pass| run(&mut compute, pass));
            }
        }
        let submission = self.gpu.queue.submit([encoder.finish()]);
        self.in_flight.extend(submission);
        self.runs += 1;
        self.unread = (self.unread + 1).min(STATS);
        if self.in_flight.len() > IN_FLIGHT {
            self.gpu.wait(self.in_flight.pop_front())?;
        }
        Ok(())
    }

    /// Queues a training step and returns, usually before it has run.
    pub fn step(&mut self, batch: &Batch, lr: f32) -> Result<(), Error> {
        self.submit(batch, Some(lr), None)
    }

    /// The mean loss of a batch and its gradient, unclipped, in the order of the parameters.
    pub fn gradients(&mut self, batch: &Batch) -> Result<(f32, Vec<f32>), Error> {
        self.submit(batch, None, None)?;
        let grads = self.unpadded(&self.grads)?;
        let slot = (self.runs - 1) % STATS;
        let stats: Vec<[f32; 2]> = self.gpu.read(&self.stats)?;
        self.unread -= 1;
        Ok((stats[slot][0], grads))
    }

    /// Waits for all steps, and returns the loss and the gradient norm of those since the last call, at
    /// most [`STATS`].
    pub fn stats(&mut self) -> Result<Vec<[f32; 2]>, Error> {
        let stats: Vec<[f32; 2]> = self.gpu.read(&self.stats)?;
        self.in_flight.clear();
        let from = self.runs - std::mem::take(&mut self.unread);
        Ok((from..self.runs).map(|run| stats[run % STATS]).collect())
    }

    /// Time on the GPU by kind of shader for one training step, longest first. `None` if the GPU cannot
    /// tell. Each dispatch is timed on its own, so the sum is above that of a normal step.
    pub fn profile(&mut self, batch: &Batch, lr: f32) -> Result<Option<Vec<Timing>>, Error> {
        if !self.gpu.timestamps {
            return Ok(None);
        }
        let count = 2 * self.passes.len() as u32;
        let device = &self.gpu.device;
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        self.submit(batch, Some(lr), Some(&queries))?;
        let resolved = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("timestamps"),
            contents: bytemuck::cast_slice(&vec![0u64; count as usize]),
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&queries, 0..count, &resolved, 0);
        self.gpu.queue.submit([encoder.finish()]);
        let ticks: Vec<u64> = self.gpu.read(&resolved)?;
        let ms = f64::from(self.gpu.queue.get_timestamp_period()) * 1e-6;
        let mut by_label: HashMap<&'static str, (usize, f64)> = HashMap::new();
        for (pass, t) in self.passes.iter().zip(ticks.as_chunks::<2>().0) {
            let entry = by_label.entry(pass.label).or_default();
            entry.0 += 1;
            entry.1 += t[1].saturating_sub(t[0]) as f64 * ms;
        }
        let mut all: Vec<_> =
            by_label.into_iter().map(|(label, (count, ms))| Timing { label, count, ms }).collect();
        all.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        Ok(Some(all))
    }
}

fn pad<T: Copy + Default>(values: &[T], width: usize) -> Vec<T> {
    let stride = width.next_multiple_of(4);
    let mut out = vec![T::default(); values.len() / width * stride];
    for (to, from) in out.chunks_exact_mut(stride).zip(values.chunks_exact(width)) {
        to[..width].copy_from_slice(from);
    }
    out
}

fn conv_shape(places: &[Place], weight: Param, bias: Param, dilation: usize) -> k::Conv {
    let w = &places[weight.0];
    k::Conv {
        w4: w.cols.div_ceil(4),
        kernel: w.rows,
        dilation,
        weight: w.at,
        bias: places[bias.0].at,
    }
}

fn output(op: &Op) -> Tensor {
    match op {
        Op::Embed { out, .. }
        | Op::MatMul { out, .. }
        | Op::Conv { out, .. }
        | Op::Recur { out, .. }
        | Op::Norm { out, .. }
        | Op::Gather { out, .. } => *out,
    }
}

fn reads(op: &Op, t: Tensor) -> bool {
    match op {
        Op::Embed { add, .. } => *add == Some(t),
        Op::MatMul { x, after: After::FilmResidual { base, .. }, .. } => *x == t || *base == t,
        Op::MatMul { x, .. } | Op::Conv { x, .. } | Op::Recur { x, .. } | Op::Norm { x, .. } => {
            *x == t
        }
        Op::Gather { x, base, .. } => *x == t || *base == t,
    }
}
