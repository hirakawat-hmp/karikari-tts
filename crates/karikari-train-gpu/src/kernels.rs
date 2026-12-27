//! The WGSL of every operation, written out for the exact shape it runs at.
//!
//! Tensors are rows of `vec4<f32>`, rows padded with zeros to a multiple of four. Three patterns cover
//! everything:
//! - **blocks**: a matrix product computes a small block of the result per invocation, unrolled, so that
//!   each loaded value is used several times (`Tuning::rows` and `Tuning::cols`);
//! - **lanes**: a sum over rows, such as the gradient of a gain, runs as one loop per chunk of rows and
//!   four channels. Each chunk adds to its own copy of the gradients, which are summed once at the end;
//! - **sequences**: the recurrence is independent between channels and between sequences, so each
//!   invocation walks one sequence from end to end for four channels.

use std::fmt::Write;

/// Sizes that change the speed but not the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Rows per block of a matrix product: 2, 4 or 8.
    pub rows: usize,
    /// Columns per block of a matrix product: 4, 8 or 16.
    pub cols: usize,
    /// Copies of the gradients, each for its own chunk of rows.
    pub chunks: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self { rows: 4, cols: 8, chunks: 16 }
    }
}

/// How many workgroups a dispatch needs in one dimension.
#[derive(Clone, Copy, Debug)]
pub enum Count {
    Fixed(usize),
    /// Rows of a domain divided by this.
    Rows(usize, usize),
    /// Sequences of a domain.
    Seqs(usize),
}

pub struct Kernel {
    pub label: &'static str,
    pub source: String,
    /// Which bindings are written. All of them are storage buffers, after the header at binding 0.
    pub writes: Vec<bool>,
    pub count: [Count; 3],
}

const HEADER: &str = "
struct Head {
    rows: vec4<u32>,
    seqs: vec4<u32>,
    slot: vec4<u32>,
    schedule: vec4<f32>,
    adam: vec4<f32>,
}
@group(0) @binding(0) var<uniform> head: Head;
fn sigmoid4(z: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-clamp(z, vec4(-40.0), vec4(40.0)))); }
fn silu_slope(v: vec4<f32>) -> vec4<f32> { let s = sigmoid4(v); return s * (1.0 + v * (1.0 - s)); }
";

struct Binding {
    name: &'static str,
    element: &'static str,
    write: bool,
}

const fn read(name: &'static str) -> Binding {
    Binding { name, element: "vec4<f32>", write: false }
}
const fn read_as(name: &'static str, element: &'static str) -> Binding {
    Binding { name, element, write: false }
}
const fn write(name: &'static str) -> Binding {
    Binding { name, element: "vec4<f32>", write: true }
}
const fn write_as(name: &'static str, element: &'static str) -> Binding {
    Binding { name, element, write: true }
}

/// Replaces `$name` with its value.
fn fill(source: &str, values: &[(&str, usize)]) -> String {
    let mut values = values.to_vec();
    values.sort_by_key(|v| std::cmp::Reverse(v.0.len()));
    let mut out = source.to_string();
    for (name, value) in values {
        out = out.replace(&format!("${name}"), &format!("{value}u"));
    }
    debug_assert!(!out.contains('$'), "unfilled name in {out}");
    out
}

fn kernel(
    label: &'static str,
    bindings: &[Binding],
    size: [usize; 3],
    count: [Count; 3],
    outside: &str,
    body: &str,
) -> Kernel {
    let mut source = HEADER.to_string();
    for (i, b) in bindings.iter().enumerate() {
        let access = if b.write { "read_write" } else { "read" };
        let _ = writeln!(
            source,
            "@group(0) @binding({}) var<storage, {access}> {}: array<{}>;",
            i + 1,
            b.name,
            b.element
        );
    }
    let _ = write!(
        source,
        "{outside}\n@compute @workgroup_size({}, {}, {})\nfn main(@builtin(global_invocation_id) id: vec3<u32>, \
         @builtin(local_invocation_index) local: u32) {{\n{body}\n}}\n",
        size[0], size[1], size[2]
    );
    Kernel { label, source, writes: bindings.iter().map(|b| b.write).collect(), count }
}

const fn groups(items: usize, size: usize) -> Count {
    Count::Fixed(items.div_ceil(size))
}

/// The bounds of chunk `id.<axis>` of the rows of a domain.
fn chunk(domain: usize, chunks: usize, axis: char) -> String {
    format!(
        "let rows = head.rows[{domain}]; let lo = rows * id.{axis} / {chunks}u; \
         let hi = rows * (id.{axis} + 1u) / {chunks}u;\n"
    )
}

/// The largest block width that divides the padded width.
fn block(cols: usize, width4: usize) -> usize {
    let mut c4 = (cols / 4).max(1);
    while !width4.is_multiple_of(c4) {
        c4 /= 2;
    }
    c4
}

/// Where a matrix is: its shape and its offset, in `vec4`s, into the parameters.
#[derive(Clone, Copy)]
pub struct Matrix {
    pub outputs: usize,
    pub inputs: usize,
    pub at: usize,
}

impl Matrix {
    fn n4(&self) -> usize {
        self.outputs.div_ceil(4)
    }
    fn k4(&self) -> usize {
        self.inputs.div_ceil(4)
    }
}

/// [`crate::graph::After`], with offsets.
#[derive(Clone, Copy)]
pub enum Tail {
    Nothing,
    Silu,
    Film { at: usize },
}

/// `x, weight, params, out` and, by `tail`, `before the activation` or `product, base`.
pub fn matmul(t: Tuning, domain: usize, m: Matrix, bias: Option<usize>, tail: Tail) -> Kernel {
    let (n4, k4, c4) = (m.n4(), m.k4(), block(t.cols, m.n4()));
    let mut b = String::new();
    let _ = writeln!(b, "let f = id.y * {}u; let o = id.x * {c4}u;", t.rows);
    let _ = writeln!(b, "if (f >= head.rows[{domain}] || o >= {n4}u) {{ return; }}");
    for r in 0..t.rows {
        for j in 0..c4 {
            let _ = writeln!(b, "var y{r}_{j} = vec4<f32>();");
        }
    }
    let _ = writeln!(b, "for (var i = 0u; i < {k4}u; i++) {{");
    for r in 0..t.rows {
        let _ = writeln!(b, "let x{r} = x[(f + {r}u) * {k4}u + i];");
    }
    for c in 0..4 * c4 {
        let _ = writeln!(b, "let w{c} = weight[{}u + (o * 4u + {c}u) * {k4}u + i];", m.at);
    }
    for r in 0..t.rows {
        for j in 0..c4 {
            let dots: Vec<_> = (0..4).map(|q| format!("dot(x{r}, w{})", 4 * j + q)).collect();
            let _ = writeln!(b, "y{r}_{j} += vec4({});", dots.join(", "));
        }
    }
    b.push_str("}\n");
    for r in 0..t.rows {
        for j in 0..c4 {
            let _ = writeln!(b, "{{ let at = (f + {r}u) * {n4}u + o + {j}u; let c = o + {j}u;");
            match bias {
                Some(at) => {
                    let _ = writeln!(b, "let y = y{r}_{j} + params[{at}u + c];");
                }
                None => {
                    let _ = writeln!(b, "let y = y{r}_{j};");
                }
            }
            match tail {
                Tail::Nothing => b.push_str("out[at] = y; }\n"),
                Tail::Silu => b.push_str("before[at] = y; out[at] = y * sigmoid4(y); }\n"),
                Tail::Film { at } => {
                    let _ = writeln!(
                        b,
                        "before[at] = y; out[at] = base[at] + y * (1.0 + params[{at}u + c]) + params[{}u + c]; }}",
                        at + n4
                    );
                }
            }
        }
    }
    let mut bindings = vec![read("x"), read("weight"), read("params"), write("out")];
    match tail {
        Tail::Nothing => {}
        Tail::Silu => bindings.push(write("before")),
        Tail::Film { .. } => bindings.extend([write("before"), read("base")]),
    }
    kernel(
        "matmul",
        &bindings,
        [8, 8, 1],
        [groups(n4 / c4, 8), Count::Rows(domain, 8 * t.rows), Count::Fixed(1)],
        "",
        &b,
    )
}

/// The gradient of [`matmul`] for its input: `gy, weight, gx` and, with `silu`, the input's values from
/// before its activation, whose slope is applied right away.
pub fn matmul_back(t: Tuning, domain: usize, m: Matrix, silu: bool, add: bool) -> Kernel {
    let (n4, k4, c4) = (m.n4(), m.k4(), block(t.cols, m.k4()));
    let mut b = String::new();
    let _ = writeln!(b, "let f = id.y * {}u; let o = id.x * {c4}u;", t.rows);
    let _ = writeln!(b, "if (f >= head.rows[{domain}] || o >= {k4}u) {{ return; }}");
    for r in 0..t.rows {
        for j in 0..c4 {
            let _ = writeln!(b, "var y{r}_{j} = vec4<f32>();");
        }
    }
    let _ = writeln!(b, "for (var i = 0u; i < {n4}u; i++) {{");
    for r in 0..t.rows {
        let _ = writeln!(b, "let d{r} = gy[(f + {r}u) * {n4}u + i];");
    }
    for q in 0..4 {
        for j in 0..c4 {
            let _ = writeln!(
                b,
                "let w{q}_{j} = weight[{}u + (i * 4u + {q}u) * {k4}u + o + {j}u];",
                m.at
            );
        }
    }
    for r in 0..t.rows {
        for j in 0..c4 {
            for (q, axis) in ["x", "y", "z", "w"].iter().enumerate() {
                let _ = writeln!(b, "y{r}_{j} = fma(vec4(d{r}.{axis}), w{q}_{j}, y{r}_{j});");
            }
        }
    }
    b.push_str("}\n");
    for r in 0..t.rows {
        for j in 0..c4 {
            let _ = writeln!(b, "{{ let at = (f + {r}u) * {k4}u + o + {j}u;");
            let slope = if silu { " * silu_slope(before[at])" } else { "" };
            let old = if add { "gx[at] + " } else { "" };
            let _ = writeln!(b, "gx[at] = {old}y{r}_{j}{slope}; }}");
        }
    }
    let mut bindings = vec![read("gy"), read("weight"), write("gx")];
    if silu {
        bindings.push(read("before"));
    }
    kernel(
        "matmul_back",
        &bindings,
        [8, 8, 1],
        [groups(k4 / c4, 8), Count::Rows(domain, 8 * t.rows), Count::Fixed(1)],
        "",
        &b,
    )
}

/// The gradient of [`matmul`] for its weights: `gy, x, sums`.
pub fn matmul_grad(
    t: Tuning,
    domain: usize,
    m: Matrix,
    bias: Option<usize>,
    params4: usize,
) -> Kernel {
    let (n4, k4) = (m.n4(), m.k4());
    let (a4, b4) = (block(8, n4), block(8, k4));
    let mut b = chunk(domain, t.chunks, 'z');
    let _ = writeln!(b, "let n = id.y * {a4}u; let k = id.x * {b4}u;");
    let _ = writeln!(b, "if (n >= {n4}u || k >= {k4}u) {{ return; }}");
    for a in 0..a4 {
        let _ = writeln!(b, "var s{a} = vec4<f32>();");
        for q in 0..4 {
            for j in 0..b4 {
                let _ = writeln!(b, "var g{a}{q}{j} = vec4<f32>();");
            }
        }
    }
    b.push_str("for (var f = lo; f < hi; f++) {\n");
    for a in 0..a4 {
        let _ = writeln!(b, "let d{a} = gy[f * {n4}u + n + {a}u];");
        if bias.is_some() {
            let _ = writeln!(b, "s{a} += d{a};");
        }
    }
    for j in 0..b4 {
        let _ = writeln!(b, "let x{j} = x[f * {k4}u + k + {j}u];");
    }
    for a in 0..a4 {
        for (q, axis) in ["x", "y", "z", "w"].iter().enumerate() {
            for j in 0..b4 {
                let _ = writeln!(b, "g{a}{q}{j} = fma(vec4(d{a}.{axis}), x{j}, g{a}{q}{j});");
            }
        }
    }
    let _ = writeln!(b, "}}\nlet copy = id.z * {params4}u;");
    for a in 0..a4 {
        for q in 0..4 {
            for j in 0..b4 {
                let _ = writeln!(
                    b,
                    "sums[copy + {}u + ((n + {a}u) * 4u + {q}u) * {k4}u + k + {j}u] += g{a}{q}{j};",
                    m.at
                );
            }
        }
        if let Some(at) = bias {
            let _ = writeln!(b, "if (k == 0u) {{ sums[copy + {at}u + n + {a}u] += s{a}; }}");
        }
    }
    kernel(
        "matmul_grad",
        &[read("gy"), read("x"), write("sums")],
        [8, 8, 1],
        [groups(k4 / b4, 8), groups(n4 / a4, 8), Count::Fixed(t.chunks)],
        "",
        &b,
    )
}

/// The gradient through an activation that no product could take along: `before, g`.
pub fn silu_back(domain: usize, w4: usize) -> Kernel {
    kernel(
        "silu_back",
        &[read("before"), write("g")],
        [8, 8, 1],
        [groups(w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
             let at = id.y * $w4 + id.x;
             g[at] *= silu_slope(before[at]);",
            &[("w4", w4), ("domain", domain)],
        ),
    )
}

/// `a += b`: `b, a`.
pub fn add(domain: usize, w4: usize) -> Kernel {
    kernel(
        "add",
        &[read("b"), write("a")],
        [8, 8, 1],
        [groups(w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
             a[id.y * $w4 + id.x] += b[id.y * $w4 + id.x];",
            &[("w4", w4), ("domain", domain)],
        ),
    )
}

/// The gradient of the gains of [`Tail::Film`]: `product, gy, params, gx, sums`.
pub fn film_back(t: Tuning, domain: usize, w4: usize, at: usize, params4: usize) -> Kernel {
    let body = chunk(domain, t.chunks, 'y')
        + "if (id.x >= $w4) { return; }
           let gain = 1.0 + params[$at + id.x];
           var scale = vec4<f32>(); var shift = vec4<f32>();
           for (var f = lo; f < hi; f++) {
               let i = f * $w4 + id.x;
               let g = gy[i];
               scale = fma(g, product[i], scale); shift += g;
               gx[i] = g * gain;
           }
           sums[id.y * $params4 + $at + id.x] += scale;
           sums[id.y * $params4 + $at + $w4 + id.x] += shift;";
    kernel(
        "film_back",
        &[read("product"), read("gy"), read("params"), write("gx"), write("sums")],
        [32, 1, 1],
        [groups(w4, 32), Count::Fixed(t.chunks), Count::Fixed(1)],
        "",
        &fill(&body, &[("w4", w4), ("at", at), ("params4", params4)]),
    )
}

/// `x, params, out, inverse`, the last one keeping `1 / rms` of each row.
pub fn norm(domain: usize, width: usize, at: usize) -> Kernel {
    kernel(
        "norm",
        &[read("x"), read("params"), write("out"), write_as("inverse", "f32")],
        [64, 1, 1],
        [Count::Rows(domain, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= head.rows[$domain]) { return; }
             let row = id.x * $w4;
             var sum = 0.0;
             for (var i = 0u; i < $w4; i++) { let v = x[row + i]; sum += dot(v, v); }
             let inv = 1.0 / sqrt(sum / f32($width) + 1e-5);
             inverse[id.x] = inv;
             for (var i = 0u; i < $w4; i++) { out[row + i] = x[row + i] * inv * params[$at + i]; }",
            &[("domain", domain), ("w4", width.div_ceil(4)), ("width", width), ("at", at)],
        ),
    )
}

/// `x, inverse, gy, params, gx`
pub fn norm_back(domain: usize, width: usize, at: usize, add: bool) -> Kernel {
    let body = "if (id.x >= head.rows[$domain]) { return; }
         let row = id.x * $w4;
         let inv = inverse[id.x];
         var along = 0.0;
         for (var i = 0u; i < $w4; i++) { along += dot(gy[row + i] * params[$at + i], x[row + i]); }
         along *= inv * inv * inv / f32($width);
         for (var i = 0u; i < $w4; i++) {
             gx[row + i] = OLD gy[row + i] * params[$at + i] * inv - x[row + i] * along;
         }"
    .replace("OLD", if add { "gx[row + i] +" } else { "" });
    kernel(
        "norm_back",
        &[read("x"), read_as("inverse", "f32"), read("gy"), read("params"), write("gx")],
        [64, 1, 1],
        [Count::Rows(domain, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(
            &body,
            &[("domain", domain), ("w4", width.div_ceil(4)), ("width", width), ("at", at)],
        ),
    )
}

/// `x, inverse, gy, sums`
pub fn norm_grad(t: Tuning, domain: usize, w4: usize, at: usize, params4: usize) -> Kernel {
    let body = chunk(domain, t.chunks, 'y')
        + "if (id.x >= $w4) { return; }
           var sum = vec4<f32>();
           for (var f = lo; f < hi; f++) {
               let i = f * $w4 + id.x;
               sum = fma(gy[i], x[i] * inverse[f], sum);
           }
           sums[id.y * $params4 + $at + id.x] += sum;";
    kernel(
        "norm_grad",
        &[read("x"), read_as("inverse", "f32"), read("gy"), write("sums")],
        [32, 1, 1],
        [groups(w4, 32), Count::Fixed(t.chunks), Count::Fixed(1)],
        "",
        &fill(&body, &[("w4", w4), ("at", at), ("params4", params4)]),
    )
}

/// Shape of a depthwise convolution and the offsets of its weights.
#[derive(Clone, Copy)]
pub struct Conv {
    pub w4: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub weight: usize,
    pub bias: usize,
}

/// `x, params, spans, out`
pub fn conv(domain: usize, c: Conv) -> Kernel {
    let mut b = fill(
        "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
         let span = vec2<i32>(spans[id.y]); let f = i32(id.y);
         var y = params[$bias + id.x];",
        &[("w4", c.w4), ("domain", domain), ("bias", c.bias)],
    );
    for k in 0..c.kernel {
        let shift = (k as i32 - (c.kernel / 2) as i32) * c.dilation as i32;
        let _ = writeln!(
            b,
            "{{ let s = f + ({shift}); if (s >= span.x && s < span.y) {{ \
             y = fma(x[u32(s) * {0}u + id.x], params[{1}u + id.x], y); }} }}",
            c.w4,
            c.weight + k * c.w4
        );
    }
    let _ = writeln!(b, "out[id.y * {}u + id.x] = y;", c.w4);
    kernel(
        "conv",
        &[read("x"), read("params"), read_as("spans", "vec2<u32>"), write("out")],
        [8, 8, 1],
        [groups(c.w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &b,
    )
}

/// `gy, params, spans, gx`
pub fn conv_back(domain: usize, c: Conv, add: bool) -> Kernel {
    let mut b = fill(
        "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
         let span = vec2<i32>(spans[id.y]); let f = i32(id.y);
         var y = vec4<f32>();",
        &[("w4", c.w4), ("domain", domain)],
    );
    for k in 0..c.kernel {
        let shift = ((c.kernel / 2) as i32 - k as i32) * c.dilation as i32;
        let _ = writeln!(
            b,
            "{{ let s = f + ({shift}); if (s >= span.x && s < span.y) {{ \
             y = fma(gy[u32(s) * {0}u + id.x], params[{1}u + id.x], y); }} }}",
            c.w4,
            c.weight + k * c.w4
        );
    }
    let sign = if add { "+=" } else { "=" };
    let _ = writeln!(b, "gx[id.y * {}u + id.x] {sign} y;", c.w4);
    kernel(
        "conv_back",
        &[read("gy"), read("params"), read_as("spans", "vec2<u32>"), write("gx")],
        [8, 8, 1],
        [groups(c.w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &b,
    )
}

/// `gy, x, spans, sums`
pub fn conv_grad(t: Tuning, domain: usize, c: Conv, params4: usize) -> Kernel {
    let mut b = chunk(domain, t.chunks, 'y');
    let _ = writeln!(b, "if (id.x >= {}u) {{ return; }}\nvar bias = vec4<f32>();", c.w4);
    for k in 0..c.kernel {
        let _ = writeln!(b, "var g{k} = vec4<f32>();");
    }
    let _ = writeln!(
        b,
        "for (var f = lo; f < hi; f++) {{ let span = vec2<i32>(spans[f]); let g = gy[f * {}u + id.x]; bias += g;",
        c.w4
    );
    for k in 0..c.kernel {
        let shift = (k as i32 - (c.kernel / 2) as i32) * c.dilation as i32;
        let _ = writeln!(
            b,
            "{{ let s = i32(f) + ({shift}); if (s >= span.x && s < span.y) {{ \
             g{k} = fma(g, x[u32(s) * {0}u + id.x], g{k}); }} }}",
            c.w4
        );
    }
    let _ = writeln!(b, "}}\nlet copy = id.y * {params4}u + id.x;");
    for k in 0..c.kernel {
        let _ = writeln!(b, "sums[copy + {}u] += g{k};", c.weight + k * c.w4);
    }
    let _ = writeln!(b, "sums[copy + {}u] += bias;", c.bias);
    kernel(
        "conv_grad",
        &[read("gy"), read("x"), read_as("spans", "vec2<u32>"), write("sums")],
        [32, 1, 1],
        [groups(c.w4, 32), Count::Fixed(t.chunks), Count::Fixed(1)],
        "",
        &b,
    )
}

const RECUR_STEP: &str = "
fn soft_plus(p: vec4<f32>) -> vec4<f32> { return select(log(1.0 + exp(min(p, vec4(20.0)))), p, p > vec4(20.0)); }
";

/// `x, params, seqs, out, state`: the RG-LRU of `karikari_train::rglru`, plus its input.
pub fn recur(domain: usize, w4: usize, at: usize, reverse: bool) -> Kernel {
    let body = "if (id.x >= $w4) { return; }
        let seq = seqs[id.y]; let c = id.x;
        let wr = params[$at + c]; let br = params[$at + $w4 + c];
        let wi = params[$at + 2u * $w4 + c]; let bi = params[$at + 3u * $w4 + c];
        let rate = -8.0 * soft_plus(params[$at + 4u * $w4 + c]);
        var h = vec4<f32>();
        for (var j = seq.x; j < seq.y; j++) {
            let at = (ROW) * $w4 + c;
            let v = x[at];
            let a = exp(rate * sigmoid4(fma(wr, v, br)));
            let s = sqrt(1.0 - a * a + 1e-6);
            h = fma(a, h, s * (sigmoid4(fma(wi, v, bi)) * v));
            state[at] = h;
            out[at] = v + h;
        }"
    .replace("ROW", if reverse { "seq.x + seq.y - 1u - j" } else { "j" });
    kernel(
        "recur",
        &[read("x"), read("params"), read_as("seqs", "vec2<u32>"), write("out"), write("state")],
        [32, 1, 1],
        [groups(w4, 32), Count::Seqs(domain), Count::Fixed(1)],
        RECUR_STEP,
        &fill(&body, &[("w4", w4), ("at", at)]),
    )
}

/// `x, state, gy, params, seqs, gx, sums`. `recurrent4` is the size of the gradients of one sequence.
pub fn recur_back(
    domain: usize,
    w4: usize,
    at: usize,
    reverse: bool,
    recurrent4: usize,
    add: bool,
) -> Kernel {
    let (row, before) =
        if reverse { ("seq.x + seq.y - 1u - j", "row + 1u") } else { ("j", "row - 1u") };
    let body = "if (id.x >= $w4) { return; }
        let seq = seqs[id.y]; let c = id.x;
        let wr = params[$at + c]; let br = params[$at + $w4 + c];
        let wi = params[$at + 2u * $w4 + c]; let bi = params[$at + 3u * $w4 + c];
        let p = params[$at + 4u * $w4 + c];
        let rate = -8.0 * soft_plus(p);
        var next = vec4<f32>();
        var gwr = vec4<f32>(); var gbr = vec4<f32>(); var gwi = vec4<f32>(); var gbi = vec4<f32>();
        var gp = vec4<f32>();
        for (var j = seq.y; j > seq.x;) {
            j--;
            let row = ROW;
            let at = row * $w4 + c;
            let v = x[at];
            let r = sigmoid4(fma(wr, v, br));
            let i = sigmoid4(fma(wi, v, bi));
            let a = exp(rate * r);
            let s = sqrt(1.0 - a * a + 1e-6);
            var before = vec4<f32>();
            if (j > seq.x) { before = state[(BEFORE) * $w4 + c]; }
            let g = gy[at];
            let dh = g + next;
            next = dh * a;
            let dlog = dh * (before - (a / s) * (i * v)) * a;
            gp += dlog * r;
            let dr = dlog * rate * r * (1.0 - r);
            gwr = fma(dr, v, gwr); gbr += dr;
            let du = dh * s;
            let di = du * v * i * (1.0 - i);
            gwi = fma(di, v, gwi); gbi += di;
            gx[at] = OLD g + du * i + dr * wr + di * wi;
        }
        let slot = id.y * $recurrent4 + $at + c;
        sums[slot] += gwr; sums[slot + $w4] += gbr; sums[slot + 2u * $w4] += gwi; sums[slot + 3u * $w4] += gbi;
        sums[slot + 4u * $w4] += gp * -8.0 * sigmoid4(p);"
        .replace("ROW", row)
        .replace("BEFORE", before)
        .replace("OLD", if add { "gx[at] +" } else { "" });
    kernel(
        "recur_back",
        &[
            read("x"),
            read("state"),
            read("gy"),
            read("params"),
            read_as("seqs", "vec2<u32>"),
            write("gx"),
            write("sums"),
        ],
        [32, 1, 1],
        [groups(w4, 32), Count::Seqs(domain), Count::Fixed(1)],
        RECUR_STEP,
        &fill(&body, &[("w4", w4), ("at", at), ("recurrent4", recurrent4)]),
    )
}

/// `params, ids, out` and, with `add`, the tensor to add. `tables` are offsets and id streams; the
/// streams lie one after another, `capacity` rows each.
pub fn embed(
    domain: usize,
    w4: usize,
    tables: &[(usize, usize)],
    capacity: usize,
    add: bool,
) -> Kernel {
    let start = if add { "base[at]" } else { "vec4<f32>()" };
    let mut b = fill(
        "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
         let at = id.y * $w4 + id.x;",
        &[("w4", w4), ("domain", domain)],
    );
    let _ = writeln!(b, "var y = {start};");
    for (at, stream) in tables {
        let _ =
            writeln!(b, "y += params[{at}u + ids[{}u + id.y] * {w4}u + id.x];", stream * capacity);
    }
    b.push_str("out[at] = y;");
    let mut bindings = vec![read("params"), read_as("ids", "u32"), write("out")];
    if add {
        bindings.push(read("base"));
    }
    kernel(
        "embed",
        &bindings,
        [8, 8, 1],
        [groups(w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &b,
    )
}

/// `gy, ids, sums`
pub fn embed_grad(
    t: Tuning,
    domain: usize,
    w4: usize,
    tables: &[(usize, usize)],
    capacity: usize,
    params4: usize,
) -> Kernel {
    let mut b = chunk(domain, t.chunks, 'y');
    let _ = writeln!(b, "if (id.x >= {w4}u) {{ return; }}\nlet copy = id.y * {params4}u + id.x;");
    let _ = writeln!(b, "for (var f = lo; f < hi; f++) {{ let g = gy[f * {w4}u + id.x];");
    for (at, stream) in tables {
        let _ = writeln!(b, "sums[copy + {at}u + ids[{}u + f] * {w4}u] += g;", stream * capacity);
    }
    b.push('}');
    kernel(
        "embed_grad",
        &[read("gy"), read_as("ids", "u32"), write("sums")],
        [32, 1, 1],
        [groups(w4, 32), Count::Fixed(t.chunks), Count::Fixed(1)],
        "",
        &b,
    )
}

/// `x, index, base, out`: `base` plus row `index[f]` of `x` for each row `f` of `domain`.
pub fn gather(domain: usize, w4: usize) -> Kernel {
    kernel(
        "gather",
        &[read("x"), read_as("index", "u32"), read("base"), write("out")],
        [8, 8, 1],
        [groups(w4, 8), Count::Rows(domain, 8), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
             let at = id.y * $w4 + id.x;
             out[at] = base[at] + x[index[id.y] * $w4 + id.x];",
            &[("w4", w4), ("domain", domain)],
        ),
    )
}

/// `gy, owned, gx`, `owned` being the rows that each row of the source was repeated for.
pub fn gather_back(source: usize, w4: usize, add: bool) -> Kernel {
    let body = "if (id.x >= $w4 || id.y >= head.rows[$domain]) { return; }
         let at = id.y * $w4 + id.x; let range = owned[id.y];
         var y = START;
         for (var f = range.x; f < range.y; f++) { y += gy[f * $w4 + id.x]; }
         gx[at] = y;"
        .replace("START", if add { "gx[at]" } else { "vec4<f32>()" });
    kernel(
        "gather_back",
        &[read("gy"), read_as("owned", "vec2<u32>"), write("gx")],
        [8, 8, 1],
        [groups(w4, 8), Count::Rows(source, 8), Count::Fixed(1)],
        "",
        &fill(&body, &[("w4", w4), ("domain", source)]),
    )
}

/// `pred, target, spans, gy, losses`. The target is two half floats per word.
pub fn loss(domain: usize, width: usize, source: &str) -> Kernel {
    let w4 = width.div_ceil(4);
    let outside = fill(
        "const WIDTH = $width;
         var<private> p: array<f32, $padded>;
         var<private> t: array<f32, $padded>;
         var<private> g: array<f32, $padded>;\n",
        &[("width", width), ("padded", 4 * w4)],
    ) + source;
    kernel(
        "loss",
        &[
            read("pred"),
            read_as("goal", "vec2<u32>"),
            read_as("spans", "vec2<u32>"),
            write("gy"),
            write_as("losses", "f32"),
        ],
        [64, 1, 1],
        [Count::Rows(domain, 64), Count::Fixed(1), Count::Fixed(1)],
        &outside,
        &fill(
            "if (id.x >= head.rows[$domain]) { return; }
             let row = id.x * $w4;
             for (var i = 0u; i < $w4; i++) {
                 let a = pred[row + i]; let b = goal[row + i];
                 let c = vec4(unpack2x16float(b.x), unpack2x16float(b.y));
                 for (var j = 0u; j < 4u; j++) { p[4u * i + j] = a[j]; t[4u * i + j] = c[j]; }
             }
             let span = spans[id.x];
             let share = 1.0 / (f32(span.y - span.x) * f32(head.seqs[$domain]));
             losses[id.x] = row_loss() * share;
             for (var i = 0u; i < $w4; i++) {
                 gy[row + i] = share * vec4(g[4u * i], g[4u * i + 1u], g[4u * i + 2u], g[4u * i + 3u]);
             }",
            &[("domain", domain), ("w4", w4)],
        ),
    )
}

const STRIPES: &str = "var<workgroup> parts: array<f32, 256>;\n";

/// One workgroup that sums `ITEM` for `i` below `LEN`, then runs `END` with the `total`.
fn striped(item: &str, len: &str, end: &str) -> String {
    format!(
        "var sum = 0.0;
         for (var i = local; i < {len}; i += 256u) {{ sum += {item}; }}
         parts[local] = sum;
         workgroupBarrier();
         if (local == 0u) {{
             var total = 0.0;
             for (var i = 0u; i < 256u; i++) {{ total += parts[i]; }}
             {end}
         }}"
    )
}

const ONCE: [Count; 3] = [Count::Fixed(1); 3];

/// `losses, stats`
pub fn loss_sum(domain: usize) -> Kernel {
    let body =
        striped("losses[i]", &format!("head.rows[{domain}]"), "stats[head.slot.x].x = total;");
    let bindings = [read_as("losses", "f32"), write_as("stats", "vec2<f32>")];
    kernel("loss_sum", &bindings, [256, 1, 1], ONCE, STRIPES, &body)
}

/// `grads, stats`: the norm of all gradients.
pub fn grad_norm(params4: usize) -> Kernel {
    let end = "stats[head.slot.x].y = sqrt(total);";
    let body = striped("dot(grads[i], grads[i])", &format!("{params4}u"), end);
    let bindings = [read("grads"), write_as("stats", "vec2<f32>")];
    kernel("grad_norm", &bindings, [256, 1, 1], ONCE, STRIPES, &body)
}

/// `params, scales`: the mean magnitude of a matrix.
pub fn ternary_scale(m: Matrix, slot: usize) -> Kernel {
    let item = format!("dot(abs(params[{}u + i]), vec4(1.0))", m.at);
    let end = format!("scales[{slot}u] = total / {}.0;", m.outputs * m.inputs);
    let body = striped(&item, &format!("{}u", m.outputs * m.k4()), &end);
    let bindings = [read("params"), write_as("scales", "f32")];
    kernel("quantize", &bindings, [256, 1, 1], ONCE, STRIPES, &body)
}

/// `params, scales, weight`
pub fn ternary(m: Matrix, slot: usize) -> Kernel {
    let len = m.outputs * m.k4();
    kernel(
        "quantize",
        &[read("params"), read_as("scales", "f32"), write("weight")],
        [64, 1, 1],
        [groups(len, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $len) { return; }
             let scale = scales[$slot];
             let v = params[$at + id.x] * select(0.0, 1.0 / scale, scale > 1e-12);
             weight[$at + id.x] = scale * (step(vec4(0.5), v) - step(vec4(0.5), -v));",
            &[("len", len), ("slot", slot), ("at", m.at)],
        ),
    )
}

/// `params, weight`
pub fn int4(m: Matrix) -> Kernel {
    kernel(
        "quantize",
        &[read("params"), write("weight")],
        [64, 1, 1],
        [groups(m.outputs, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $n) { return; }
             let row = $at + id.x * $k4;
             var top = vec4<f32>();
             for (var i = 0u; i < $k4; i++) { top = max(top, abs(params[row + i])); }
             let peak = max(max(top.x, top.y), max(top.z, top.w));
             let inverse = select(0.0, 7.0 / peak, peak > 1e-12);
             for (var i = 0u; i < $k4; i++) {
                 let v = params[row + i] * inverse;
                 weight[row + i] = sign(v) * min(floor(abs(v) + 0.5), vec4(7.0)) * (peak / 7.0);
             }",
            &[("n", m.outputs), ("k4", m.k4()), ("at", m.at)],
        ),
    )
}

/// `sums, grads`: adds up the `copies` of gradients `from..to`, `stride` apart.
pub fn reduce(from: usize, to: usize, copies: Count, stride: usize) -> Kernel {
    let copies = match copies {
        Count::Fixed(n) => format!("{n}u"),
        Count::Seqs(domain) => format!("head.seqs[{domain}]"),
        Count::Rows(..) => unreachable!("gradients are not kept per row"),
    };
    let body = "let at = $from + id.x;
         if (at >= $to) { return; }
         var sum = vec4<f32>();
         for (var i = 0u; i < COPIES; i++) { sum += sums[i * $stride + at]; }
         grads[at] = sum;"
        .replace("COPIES", &copies);
    kernel(
        "reduce",
        &[read("sums"), write("grads")],
        [64, 1, 1],
        [groups(to - from, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(&body, &[("from", from), ("to", to), ("stride", stride)]),
    )
}

/// `grads, stats, first, second, params`: clipping and AdamW as in `karikari_train`.
pub fn adamw(params4: usize) -> Kernel {
    kernel(
        "adamw",
        &[
            read("grads"),
            read_as("stats", "vec2<f32>"),
            write("first"),
            write("second"),
            write("params"),
        ],
        [64, 1, 1],
        [groups(params4, 64), Count::Fixed(1), Count::Fixed(1)],
        "",
        &fill(
            "if (id.x >= $params4) { return; }
             let norm = stats[head.slot.x].y; let limit = head.schedule.w;
             let clip = select(1.0, limit / norm, limit > 0.0 && norm > limit);
             let g = grads[id.x] * clip;
             let b = head.adam;
             let m = b.x * first[id.x] + (1.0 - b.x) * g;
             let v = b.y * second[id.x] + (1.0 - b.y) * g * g;
             first[id.x] = m; second[id.x] = v;
             let p = params[id.x];
             params[id.x] = p - head.schedule.x
                 * (m / head.schedule.y / (sqrt(v / head.schedule.z) + b.z) + b.w * p);",
            &[("params4", params4)],
        ),
    )
}
