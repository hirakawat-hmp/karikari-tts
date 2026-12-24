// もとの chibi-tts(本家の chibi-runtime)と、容量と速さを比べ、Markdown の表を出す
//   npm run build && npm install --no-save chibi-runtime@0.4.0 && node bench/compare.mjs
import { execFileSync } from "node:child_process";
import { readFile, stat } from "node:fs/promises";
import { cpus } from "node:os";
import { fileURLToPath } from "node:url";
import { load as loadVoice } from "chibi-runtime/tts";
import { load as loadReader } from "chibi-runtime/yomi";
import { KarikariTTS } from "karikari-runtime";

const root = new URL("../../", import.meta.url);
const web = new URL("../", import.meta.url);
const model = (name) => readFile(new URL(`models/${name}`, root));
const upstream = JSON.parse(await readFile(new URL("node_modules/chibi-runtime/package.json", web))).version;
const replies = "chibi-tts-rs/crates/chibi-tts-stream/examples/replies.txt";
const text = (await readFile(new URL(replies, root), "utf8")).trim();

// ブラウザが読み込むファイル。relaxed SIMD のあるブラウザの場合
const lib = "web/node_modules/chibi-runtime";
const ours = "web/runtime";
const files = {
  "声のモデル": [["models/chibi-tts-int4.gguf"], ["web/voice/chibi-tts-5layer-ternary.gguf"]],
  "読みのモデルと辞書": [
    ["models/chibi-yomi-int4.gguf", "models/words.tsv"],
    ["models/lexibit-yomi-fast.lbq", "models/dictionary.lyx"],
  ],
  "WebAssemblyとJavaScript": [
    [
      ...["tts.mjs", "yomi.mjs", "load.mjs", "fetch.mjs", "catalog.mjs", "frontend.js", "layer1.mjs"].map((f) => `${lib}/js/${f}`),
      ...["tts", "yomi"].flatMap((c) => [".js", "_bg.wasm"].map((end) => `${lib}/dist/${c}/web/relaxed/chibi_${c}${end}`)),
    ],
    [
      "web/js/browser.js", "web/js/karikari.js", `${ours}/js/browser.js`, `${ours}/js/tts.js`,
      ...["chibi_tts_web.js", "relaxed.wasm", "lexibit.mjs", "lexibit.wasm"].map((f) => `${ours}/dist/${f}`),
    ],
  ],
};
const sizes = [];
for (const [name, both] of Object.entries(files)) {
  const [theirs, mine] = await Promise.all(both.map(async (list) =>
    (await Promise.all(list.map((f) => stat(new URL(f, root))))).reduce((sum, { size }) => sum + size, 0)));
  sizes.push([name, theirs, mine]);
}
sizes.push(["**合計**", ...[1, 2].map((i) => sizes.reduce((sum, row) => sum + row[i], 0))]);

const reader = await loadReader(await model("chibi-yomi-int4.gguf"), { words: `${await model("words.tsv")}` });
const original = await loadVoice(await model("chibi-tts-int4.gguf"), { reader });
const models = fileURLToPath(new URL("models/", root));
const chibi = await KarikariTTS.load({ reader: "chibi", models });
const lexibit = await KarikariTTS.load({ reader: "lexibit", models });
const node = `Node.js ${process.versions.node.split(".")[0]}`;
const rows = [
  { name: `chibi-tts(本家 chibi-runtime ${upstream}、${node})`, reader: "chibi-yomi", speak: () => original.speak(text).audio.length },
  { name: `karikari-tts(${node})`, reader: "chibi-yomi", speak: async () => (await chibi.speak(text)).samples.length },
  { name: `karikari-tts(${node})`, reader: "LexiBit-Yomi Fast", speak: async () => (await lexibit.speak(text)).samples.length },
];
// 1回ずつ交代で測る。マシンの速さが途中で変わっても、どれかだけが損をしない
for (let i = 0; i < 6; i++) {
  for (const row of rows) {
    const start = performance.now();
    const seconds = await row.speak() / 24000;
    // 1回目は、JIT が温まるまでの分が混ざる
    if (i) (row.runs ??= []).push(seconds * 1e3 / (performance.now() - start));
  }
}
for (const row of rows) row.speed = row.runs.sort((a, b) => a - b)[row.runs.length >> 1];

for (const [name, id] of [["chibi-yomi", "chibi"], ["LexiBit-Yomi Fast", "lexibit"]]) {
  const out = execFileSync("cargo", ["run", "--release", "--locked", "--example", "bench", "models", replies, id],
    { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] });
  rows.push({ name: "karikari-tts(ネイティブ)", reader: name, speed: Number(out) });
}

const mb = (bytes) => `${(bytes / 1e6).toFixed(2)} MB`;
console.log(`## chibi-ttsとの比較

### ブラウザが読み込む容量

| | chibi-tts(本家 chibi-runtime ${upstream}) | karikari-tts | chibi-ttsとの比 |
|---|---:|---:|---:|
${sizes.map(([name, theirs, mine]) => `| ${name} | ${mb(theirs)} | ${mb(mine)} | ${(100 * mine / theirs).toFixed(0)}% |`).join("\n")}

どちらも既定の設定で、圧縮する前の容量です。読みのモデルは、chibi-ttsがchibi-yomi、karikari-ttsがLexiBit-Yomi Fastです。

### 速度

| | 読みのモデル | 速度(リアルタイム比) | chibi-ttsとの比 |
|---|---|---:|---:|
${rows.map((r) => `| ${r.name} | ${r.reader} | ${r.speed.toFixed(0)}倍 | ${(r.speed / rows[0].speed).toFixed(1)}倍 |`).join("\n")}

同じ文章(音声にして約${(original.speak(text).audio.length / 24000).toFixed(0)}秒)を、${cpus()[0].model.trim()} の1スレッドで合成した、5回の中央値です。本家が公開しているのはWebAssembly版だけなので、ネイティブ版どうしの比較ではありません。測定に使うマシンは毎回同じとは限らないため、ほかのリリースの値とは比べられません。`);
