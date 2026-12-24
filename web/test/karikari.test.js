// ../chibi-tts-rs/scripts/fetch-models.sh ../models で用意したモデルを使う。先に npm run build
// エンジンと読みの登録の細かい確認は、chibi-tts-rs/web/test にある
import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { KarikariTTS, Speech } from "karikari-runtime";

const models = fileURLToPath(new URL("../../models", import.meta.url));
const TEXT = "今日は朝から晴れているので、散歩に行きます。帰りにパンを買いました。";
const tts = await KarikariTTS.load({ models });
const samples = async (engine, text) => (await engine.speak(text)).samples;

test("同梱の声で、どちらの読みでも話す", async () => {
  assert(tts instanceof KarikariTTS);
  assert.deepEqual(tts.voices, ["yamato", "mio"]);
  for (const reader of ["lexibit", "chibi"]) {
    const speech = await (await KarikariTTS.load({ reader, models })).speak(TEXT);
    assert(speech instanceof Speech);
    assert(speech.duration > 4 && speech.duration < 8, `${speech.duration}秒`);
    const loudest = speech.samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    assert(loudest > 0.1 && loudest <= 1);
  }
});

test("届いたところから話す", async () => {
  let pieces = 0;
  for await (const speech of tts.stream([...TEXT])) {
    pieces++;
    assert(speech.duration > 0.3);
  }
  assert.equal(pieces, 3);
});

test("自分の名前を読める", async () => {
  const taught = await KarikariTTS.load({ models, words: { "karikari-tts": { reading: "カリカリティーティーエス", accent: 9 } } });
  assert.notDeepEqual(await samples(taught, "karikari-ttsです。"), await samples(tts, "karikari-ttsです。"));
  assert.deepEqual(await samples(taught, TEXT), await samples(tts, TEXT));
});

test("別の声のモデルに替えられる", async () => {
  const { readFile } = await import("node:fs/promises");
  const voiceModel = await readFile(new URL("../../voice/chibi-tts-mixed.gguf", import.meta.url));
  const large = await KarikariTTS.load({ models, voiceModel: new Uint8Array(voiceModel) });
  assert.notDeepEqual(await samples(large, TEXT), await samples(tts, TEXT));
});
