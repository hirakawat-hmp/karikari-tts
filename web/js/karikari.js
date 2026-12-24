// chibi-tts-rs のブラウザと Node.js 用のクラスに、同梱の声を持たせる。runtime/ は scripts/build.sh が作る
export const karikari = (ChibiTTS) => class KarikariTTS extends ChibiTTS {
  static bundledVoice = new URL("../voice/chibi-tts-5layer-ternary.gguf", import.meta.url);
  static defaultReader = "lexibit";
};
