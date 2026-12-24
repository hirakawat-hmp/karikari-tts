import { ChibiTTS } from "../runtime/js/index.js";

export { Speech } from "../runtime/js/index.js";
export type { LoadOptions, Reading, SpeakOptions, StreamOptions } from "../runtime/js/index.js";

/** ChibiTTS と同じ使い方で、既定が違う。声は同梱の0.67 MB のモデル、読みのモデルは "lexibit" */
export class KarikariTTS extends ChibiTTS {}
