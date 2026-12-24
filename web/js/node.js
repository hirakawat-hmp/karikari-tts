import { ChibiTTS } from "../runtime/js/node.js";
import { karikari } from "./karikari.js";

export { Speech } from "../runtime/js/node.js";
export const KarikariTTS = karikari(ChibiTTS);
