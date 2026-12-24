use chibi_tts_rs::cli::{Program, Voice, main as run};

fn main() {
    run(&Program { name: "karikari-tts", voice: Voice::Bytes(karikari_tts::VOICE), reader: "lexibit" });
}
