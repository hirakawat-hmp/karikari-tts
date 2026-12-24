"""小さいモデルと合成した入力で確かめる。録音もネットワークも要らない。"""
import json

import numpy as np
import pytest
import torch
from chibi_tts import infer
from chibi_tts.config import Config, save
from chibi_tts.model import ChibiTTS

import distill
import export
import finetune
import looped

IDENTITY = {"name": "test", "version": "1", "license": "Apache-2.0", "source": {"commit": "test"}, "data": [{"name": "none"}]}


def small():
    torch.manual_seed(0)
    c = Config(voices=("a", "b"), channels=32, heads=2, feedforward=64, kernel=3, predictor_channels=16, cep_causal=12, cep_anti=4,
               noise_cep=8, max_frames=400)
    model = ChibiTTS(c).eval()
    torch.nn.init.normal_(model.vocoder.harmonic.weight, std=0.02)
    return model


def batch():
    rows = [{"tokens": [1, 18, 8, 20, 9, 5, 2], "stress": [0, 1, 1, 2, 2, 0, 0]}, {"tokens": [1, 8, 2], "stress": [0, 1, 0]}]
    return distill.collate(rows, [0, 1])


def shared_parameters(model, plan, scope):
    model.load_state_dict(looped.start(model.state_dict(), plan))
    return looped.tie(model, plan, scope)


@pytest.mark.parametrize("scope", looped.SCOPES)
@pytest.mark.parametrize("plan", looped.PLANS)
def test_shared_weights_stay_shared_while_training_and_untied_copies_sound_the_same(plan, scope):
    model = shared_parameters(small(), plan, scope)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    distill.forward(model, batch())["acoustic"].square().mean().backward()
    optimizer.step()
    for stack, members in looped.groups(plan):
        blocks = getattr(model, stack).blocks
        for i in members:
            assert torch.equal(blocks[i].expand.weight, blocks[members[0]].expand.weight)
            assert (blocks[i].norm1.weight is blocks[members[0]].norm1.weight) == (scope == "block" or i == members[0])
    plain = ChibiTTS(model.config).eval()
    plain.load_state_dict(looped.untied(model))
    with torch.no_grad():
        assert torch.equal(distill.forward(plain, batch())["acoustic"], distill.forward(model, batch())["acoustic"])


def test_the_plans_run_as_many_blocks_and_hold_the_expected_number_of_matrices():
    for plan, unique in (("full", 11), ("loop7", 7), ("loop5", 5), ("loop5-cycle", 5), ("loop3", 3)):
        model = shared_parameters(small(), plan, "matrices")
        assert [len(getattr(model, s).blocks) for s in looped.STACKS] == [4, 2, 5]
        assert len({id(p) for n, p in model.named_parameters() if n.endswith(looped.MATRICES)}) == 4 * unique


def test_a_model_is_at_no_distance_from_itself_and_envelopes_measure_the_log_spectrum():
    model, b = small(), batch()
    out = distill.forward(model, b)
    _, terms = distill.losses(out, out)
    assert float(terms["layers"]) == 0 and float(terms["pitch"]) == 0 and float(terms["harmonic"]) < 2e-3
    # 雑音側: ケプストラムの差の大きさが、実際の対数振幅の差の二乗平均と合う。
    from chibi_tts.model import cepstrum_response
    c, v = model.config, model.vocoder
    x = torch.randn(1, 2, c.channels)
    v.noise.weight.data.normal_(std=0.05)
    n = v.noise(x)[..., :c.noise_cep] * v.noise_lifter
    n[..., 0] += v.noise(x)[..., c.noise_cep]
    logs = cepstrum_response(n, None, c.noise_fft).abs().log()
    full = torch.cat((logs, logs[..., 1:-1].flip(-1)), -1)
    e = distill.envelopes(v, x)[1]
    steps = c.hop // c.noise_hop
    ours = torch.cat((e[..., :1] * steps ** 0.5, e[..., steps:]), -1)
    assert torch.allclose((ours[:, 0] - ours[:, 1]).square().sum(), (full[:, 0] - full[:, 1]).square().mean(), rtol=1e-3)


def test_the_harmonic_envelope_measures_both_the_level_and_the_phase():
    from chibi_tts.model import cepstrum_response
    model = small()
    c, v = model.config, model.vocoder
    x = torch.randn(1, 2, c.channels)
    h = v.harmonic(x)
    causal, anti = h[..., :c.cep_causal] * v.causal_lifter, h[..., c.cep_causal:c.cep_causal + c.cep_anti] * v.anti_lifter
    causal[..., 0] += h[..., c.cep_causal + c.cep_anti]
    ratio = cepstrum_response(causal[:, 0], anti[:, 0], c.synth_fft) / cepstrum_response(causal[:, 1], anti[:, 1], c.synth_fft)
    error = ratio.log().abs().square()[0]       # 差が小さいので、位相は折り返さない
    full = torch.cat((error, error[1:-1].flip(-1)))
    e = distill.envelopes(v, x)[0]
    steps = c.hop // c.synth_hop
    ours = torch.cat((e[..., :1] * steps ** 0.5, e[..., steps:]), -1)
    assert torch.allclose((ours[:, 0] - ours[:, 1]).square().sum(), full.mean(), rtol=1e-3)


def test_match_chooses_which_blocks_are_brought_closer():
    model, b = small(), batch()
    student, pairs = looped.shallow(model, "shallow5")
    teacher, out = distill.forward(model, b), distill.forward(student.eval(), b)
    every, last, none = (distill.losses(out, teacher, pairs, match)[1] for match in ("all", "last", "none"))
    assert "layers" not in none and every["harmonic"] == last["harmonic"] == none["harmonic"]
    # 各段の最後だけを見る last は、途中の層の出力を変えても変わらない。
    out["traces"]["encoder", 0] = out["traces"]["encoder", 0] + 1
    assert distill.losses(out, teacher, pairs, "last")[1]["layers"] == last["layers"]
    assert distill.losses(out, teacher, pairs, "all")[1]["layers"] > every["layers"]


@pytest.mark.parametrize("plan", ("loop5", "shallow5"))
def test_distillation_brings_the_student_closer_and_writes_a_normal_checkpoint(tmp_path, plan, capsys):
    save(tmp_path / "teacher", small(), IDENTITY, 1)
    rows = [{"id": str(i), "split": "train", "tokens": [1, 18 + i, 8, 20, 9, 5, 2], "stress": [0, 1, 1, 2, 2, 0, 0]} for i in range(6)]
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    distill.main(["--teacher", str(tmp_path / "teacher"), "--ids", str(tmp_path / "ids.jsonl"), "--output", str(tmp_path / "student"),
                  "--plan", plan, "--steps", "150", "--tokens", "32", "--device", "cpu"])
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines() if "layers" in line]
    assert records[-1]["layers"] < records[0]["layers"]
    student = infer.load(tmp_path / "student")
    assert student.config.encoder_layers == (4 if plan == "loop5" else 2)


def test_a_stopped_run_continues_to_the_same_weights(tmp_path):
    save(tmp_path / "teacher", small(), IDENTITY, 1)
    row = {"id": "0", "split": "train", "tokens": [1, 18, 8, 20, 9, 5, 2], "stress": [0, 1, 1, 2, 2, 0, 0]}
    (tmp_path / "ids.jsonl").write_text(json.dumps(row) + "\n")

    def run(name):
        distill.main(["--teacher", str(tmp_path / "teacher"), "--ids", str(tmp_path / "ids.jsonl"), "--output", str(tmp_path / name),
                      "--steps", "9", "--save-every", "4", "--device", "cpu"])
        return infer.load(tmp_path / name).state_dict()
    whole = run("run")
    assert torch.load(tmp_path / "run" / "state.pt", weights_only=True)["step"] == 8
    again = run("run")      # 8ステップ目の状態から、残りの1ステップをやり直す
    assert all(torch.equal(whole[k], again[k]) for k in whole)


def test_finetuning_keeps_the_weights_shared():
    config = small().config
    system = finetune.looped_system({"plan": "loop5", "scope": "matrices"})(config)
    twin = finetune.looped_system({"plan": "loop5", "scope": "matrices"})(config)
    twin.load_state_dict(system.state_dict())
    blocks = twin.model.acoustic_stack.blocks
    assert blocks[0].expand.weight is blocks[2].expand.weight and blocks[0].expand.weight is not blocks[3].expand.weight
    assert len(list(system.parameters())) == len({id(p) for p in system.parameters()})


def test_ternary_weights_train_and_are_saved_with_three_values_per_row(tmp_path):
    save(tmp_path / "teacher", small(), IDENTITY, 1)
    row = {"id": "0", "split": "train", "tokens": [1, 18, 8, 20, 9, 5, 2], "stress": [0, 1, 1, 2, 2, 0, 0]}
    (tmp_path / "ids.jsonl").write_text(json.dumps(row) + "\n")
    common = ["--teacher", str(tmp_path / "teacher"), "--ids", str(tmp_path / "ids.jsonl"), "--plan", "shallow5", "--steps", "5", "--device", "cpu"]
    distill.main([*common, "--output", str(tmp_path / "base")])
    distill.main([*common, "--output", str(tmp_path / "ternary"), "--init", str(tmp_path / "base"), "--weights", "ternary"])
    weights = infer.load(tmp_path / "ternary").state_dict()
    w = weights["acoustic_stack.blocks.0.expand.weight"]
    assert all(len(r.abs().unique()) <= 2 for r in w)
    assert torch.allclose(looped.ternary(w), w)
    start = infer.load(tmp_path / "base").state_dict()["acoustic_stack.blocks.0.expand.weight"]
    assert not torch.equal(looped.ternary(start), w)


def test_a_narrower_student_keeps_the_teacher_channels_and_can_be_resumed(tmp_path):
    model = small()
    same, keep = looped.narrow(model, 1.0)
    assert len(keep) == 32
    with torch.no_grad():
        assert torch.allclose(distill.forward(same.eval(), batch())["acoustic"], distill.forward(model, batch())["acoustic"], atol=1e-5)
    save(tmp_path / "teacher", model, IDENTITY, 1)
    row = {"id": "0", "split": "train", "tokens": [1, 18, 8, 20, 9, 5, 2], "stress": [0, 1, 1, 2, 2, 0, 0]}
    (tmp_path / "ids.jsonl").write_text(json.dumps(row) + "\n")

    def run():
        distill.main(["--teacher", str(tmp_path / "teacher"), "--ids", str(tmp_path / "ids.jsonl"), "--output", str(tmp_path / "narrow"),
                      "--plan", "shallow5", "--width", "0.75", "--steps", "9", "--save-every", "4", "--device", "cpu"])
        return infer.load(tmp_path / "narrow")
    whole, again = run(), run()
    assert whole.config.channels == 24 and whole.config.feedforward == 48
    assert all(torch.equal(v, again.state_dict()[k]) for k, v in whole.state_dict().items())


def test_an_exported_ternary_row_is_its_scale_and_five_digits_a_byte():
    w = looped.ternary(torch.randn(3, 64)).numpy()
    raw = np.frombuffer(export.three_values(w), "u1").reshape(3, 2 + 13)
    a = raw[:, :2].copy().view("<f2").astype("f4")
    digits = (raw[:, 2:, None] // [1, 3, 9, 27, 81] % 3).reshape(3, -1)[:, :64]
    assert np.allclose((digits - 1.0) * a, w, rtol=1e-3)
    with pytest.raises(ValueError):
        export.three_values(np.array([[0.5, 1.0]], "f4"))
