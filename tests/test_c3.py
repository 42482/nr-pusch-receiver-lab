"""CPU conformance tests for C3 model inputs and experiment interfaces."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys

import pytest
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import LinkConfig, OuterModelConfig, load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.slot_pair import probe_slot_pair, verify_paired_frames
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.registry import build_receiver, parse_receiver
from fm_receiver.sionna_adapter import verify_slot_override
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import build_training, train
from fm_receiver.training.verification import check_experiment_training
from scripts import profile_b1_latency
from scripts.train import main as train_main

from .test_b1_mu import EXPERIMENTS, ROOT, setup_b1


def tiny_toml(directory, *, mode="pilot-symbols", steps=1):
    configs = directory / "configs"
    configs.mkdir()
    text = (EXPERIMENTS / "b1_mu_u2r4.toml").read_text()
    text = (text.replace('../system/pusch_4prb_mcs9_u2r4.toml', 'system.toml')
            .replace('[receiver]', '[runtime]\ndevice = "cpu"\n\n[receiver]')
            .replace('[model.outer]', f'[model.outer]\ninput_features = "{mode}"')
            .replace('[64, 128]', '[8]').replace('d_model = 128', 'd_model = 8')
            .replace('num_layers = 2', 'num_layers = 1').replace('ffn_dim = 512', 'ffn_dim = 16')
            .replace('dropout = 0.0', 'dropout = 0.1')
            .replace('batch_size = 16', 'batch_size = 2').replace('microbatch = 4', 'microbatch = 1')
            .replace('validation_frames = 4096', 'validation_frames = 2').replace('eval_interval = 250', 'eval_interval = 1')
            .replace('steps = 40000', f'steps = {steps}'))
    (configs / "system.toml").write_bytes((ROOT / "configs/system/pusch_4prb_mcs9_u2r4.toml").read_bytes())
    path = configs / "train.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize("mode,channels", [("ls", 27), ("cdm-ls", 27), ("raw-ls", 27),
                                          ("pilot-symbols", 15), ("y-only", 11)])
@torch.no_grad()
def test_features(mode, channels, monkeypatch):
    experiment, options = setup_b1()
    config = replace(experiment.model.outer, input_features=mode)
    experiment = replace(experiment, model=replace(experiment.model, outer=config))
    model, _, network = build_training(experiment, "cpu", options)
    network.eval()
    adapter, outer = model.components.adapter, network.outer
    batch = model.generate(2, "awgn", 2.)
    obs = batch.observation
    obs.no = torch.tensor([.25, .75])
    y = obs.y[:, 0]
    p = batch.tx_grid[0, :, 0].masked_fill(adapter.type_grid[:, 0] != 1, 0)
    support = p.ne(0)
    parity = torch.arange(48) % 2
    assert torch.equal(support[:, 2], torch.stack((parity == 0, parity == 1)))
    assert support.sum((1, 2)).tolist() == [24, 24]
    torch.testing.assert_close(p[support].abs().square(), torch.full((48,), 2.))
    assert torch.equal(p, outer.pilot_grid)
    assert {"pilot_mask", "pilot_grid", "pilot_indices"}.isdisjoint(outer.state_dict())
    scale2 = y.abs().square().mean((1, 2, 3), keepdim=True)
    scale = scale2.sqrt()
    expected = [part for ant in range(4) for part in ((y / scale)[:, ant].real, (y / scale)[:, ant].imag)]
    h_hat = None
    if mode == "ls":
        h_hat, _ = network._pilot_ls(obs)
        side = h_hat[:, 0, :, :, 0] / scale[:, None]
    elif mode == "cdm-ls":
        estimator = model.components.receiver.channel_estimator
        no = obs.no[:, None, None]
        local, _ = estimator.estimate_at_pilot_locations(estimator._extract_pilots(obs.y), no)
        reference = y.new_zeros((2, 4, 2, 14, 48))
        for ue in range(2):
            reference[:, :, ue, adapter.type_grid[ue, 0] == 1] = local[:, 0, :, ue, 0]
        assert torch.equal(outer._cdm_ls(y, no), reference)
        assert reference[..., 0, :, :][..., ~support[0]].count_nonzero() == 0
        assert reference[..., 1, :, :][..., ~support[1]].count_nonzero() == 0
        side = reference / scale[:, None]
    elif mode == "raw-ls":
        raw = y.new_zeros((2, 4, 2, 14, 48))
        for ue in range(2):
            mask = support[ue]
            raw[:, :, ue, mask] = y[..., mask] * p[ue, mask].conj() / p[ue, mask].abs().square()
        side = raw / scale[:, None]
    if mode in ("ls", "cdm-ls", "raw-ls"):
        expected.extend(part for ant in range(4) for ue in range(2)
                        for part in (side[:, ant, ue].real, side[:, ant, ue].imag))
    elif mode == "pilot-symbols":
        expected.extend(part.expand(2, -1, -1) for ue in range(2) for part in (p[ue].real, p[ue].imag))
    expected.extend(mask.expand(2, -1, -1).float() for mask in support)
    expected.append((obs.no[:, None, None, None] / scale2).log10()[:, 0].expand(2, 14, 48))
    features = outer.v2_features(obs, h_hat)
    assert features.shape == (2, channels, 14, 48)
    torch.testing.assert_close(features, torch.stack(expected, dim=1), rtol=0, atol=0)

    if mode != "ls":
        def forbid_interpolation(*args):
            pytest.fail("Pilot interpolation was called")

        monkeypatch.setattr(network, "_pilot_ls", forbid_interpolation)
        llr, h, err = network.front_llr(obs)
        assert h is None and err is None
        assert llr.shape == (2, 2, 1248)
        if mode == "y-only":
            outer.pilot_grid.fill_(complex(float("nan"), 0))
            assert torch.equal(network.front_llr(obs)[0], llr)


def test_default_v2_identity_and_initialization():
    experiment, options = setup_b1()
    model, _, network = build_training(experiment, "cpu", options)
    assert network.outer.config.to_dict() == {
        "embed_channels": (64, 128), "kernel_size": 3, "d_model": 128, "num_layers": 2,
        "num_heads": 8, "ffn_dim": 512, "dropout": 0., "noise_feature": True, "chest_readout": False}
    assert model.components.adapter.layout_id == "a25ab52c09a0a8a4"
    state = network.outer.state_dict()
    assert hashlib.sha256("\n".join(state).encode()).hexdigest() == (
        "dbd616c9e6839f3d3c10bf800d93619987614d557663303cef53c2c9e11d4e6e")
    assert hashlib.sha256(b"".join(t.numpy().tobytes() for t in state.values())).hexdigest() == (
        "a86f66374aff5c23ab4b04d22e4983a21ac1c650e42e0abf870749f1b7a680bd")
    assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == (
        "78dc1463e1b2ba5e3e2240e5f18441885ca0e68b4586a903e7fa476c4bc5032e")
    with torch.inference_mode():
        llr, _, _ = network.eval().front_llr(model.generate(2, "awgn", 2.).observation)
    assert hashlib.sha256(llr.numpy().tobytes()).hexdigest() == (
        "e97b0a7a7e2a94c4bd5ee8bfb99c0af13f0a78f61335e04ad9ec9e508da207e1")


@pytest.mark.parametrize("mode,feedback,error", [("invalid", 0, "Unknown outer input_features"),
                                                ("y-only", 3, "no feedback_rounds")])
def test_input_mode_rejected_at_both_entry_points(tmp_path, mode, feedback, error):
    path = tiny_toml(tmp_path, mode=mode)
    text = path.read_text().replace('dropout = 0.1', 'dropout = 0.0')
    path.write_text(text.replace('[model.outer]', f'[model.outer]\nfeedback_rounds = {feedback}'))
    with pytest.raises(ValueError, match=error):
        load_experiment(path)
    experiment, _ = setup_b1()
    adapter = build_pusch(experiment.link, "cpu").adapter
    with pytest.raises(ValueError, match=error):
        OuterTransformer(adapter, OuterModelConfig(input_features=mode, feedback_rounds=feedback))


def test_nondefault_mode_rejects_v1(tmp_path):
    path = tiny_toml(tmp_path, mode="raw-ls")
    path.with_name("system.toml").write_bytes((ROOT / "configs/system/pusch_4prb_mcs9.toml").read_bytes())
    with pytest.raises(ValueError, match="input_features require layout_version=2"):
        load_experiment(path)
    with pytest.raises(ValueError, match="input_features require layout_version=2"):
        OuterTransformer(build_pusch(LinkConfig(), "cpu").adapter, OuterModelConfig(input_features="raw-ls"))


def test_existing_formal_b1_checkpoint():
    archive = os.environ.get("FM_RECEIVER_C3_MU_BASELINE")
    if not archive:
        pytest.skip("Set FM_RECEIVER_C3_MU_BASELINE to the frozen M5 run directory")
    experiment, _ = setup_b1()
    run = Path(archive) / "jobs/b1_train_u2r4_42/output"
    manifest = shards.read_json(run / "manifest.json")
    components = build_pusch(experiment.link, "cpu")
    receiver = build_receiver("b1", components, checkpoint=run / "last.pt",
                              checkpoint_sha256=manifest["last_checkpoint_sha256"])
    assert receiver.network.outer.layout_id == manifest["layout_id"]
    assert receiver.network.outer.config == experiment.model.outer


def run_from_toml(path, output, monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["train.py", "--experiment", str(path), "--stage", "outer", "--device", "cpu",
                                     "--seed", "42", "--output", str(output), *extra])
    assert train_main() == 0


def test_toml_training_extension_and_validation(tmp_path, monkeypatch):
    path = tiny_toml(tmp_path)
    run, extended, direct, diagnostic = (tmp_path / name for name in ("run", "extended", "direct", "diagnostic"))
    run_from_toml(path, run, monkeypatch)
    anchor = run / "last.pt"
    before = anchor.read_bytes()
    experiment, _ = load_experiment(path)
    options = TrainOptions.from_experiment(experiment, "outer", 42)
    expected = check_experiment_training(run, experiment, "outer", 42, 1)
    with pytest.raises(ValueError, match="increase in steps"):
        train(experiment, "cpu", options, tmp_path / "same", ROOT, extend_from=anchor)
    with pytest.raises(ValueError, match="new step limit in TOML"):
        train(experiment, "cpu", replace(options, steps=2, stage_overrides={"steps": 2}),
              tmp_path / "cli-override", ROOT, extend_from=anchor)

    original = path.read_text()
    longer = original.replace("\nsteps = 1\n", "\nsteps = 2\n")
    path.write_text(longer.replace("learning_rate = 1e-3", "learning_rate = 2e-3"))
    changed, _ = load_experiment(path)
    with pytest.raises(ValueError, match="identical experiment configuration"):
        train(changed, "cpu", TrainOptions.from_experiment(changed, "outer", 42),
              tmp_path / "invalid-config", ROOT, extend_from=anchor)

    path.write_text(longer.replace("patience = 161", "patience = 160"))
    changed, _ = load_experiment(path)
    with pytest.raises(ValueError, match="only increase patience"):
        train(changed, "cpu", TrainOptions.from_experiment(changed, "outer", 42),
              tmp_path / "decreased-patience", ROOT, extend_from=anchor)

    path.write_text(longer.replace("patience = 161", "patience = 321"))
    experiment, _ = load_experiment(path)
    options = TrainOptions.from_experiment(experiment, "outer", 42)
    with pytest.raises(ValueError, match="data/model signature"):
        train(experiment, "cpu", replace(options, seed=43), tmp_path / "wrong-seed", ROOT, extend_from=anchor)
    run_from_toml(path, extended, monkeypatch, "--extend-from", str(anchor))
    run_from_toml(path, direct, monkeypatch)
    assert anchor.read_bytes() == before
    result = check_experiment_training(extended, experiment, "outer", 42, 2)
    assert result["training_extension"]["start_step"] == 1
    assert result["training_extension"]["source_checkpoint_sha256"] == expected["last_checkpoint_sha256"]
    assert result["training_extension"]["steps"] == {"source": 1, "target": 2}
    assert result["training_extension"]["patience"] == {"source": 161, "target": 321}
    smoke_args = ("--extend-from", str(anchor), "--extension-smoke", "--steps", "2")
    run_from_toml(path, diagnostic, monkeypatch, *smoke_args)
    history = diagnostic / "history.jsonl"
    rows = history.read_text().splitlines(keepends=True)
    history.write_text("".join(rows[:-1]))
    run_from_toml(path, diagnostic, monkeypatch, *smoke_args, "--resume")
    assert len(history.read_text().splitlines()) == 2
    smoke = check_experiment_training(diagnostic, experiment, "outer", 42, 2, smoke=True)
    assert smoke["formal_training"] is False and smoke["training_extension"]["start_step"] == 1
    a, b = (torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
            for directory in (extended, direct))
    assert a["step"] == b["step"] == 2
    assert torch.equal(a["random_state"]["torch"], b["random_state"]["torch"])
    for name, tensor in b["outer"].items():
        assert torch.equal(a["outer"][name], tensor), name
    for parameter, state in b["optimizer"]["state"].items():
        for name, tensor in state.items():
            assert torch.equal(a["optimizer"]["state"][parameter][name], tensor), (parameter, name)

    manifest_path = extended / "manifest.json"
    manifest = shards.read_json(manifest_path)
    for diff, error in (({"label": "wrong"}, "requested label and step"),
                        ({"step": 1}, "requested label and step"),
                        ({"formal_training": False}, "completed formal training"),
                        ({"layout_id": "wrong"}, "signature or layout"),
                        ({"stage_config": {}}, "signature or layout"),
                        ({"model_config": {}}, "signature or layout"),
                        ({"last_checkpoint_sha256": "0" * 64}, "changed after it was verified")):
        shards.write_json(manifest_path, manifest | diff)
        with pytest.raises(ValueError, match=error):
            check_experiment_training(extended, experiment, "outer", 42, 2)


def test_slot_override_evaluation_and_latency(tmp_path):
    path = tiny_toml(tmp_path)
    experiment, config_files = load_experiment(path)
    run = tmp_path / "run"
    options = TrainOptions.from_experiment(experiment, "outer", 42)
    status = train(experiment, "cpu", options, run, ROOT, config_files=config_files)
    source = experiment.link
    target = replace(source, system=replace(source.system, slot_number=7)).validate()
    components = build_pusch(target, "cpu")
    checkpoint = run / "last.pt"
    with pytest.raises(ValueError, match="layout mismatch"):
        build_receiver("b1", components, checkpoint=checkpoint)
    testset, _, _ = load_testset(ROOT / "configs/testsets/b_u2r4_test.toml")
    testset = replace(testset, channels=("tdl-a",), snr_db=(2.,), frames_per_point=1, shard_frames=16)
    dataset = tmp_path / "dataset"
    make_testset(testset, target, dataset, "cpu", ROOT)
    digest = status["last_checkpoint_sha256"]
    spec = f"b1=b1:checkpoint={checkpoint},checkpoint_sha256={digest},pilot_override=true,pilot_source={path}"
    assert parse_receiver(spec).pilot_override
    with pytest.raises(ValueError, match="verified SHA256"):
        parse_receiver(spec.replace(f",checkpoint_sha256={digest}", ""))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        evaluate(dataset, [spec.replace(digest, "0" * 64)], tmp_path / "bad-hash", ROOT, device="cpu")
    output = tmp_path / "evaluation"
    evaluate(dataset, [spec], output, ROOT, device="cpu", per_frame=True)
    manifest = shards.read_json(output / "manifest.json")
    recorded = manifest["receivers"]["b1"]["pilot_override"]
    assert recorded == manifest["identity"]["checkpoint_provenance"]["b1"]["pilot_override"]
    assert recorded == {"source_layout_id": status["layout_id"], "target_layout_id": components.adapter.layout_id,
                        "overrides": {"slot_number": {"source": 0, "target": 7}}, "source_checkpoint_sha256": digest}

    wrong = replace(target, system=replace(target.system, n_rntis=(2, 1)))
    bad_dataset = tmp_path / "bad-dataset"
    make_testset(testset, wrong, bad_dataset, "cpu", ROOT)
    with pytest.raises(ValueError, match="identical v2 PUSCH structure"):
        evaluate(bad_dataset, [spec], tmp_path / "bad-layout", ROOT, device="cpu")

    model = E2EModel(source, "cpu", 42)
    receiver = build_receiver("b1", model.components, checkpoint=checkpoint)
    observation = model.generate(2, "awgn", 2.).observation
    result = profile_b1_latency.profile(receiver.network, observation, warmup=1, batches=2)
    assert result["input_features"] == "pilot-symbols" and result["precision"] == "fp32"
    for name in ("network", "frontend"):
        assert result[name]["median_ms"] > 0
        assert len(result[name]["samples_ms"]) == 2


def test_slot_pair_probe_and_failures():
    testset, source, _ = load_testset(ROOT / "configs/testsets/b_u2r4_test.toml")
    target = replace(source, system=replace(source.system, slot_number=7)).validate()
    kwargs = dict(device="cpu", channel="tdl-a", snr_db=2., offset=1, frames=2)
    result = probe_slot_pair(testset, source, target, **kwargs)
    assert result["source_layout_id"] != result["target_layout_id"]
    assert result["pilot_support_equal"] and result["pilot_values_differ"]
    assert result["point_seed"] == 99000016 and result["first_frame_id"] == 32769
    assert result["exact_matches"] == ["frame_ids", "tb_bits", "mapper_bits", "h_true", "noise_variance",
                                      "pre_addition_noise", "data_re_y"]
    with pytest.raises(ValueError, match="existing testset coordinates"):
        probe_slot_pair(testset, source, target, **(kwargs | {"frames": 2048}))
    a, b = (E2EModel(link, "cpu", 42) for link in (source, target))
    adapter, target_adapter = a.components.adapter, b.components.adapter
    with pytest.raises(ValueError, match="different slot"):
        verify_slot_override(source, adapter, source, adapter)
    bad_support = target_adapter.pilot_mask.clone()
    target_adapter.pilot_mask[0, 2, 0] = False
    with pytest.raises(ValueError, match="identical v2 PUSCH structure"):
        verify_slot_override(source, adapter, target, target_adapter)
    target_adapter.pilot_mask = bad_support
    x, y = (model.generate(1, "tdl-a", 2., capture_noise=True) for model in (a, b))
    mask = adapter.data_mask.any(0)
    with pytest.raises(ValueError, match="pre_addition_noise"):
        verify_paired_frames(x, replace(y, noise=y.noise + 1), mask)
    with pytest.raises(ValueError, match="data_re_y"):
        verify_paired_frames(x, replace(y, observation=replace(y.observation, y=y.observation.y + 1)), mask)
