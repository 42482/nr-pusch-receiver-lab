#!/usr/bin/env python3
"""Analyze C8 on the certified paired frames and apply the predeclared decisions."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

from fm_receiver.data import shards
from fm_receiver.jobs.graph import output_path as job_output
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as c4_analysis, analyze_c6 as c6_analysis, analyze_c7 as shared  # noqa: E402
from scripts import c2_analysis_common as common, c4_common as c4, c8_common as c8  # noqa: E402
from scripts.analyze_c3 import _ci, _curves, _estimates, _training_tables  # noqa: E402
from scripts.analyze_c5 import evaluation_digests, metric_context  # noqa: E402
from scripts.analyze_c6 import A_WINDOW, A_X10, COST_METRICS, C_X10, HIGH_WINDOWS, REPLICATES, TOLERANCE  # noqa: E402
from scripts.check_c8_gate_failure import read_qualification  # noqa: E402
from scripts.verify_c8_inputs import read_frozen_evaluations  # noqa: E402

BOOTSTRAP_SEED = 20261210
ROLE_METRICS = {"b": (A_X10, A_WINDOW), "pilot7": (A_X10, A_WINDOW), "c2": COST_METRICS}
FINAL_COLUMNS = {arm: c8.logical_names(arm)[-1] for arm in ("j1", "j2")}
CLASSIFIED = {("P1", "b/pilot7"), ("P3", "c2"), ("P5", "c2"), ("P5", "b")}
DEGRADATION = {"degradation", "strong degradation"}
RECOMMENDED_CONFIGS = {"B1-MU": "configs/experiments/c7/h0.toml",
                       "B1-mob": "configs/experiments/c8/j1.toml",
                       "B1-turbo": "configs/experiments/c8/j2.toml"}

read_candidate = partial(c6_analysis.read_candidate, study=c8, column_error=shared.CandidateColumnError)


def comparisons():
    for candidate, control in c8.ORIGINAL.items():
        shift = ((1, "pilot7", candidate), (-1, "b", candidate))
        control_shift = ((-1, "pilot7", control), (1, "b", control))
        for metric in (A_X10, A_WINDOW):
            yield shared.Comparison("P1", "b/pilot7", metric, shift, f"{candidate}@7", f"{candidate}@0")
        yield shared.Comparison("P2", "b/pilot7", A_X10, shift + control_shift,
                                f"{candidate}@7 − {candidate}@0", f"{control}@7 − {control}@0")
        yield shared.Comparison("P4", "b/pilot7", A_X10, ((1, "pilot7", candidate), (-1, "b", control)),
                                f"{candidate}@7", f"{control}@0")
        masked = c8.MASKED[candidate]
        for metric in COST_METRICS:
            yield shared.Comparison("P3", "c2", metric, ((1, "c2", candidate), (-1, "c2", control)),
                                    candidate, control)
            yield shared.Comparison("P5", "c2", metric, ((1, "c2", candidate), (-1, "c2", masked)),
                                    candidate, masked)
        yield shared.Comparison("P5", "b", A_X10, ((1, "b", candidate), (-1, "b", masked)), candidate, masked)
    for number, a, b in (("D1", "j2@3", "j2@1"), ("D2", "j2@3", "j1"), ("D3", "j1", "h0")):
        for metric in COST_METRICS:
            yield shared.Comparison(number, "c2", metric, ((1, "c2", a), (-1, "c2", b)), a, b)


COMPARISONS = tuple(comparisons())


def assemble_curves(seed, frozen, candidates, coverage):
    curves = {}
    for role, points in coverage.items():
        selected = {}
        for arm, (source, name) in c8.CURVE_SOURCES[role].items():
            c4_analysis.selected_arm(selected, frozen[source], name, (seed, arm), points)
        for arm, run in candidates[role].items():
            for name in c8.logical_names(arm):
                c4_analysis.selected_arm(selected, run, name, (seed, name), points)
        curves[role] = _curves(selected)
    return curves


def load_curves(inputs, failed, *, smoke):
    bindings = {seed: c8.read_binding(inputs[c8.binding_name(seed)], seed) for seed in c8.SEEDS}
    c8.read_feature_check(inputs[c8.FEATURE_JOB], bindings.values())
    datasets = c8.datasets()
    data = {role: (shards.read_manifest(path), shards.sha256(path / "manifest.json"))
            for role, path in datasets.items()}
    if any(data[role][1] != c8.dataset_digest(binding, role)
           for binding in bindings.values() for role in c8.ROLES):
        raise ValueError("C8 frozen dataset digest differs")
    pairing = shards.read_json(c4.archive(*c8.PAIRING_JOB) / "manifest.json")
    if c4.verify_pairing(pairing, data["b"], data["pilot7"], legacy=True) != "exact":
        raise ValueError("C8 requires certified pairing before sharing draws across slots")
    if data["c2"][1] in {data["b"][1], data["pilot7"][1]}:
        raise ValueError("C8 requires a separate C2 draw")

    coverage = {role: dict.fromkeys(c8.SMOKE_POINTS[role] if smoke else c8.formal_points(role, metadata),
                                    c8.SMOKE_FRAMES if smoke else metadata["testset"]["frames_per_point"])
                for role, (metadata, _) in data.items()}
    prefixes = ({role: c4_analysis.input_prefixes(path, data[role][0], coverage[role], frames=c8.SMOKE_FRAMES)
                 for role, path in datasets.items()} if smoke else {})
    curves, training, train_paths = {}, {}, {}
    for seed, binding in bindings.items():
        frozen = read_frozen_evaluations(seed, data, weights=binding["weights"])
        candidates = {role: {} for role in c8.ROLES}
        for arm in c8.ARMS:
            key = arm, seed
            if key in failed:
                continue
            train_paths[key] = inputs[c8.training_name(arm, seed)]
            checked = c8.read_training(train_paths[key], arm, seed, smoke=smoke)
            record, weight, _ = checked
            if record["layout_id"] != data["b"][0]["layout_id"]:
                raise ValueError("C8 training checkpoint has the wrong source layout")
            training[key] = record
            if smoke:
                check_smoke_chain(inputs, arm, seed, record, weight)
            for role in c8.ROLES:
                run = read_candidate(inputs[c8.evaluation_name(arm, seed, role)], data[role], binding,
                                     checked, arm, seed, role, smoke=smoke)
                reference = c8.REFERENCES[role]
                # C8's binding already checked the frozen masked arms against this reference.
                source = c8.FROZEN_REFERENCES[role][0]
                c4_analysis.verify_invariant(frozen[source], run, reference=reference, arm=reference,
                                             prefix_digests=prefixes.get(role))
                if weight is not None:
                    candidates[role][arm] = run
        curves[seed] = assemble_curves(seed, frozen, candidates, coverage)

    rows, history = _training_tables(train_paths, training, history_metrics=("loss",))
    for row in rows:
        record = training[row["arm"], row["seed"]]
        row.update(status="unstable" if row["unstable"] else "completed", formal_training=record["formal_training"],
                   checkpoint_sha256=record["last_checkpoint_sha256"],
                   has_weights=record["last_checkpoint_sha256"] is not None)
    rows.extend({"arm": arm, "seed": seed, "status": "gate_failed", "instability": "overfit_failed",
                 "has_weights": False} for arm, seed in failed)
    return curves, sorted(rows, key=lambda row: (row["arm"], row["seed"])), history


def check_smoke_chain(inputs, arm, seed, record, weight):
    gate = inputs[c8.training_name(arm, seed, "gate")]
    train = inputs[c8.training_name(arm, seed, "train")]
    gate_record = shards.read_json(gate / "manifest.json")
    if ((gate_record["label"], gate_record["seed"], gate_record["diagnostic"], gate_record["formal_training"],
         gate_record["options"]["overfit"]) != (record["label"], seed, True, False, True)
            or gate_record["status"] not in ("completed", "overfit_failed")
            or gate_record["overfit_passed"] is not (gate_record["status"] == "completed")):
        raise ValueError(f"Invalid C8 smoke gate artifact for {arm}, seed {seed}")
    shards.verify_file(train, "manifest.json", record["training_manifest_sha256"])
    if weight is not None:
        shards.verify_file(train, "last.pt", weight["sha256"])


def family_decision(adoption, *, speed, tdl_c, rounds, p5):
    missing = [name for name, passed in (("高速保持", speed), ("TDL-C 保持", tdl_c),
                                          ("三轮较首轮有收益", rounds)) if passed is False]
    if not DEGRADATION.intersection(p5):
        if adoption == "no-cost replacement":
            return ("B" if missing else "A"), missing
        if adoption in ("slot invariant with cost", "slot invariant, cost undetermined"):
            return "C", missing
    return "D", missing


def unified_input(families):
    approved = {arm: families[arm]["decision"] == "A" for arm in FINAL_COLUMNS}
    if all(approved.values()):
        return {"status": "统一输入成立", "recommended_configs": RECOMMENDED_CONFIGS}
    return {"status": "统一输入待定", "individual_candidates": [arm for arm, ok in approved.items() if ok]}


def formal_decisions(tables, contrasts, training_rows):
    labels = {}
    for comparison in COMPARISONS:
        number, role, definition = comparison.key
        if definition != A_X10 or (number, role) not in CLASSIFIED:
            continue
        rows = contrasts[(*comparison.key, comparison.a)]
        window = contrasts["P1", role, A_WINDOW, comparison.a] if number == "P1" else None
        label, reason = c4_analysis.classify(rows, tolerance=TOLERANCE, window=window)
        tables["classifications"].append({"effect": number, "role": role, "a": comparison.a, "b": comparison.b,
                                          "classification": label, "reason": reason})
        labels[number, role, comparison.a] = label

    statuses = {(row["arm"], row["seed"]): row["status"] for row in training_rows}
    families = {}
    for arm, candidate in FINAL_COLUMNS.items():
        slot_class = labels["P1", "b/pilot7", f"{candidate}@7"]
        adoption = c6_analysis.adoption({seed: statuses[arm, seed] for seed in c8.SEEDS}, slot_class,
                                       contrasts["P3", "c2", A_X10, candidate],
                                       contrasts["P4", "b/pilot7", A_X10, f"{candidate}@7"])
        speed = all(c6_analysis.upper_ok(contrasts["P3", "c2", metric, candidate],
                                        c6_analysis.HIGH_SPEED_MARGIN, points=9) for metric in HIGH_WINDOWS)
        c_costs = contrasts["P3", "c2", C_X10, candidate]
        tdl_c = c6_analysis.upper_ok(c_costs, TOLERANCE)
        c_crossings = {row["seed"]: row for row in tables["x10"]
                       if row["role"] == "c2" and row["channel"] == "tdl-c300" and row["receiver"] == candidate}
        rounds = None
        if c8.receiver_kind(arm) == "b1-turbo":
            gains = contrasts["D1", "c2", A_X10, candidate]
            rounds = set(gains) == set(c8.SEEDS) and all(
                row["ci_hi"] is not None and row["ci_hi"] < 0 for row in gains.values())
        p5 = labels["P5", "c2", candidate], labels["P5", "b", candidate]
        decision, missing = family_decision(adoption, speed=speed, tdl_c=tdl_c, rounds=rounds, p5=p5)
        families[arm] = {
            "decision": decision, "adoption": adoption, "slot_classification": slot_class,
            "high_speed_retained": speed, "tdl_c_retained": tdl_c,
            "tdl_c_retention_reasons": shared.retention_reasons(c_costs),
            "tdl_c_seed_stable": shared.tdl_c_seed_stable(c_crossings), "three_rounds_gain": rounds,
            "unmet_labels": missing, "p5_c2": p5[0], "p5_b": p5[1],
            "p5_mechanism": {
                ("improvement", "improvement"): "置零条件下，raw-LS 在两套 TDL-A 数据上优于插值 LS",
                ("observationally equivalent", "observationally equivalent"): "置零条件下，两种输入无可分辨差别",
            }.get(p5, "未定"),
        }
    return {"families": families, "unified_input": unified_input(families)}


def summarize(curves, training_rows, *, smoke=False, replicates=REPLICATES):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    tables = {name: [] for name in ("x10", "window_bler", "differences", "classifications")}
    tables["training"] = training_rows
    if smoke:
        tables["diagnostic_bler"] = []
    training = {(row["arm"], row["seed"]): row for row in training_rows}
    contrasts = {}
    for seed in c8.SEEDS:
        groups = curves[seed]
        draws = c6_analysis.sample_roles(groups, rng=rng, replicates=replicates)
        available = {name for name, arm in c8.CANDIDATES.items() if training[arm, seed]["has_weights"]}
        estimates = {}
        for role, definitions in ROLE_METRICS.items():
            curve = groups[role]
            names = (*c8.CANDIDATES, *c8.CURVE_SOURCES[role])
            if set(curve.arms(seed)) != available | c8.CURVE_SOURCES[role].keys():
                raise shared.CandidateColumnError(f"Missing or unexpected C8 curve column for {role}, seed {seed}")
            for definition in definitions:
                count, complete = shared.metric_points(curve, definition)
                if not smoke and (not complete or (definition[1] == "x10" and count != 33)):
                    raise ValueError(f"Formal C8 grid is incomplete for {role}, {definition}")
                values = _estimates(curve, draws[role], seed, None, *definition)[0] if complete else {}
                estimates[role, definition] = values, count
                for name in names:
                    row = {"seed": seed, "role": role, "slot": c8.SLOTS[role], "receiver": name}
                    if name in values:
                        value, kind, bounds, samples = values[name]
                        row.update(value=value, kind=kind, lo=float(bounds[0]), hi=float(bounds[1]), **_ci(samples))
                    else:
                        row.update(value=None, kind="unavailable", lo=None, hi=None, ci_lo=None, ci_hi=None)
                    tables[definition[1]].append(row | metric_context(definition, count))
            if smoke:
                for point, counts in curve.errors.items():
                    for index, (_, name) in enumerate(curve.keys):
                        tables["diagnostic_bler"].append({"seed": seed, "role": role, "receiver": name,
                            "channel": point[0], "snr_db": point[1], "bler": float(counts[index].mean())})
        for comparison in COMPARISONS:
            present = all(name in groups[role].arms(seed) for _, role, name in comparison.terms)
            row = shared.difference(estimates, seed, comparison, operands_present=present, smoke=smoke, label="C8")
            tables["differences"].append(row)
            contrasts.setdefault((*comparison.key, comparison.a), {})[seed] = row
    return tables, None if smoke else formal_decisions(tables, contrasts, training_rows)


def smoke_acceptance(training_rows):
    if {(row["arm"], row["seed"]) for row in training_rows} != set(c8.TRAININGS):
        raise ValueError("C8 smoke requires all four training chains")
    return shared.smoke_acceptance(training_rows)


def report_lines(tables, decision, *, smoke):
    lines = [
        "# C8 MCS 9 raw-LS 与导频 IQ 置零", "",
        "范围为两 UE、四根接收天线、MCS 9 和既定训练分布。slot 7 的证据来自 TDL-A。"
        "TDL-C 和高速保持的证据来自 slot 0。",
        "同一 SNR 点内整帧配对重抽样。两个种子分别给出区间，C2 使用独立测试集。",
        "D3 描述两套既定训练配置的差值。J1 和 H0 的训练信道、验证间隔和 patience 均有差异。", "",
    ]
    if smoke:
        lines.extend([f"冒烟验收状态为 `{smoke_acceptance(tables['training'])}`。",
                      "点集不足的指标留空。单点 BLER 见 [diagnostic_bler.csv](diagnostic_bler.csv)。", ""])
    else:
        unified = decision["unified_input"]
        lines.extend([f"**{unified['status']}**。", ""])
        for family, config in unified.get("recommended_configs", {}).items():
            lines.append(f"- {family} 推荐后续实验配置 `{config}`。")
        if "individual_candidates" in unified:
            candidates = "、".join(arm.upper() for arm in unified["individual_candidates"])
            if candidates:
                lines.append(f"{candidates} 可作为各自家族的推荐候选，提交决定。")
            lines.append("结合逐家族决定及 P3、P5 的估计和区间，提交采用决定。")
        names = {"A": "采用", "B": "无代价，标签未满足", "C": "相对 G 的候选", "D": "不采用，排查"}
        for arm, family in decision["families"].items():
            code = family["decision"]
            lines.extend(["", f"## {arm.upper()} · {code} {names[code]}", "",
                          f"采用状态为**{shared.ADOPTION[family['adoption']]}**。P5 结论为{family['p5_mechanism']}。",
                          "TDL-C 种子稳定。" if family["tdl_c_seed_stable"] else "TDL-C 种子稳定性未确立。"])
            labels = family["unmet_labels"]
            if labels:
                lines.append(f"未满足的标签为{'、'.join(labels)}。")
            for seed, reasons in family["tdl_c_retention_reasons"].items():
                lines.append(f"种子 {seed} 的 TDL-C 保持未证实（{'、'.join(reasons)}）。")
            lines.extend(["", "| 比较 | 角色 | 种子 | 场景 | 指标 | 点差 | 95% 区间 |",
                          "| --- | --- | --- | --- | --- | --- | --- |"])
            for row in tables["differences"]:
                if row["a"] != FINAL_COLUMNS[arm] or row["effect"] not in ("P3", "P5"):
                    continue
                point = "留空" if row["delta"] is None else f"{row['delta']:.4g}"
                interval = common.show_interval(row["ci_lo"], row["ci_hi"])
                lines.append(f"| {row['effect']} | {row['role']} | {row['seed']} | {row['channel']} | "
                             f"{row['metric']} | {point} | {interval} |")
        lines.extend(["", "| 比较 | 角色 | 分子臂 | 分类 |", "| --- | --- | --- | --- |"])
        for row in tables["classifications"]:
            lines.append(f"| {row['effect']} | {row['role']} | {row['a']} | "
                         f"{shared.CLASSIFICATIONS[row['classification']]} |")
    lines.extend(["", "| 臂 | 种子 | 训练状态 | 步数 |", "| --- | --- | --- | --- |"])
    for row in tables["training"]:
        lines.append(f"| {row['arm'].upper()} | {row['seed']} | {row['status']} | {row.get('step', '')} |")
    return [*lines, "", "各轮的点差、截尾界及区间形状见 [differences.csv](differences.csv)。"
            "x10 差以 dB 表示，窗口 BLER 差以比例表示。"]


def analyze(main_run, output, *, smoke=False, qualification=None):
    if smoke and qualification is not None:
        raise ValueError("C8 gate fallback requires a formal run")
    main_run = main_run.resolve()
    failed = [] if qualification is None else read_qualification(main_run, qualification)
    paths = c8.analysis_inputs(main_run, failed)
    reports = c8.report_inputs(main_run, failed)
    extras = (main_run,) if qualification is not None else ()
    if smoke:
        state = shards.read_json(main_run / "state.json")
        if (state["smoke"] is not True or state["formal"] is not False
                or any(state["jobs"][c8.training_name(arm, seed, stage)]["status"] != "completed"
                       for arm, seed in c8.TRAININGS for stage in ("gate", "train", "check"))):
            raise ValueError("C8 smoke requires completed diagnostic gate, training and check tasks")
        paths |= {name: job_output(main_run, name) for arm, seed in c8.TRAININGS
                  for name in (c8.training_name(arm, seed, "gate"), c8.training_name(arm, seed, "train"))}

    output = output_path(output, *paths.values(), *reports, *c8.datasets().values(), *extras)
    digests = {name: shards.sha256(path / "manifest.json") for name, path in paths.items()}
    report_digests = evaluation_digests(reports)
    curves, training_rows, history = load_curves(paths, failed, smoke=smoke)
    tables, decision = summarize(curves, training_rows, smoke=smoke)
    tables["training_history"] = history
    if (any(shards.sha256(path / "manifest.json") != digests[name] for name, path in paths.items())
            or evaluation_digests(reports) != report_digests):
        raise ValueError("C8 inputs changed during analysis")
    manifest = {"status": "completed", "kind": "c8_analysis", "topology": c8.TOPOLOGY,
                "smoke": smoke, "diagnostic": smoke, "formal": not smoke, "pairing": "exact",
                "paired_roles": ["b", "pilot7"], "independent_role": "c2",
                "bootstrap_seed": BOOTSTRAP_SEED, "replicates": REPLICATES, "failed_gates": failed,
                "input_manifest_sha256": digests, "report_evaluations": report_digests, "adoption": decision}
    if smoke:
        manifest["smoke_acceptance"] = smoke_acceptance(training_rows)
    return common.write_analysis(output, manifest, tables, report_lines(tables, decision, smoke=smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        analyze(args.main_run, args.output, smoke=args.smoke, qualification=args.qualification)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
