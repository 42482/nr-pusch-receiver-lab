#!/usr/bin/env python3
"""Analyze C7's frozen controls and paired H0 evaluations."""

import argparse
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
import sys

import numpy as np

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as c4_analysis, c2_analysis_common as common, c4_common as c4  # noqa: E402
from scripts import analyze_c6 as c6_analysis, c7_common as c7  # noqa: E402
from scripts.analyze_c3 import _ci, _contrast, _curves, _estimates, _training_tables  # noqa: E402
from scripts.analyze_c5 import evaluation_digests, metric_context  # noqa: E402
from scripts.analyze_c6 import A_WINDOW, A_X10, C_X10, HIGH_WINDOWS, REPLICATES, TOLERANCE  # noqa: E402
from scripts.check_c7_gate_failure import read_qualification  # noqa: E402
from scripts.verify_c7_inputs import read_frozen_evaluations  # noqa: E402

BOOTSTRAP_SEED = 20261209
DOUBLE_WINDOW = HIGH_WINDOWS[1]
B_OTHER_METRICS = (C_X10, DOUBLE_WINDOW)
C2_METRICS = (A_X10, C_X10, *HIGH_WINDOWS)
GROUP_METRICS = {"b/tdl-a": (A_X10, A_WINDOW), "b/other": B_OTHER_METRICS,
                 "pilot7": (A_X10, A_WINDOW), "c2": (*C2_METRICS, A_WINDOW)}
BOUNDS = ("delta_lo", "delta_hi", "ci_lo", "ci_hi")
CLASSIFICATIONS = {
    "strong degradation": "强退化", "degradation": "退化", "observationally equivalent": "观测等效",
    "improvement": "改进", "seed disagreement": "种子间不一致", "inconclusive": "无法判定",
}
ADOPTION = {
    "unavailable": "无法判定",
    "slot dependence remains": "时隙依赖仍在",
    "slot invariance not established (slot 7 improves)": "时隙不变性未确立（slot 7 更好）",
    "slot invariance not established": "时隙不变性未确立",
    "no-cost replacement": "无代价替代",
    "slot invariant with cost": "时隙不变、有代价",
    "slot invariant, cost undetermined": "时隙不变、代价未定",
}


@dataclass(frozen=True)
class Comparison:
    number: str
    role: str
    definition: tuple
    terms: tuple
    a: str
    b: str

    @property
    def key(self):
        return self.number, self.role, self.definition


def within(number, group, control, definitions):
    terms = ((1, group, "h0"), (-1, group, control))
    return [Comparison(number, c7.GROUP_ROLES[group], metric, terms, "h0", control) for metric in definitions]


SLOT_CHANGE = ((1, "pilot7", "h0"), (-1, "b/tdl-a", "h0"))
COMPARISONS = (
    *(Comparison("P1", "b/pilot7", metric, SLOT_CHANGE, "h0@7", "h0@0") for metric in (A_X10, A_WINDOW)),
    *(Comparison("P2", "b/pilot7", A_X10, (*SLOT_CHANGE, (-1, "pilot7", control), (1, "b/tdl-a", control)),
                 "h0@7 − h0@0", f"{control}@7 − {control}@0") for control in ("a0", "a2")),
    *within("P3", "c2", "a0", C2_METRICS),
    Comparison("P4", "b/pilot7", A_X10, ((1, "pilot7", "h0"), (-1, "b/tdl-a", "a0")), "h0@7", "a0@0"),
    *within("P5", "c2", "g0", (A_X10, C_X10)),
    *within("P5", "b/tdl-a", "g0", (A_X10,)),
    *within("P6", "b/tdl-a", "a2", (A_X10,)),
    *within("P6", "b/other", "a2", B_OTHER_METRICS),
    *within("P7", "b/tdl-a", "a0", (A_X10,)),
    *within("P7", "b/other", "a0", B_OTHER_METRICS),
)
CLASSIFIED = (("P1", "b/pilot7"), ("P3", "c2"), ("P5", "c2"), ("P5", "b"), ("P6", "b"))


class CandidateColumnError(ValueError):
    status = "missing_column"


read_candidate = partial(c6_analysis.read_candidate, study=c7, column_error=CandidateColumnError)


def verify_references(frozen, run, role, *, prefix_digests=None):
    reference = c7.REFERENCES[role]
    for source in c7.FROZEN_REFERENCES[role]:
        points = c7.group_points("b/tdl-a", run.ids) if source in c7.TDL_A_SOURCES else tuple(run.ids)
        c4_analysis.verify_invariant(frozen[source], run, reference=reference, arm=reference,
                                     points=points, prefix_digests=prefix_digests)


def assemble_curves(seed, frozen, candidates, coverage):
    """Build the four common-point groups for one training seed."""
    result = {}
    for group, role in c7.GROUP_ROLES.items():
        selected = {}
        points = {point: coverage[role][point] for point in c7.group_points(group, coverage[role])}
        for arm, (source, column) in c7.CURVE_SOURCES[group].items():
            c4_analysis.selected_arm(selected, frozen[source], column, (seed, arm), points)
        if role in candidates:
            c4_analysis.selected_arm(selected, candidates[role], "h0", (seed, "h0"), points)
        result[group] = _curves(selected)
    return result


def load_curves(inputs, failed, *, smoke):
    bindings = {seed: c7.read_binding(inputs[c7.binding_name(seed)], seed) for seed in c7.SEEDS}
    c7.read_feature_check(inputs[c7.FEATURE_JOB], bindings.values())
    datasets = c7.datasets()
    data = {role: (shards.read_manifest(path), shards.sha256(path / "manifest.json"))
            for role, path in datasets.items()}
    if any(data[role][1] != c7.dataset_digest(binding, role)
           for binding in bindings.values() for role in c7.ROLES):
        raise ValueError("C7 frozen dataset digest differs")
    pairs = shards.read_json(c4.archive(*c7.PAIRING_JOB) / "manifest.json")
    if c4.verify_pairing(pairs, data["b"], data["pilot7"], legacy=True) != "exact":
        raise ValueError("C7 across-slot comparison requires certified pairing")
    if data["c2"][1] in {data["b"][1], data["pilot7"][1]}:
        raise ValueError("C7 requires a separate C2 draw")
    coverage = {role: dict.fromkeys(c7.SMOKE_POINTS[role] if smoke else c7.formal_points(role, metadata),
                                    c7.SMOKE_FRAMES if smoke else metadata["testset"]["frames_per_point"])
                for role, (metadata, _) in data.items()}
    prefixes = ({role: c4_analysis.input_prefixes(datasets[role], data[role][0], coverage[role],
                                                  frames=c7.SMOKE_FRAMES)
                 for role in c7.ROLES} if smoke else {})
    curves, training, train_paths = {}, {}, {}
    for arm, seed in c7.TRAININGS:
        binding = bindings[seed]
        frozen = read_frozen_evaluations(seed, data, weights=binding["weights"])
        candidates = {}
        if (arm, seed) not in failed:
            train_paths[arm, seed] = inputs[c7.training_name(arm, seed)]
            checked = c7.read_training(train_paths[arm, seed], arm, seed, smoke=smoke)
            record, weight, _ = checked
            if record["layout_id"] != data["b"][0]["layout_id"]:
                raise ValueError("C7 training checkpoint has the wrong source layout")
            training[arm, seed] = record
            for role in c7.ROLES:
                run = read_candidate(inputs[c7.evaluation_name(arm, seed, role)], data[role], binding,
                                     checked, arm, seed, role, smoke=smoke)
                verify_references(frozen, run, role, prefix_digests=prefixes.get(role))
                if weight is not None:
                    candidates[role] = run
        curves[seed] = assemble_curves(seed, frozen, candidates, coverage)

    rows, history = _training_tables(train_paths, training, history_metrics=("loss",))
    for row in rows:
        record = training[row["arm"], row["seed"]]
        row.update(status="unstable" if row["unstable"] else "completed",
                   formal_training=record["formal_training"], checkpoint_sha256=record["last_checkpoint_sha256"],
                   has_weights=record["last_checkpoint_sha256"] is not None)
    rows.extend({"arm": arm, "seed": seed, "status": "gate_failed", "instability": "overfit_failed",
                 "has_weights": False} for arm, seed in failed)
    return curves, sorted(rows, key=lambda row: row["seed"]), history


def sample_roles(curves, *, rng, replicates):
    paired = c4_analysis.sample_group({0: curves["b/tdl-a"], 7: curves["pilot7"]},
                                      paired=True, rng=rng, replicates=replicates)
    sampled = {"b/tdl-a": paired[0], "pilot7": paired[7]}
    for group in ("b/other", "c2"):
        curve = curves[group]
        sampled[group] = common.sample_counts(curve.ids, curve.errors, replicates=replicates, rng=rng)
    return sampled


def metric_points(curve, definition):
    channel, _, window = definition
    snrs = {snr for scene, snr in curve.ids if scene == channel and (not window or window[0] <= snr <= window[1])}
    sufficient = snrs == set(np.arange(window[0], window[1] + .5, .5)) if window else len(snrs) >= 2
    return len(snrs), sufficient


def operand_coverage(curves, seed, comparison, *, has_weights):
    missing = [(group, arm) for _, group, arm in comparison.terms if arm not in curves[group].arms(seed)]
    if any(arm != "h0" or has_weights for _, arm in missing):
        raise CandidateColumnError(f"Missing C7 comparison column for seed {seed}, {comparison.number}: {missing}")
    return not missing


def bound_shape(lo, hi):
    if lo is None or hi is None:
        return "unavailable"
    finite = int(math.isfinite(lo)) + int(math.isfinite(hi))
    return ("unbounded", "one_sided", "finite")[finite]


def difference(estimates, seed, comparison, *, operands_present, smoke, label="C7"):
    definition = comparison.definition
    stats = [(sign, estimates[group, definition][0].get(arm)) for sign, group, arm in comparison.terms]
    count = min(estimates[group, definition][1] for _, group, _ in comparison.terms)
    row = _contrast({"seed": seed, "role": comparison.role} | metric_context(definition, count),
                    comparison.number, comparison.a, comparison.b, stats, paired=True)
    missing = row["estimate_kind"] == "unavailable"
    if missing and operands_present and not smoke:
        raise ValueError(f"Incomplete formal {label} metric {comparison.number} for seed {seed}")
    if not operands_present:
        status = "no_weights"
    elif missing:
        status = "insufficient_points"
    elif row["estimate_kind"] == "censored":
        status = "legal_censoring"
    else:
        status = "diagnostic" if smoke else "available"
    row = dict.fromkeys(BOUNDS) | row
    estimate_shape = ("exact" if row["estimate_kind"] == "exact"
                      else bound_shape(row["delta_lo"], row["delta_hi"]))
    return row | {"operands_present": operands_present, "coverage_status": status, "estimate_shape": estimate_shape,
                  "ci_shape": bound_shape(row["ci_lo"], row["ci_hi"])}


def mapping(adoption, tdl_c_retained, p6):
    if adoption == "no-cost replacement":
        if tdl_c_retained:
            return 1, ("MCS 9 的 B1-MU 默认采用 H0。B1-mob、B1-turbo 的下一阶段重训候选为 raw-LS 加置零，"
                       "B1-turbo 需放开非默认输入限制。")
        return 2, "B1-MU 可用 H0 作时隙不变版本。记录 TDL-C 风险，统一输入待定。"
    if adoption == "slot invariant, cost undetermined":
        return 3, "暂缓采用 H0，提交 P3、P5、P6 的估计和区间供决定。"
    if adoption == "slot invariant with cost":
        base = "在本实验范围内，H0 的结构保证有代价。"
        if p6 == "degradation":
            return 4, base + "候选退回 A2 型 raw-LS 输入，逐个模型验证 slot 7，再提交决定。"
        return 4, base + "提交输入选择供决定。"
    return 5, "暂缓采用 H0，核查时隙结果或缺失原因。"


def tdl_c_seed_stable(rows):
    return (set(rows) == set(c7.SEEDS) and all(row["kind"] == "exact" for row in rows.values())
            and abs(rows[c7.SEEDS[0]]["value"] - rows[c7.SEEDS[1]]["value"]) <= .3)


def retention_reasons(costs):
    reasons = {}
    for seed, row in costs.items():
        if row["ci_hi"] is None:
            reasons[seed] = ["缺失"]
        elif row["ci_hi"] > TOLERANCE:
            reasons[seed] = ["区间上界超过 +0.1 dB"]
            if row["estimate_kind"] == "censored" or not math.isfinite(row["ci_hi"]):
                reasons[seed].append("截尾")
    return reasons


def formal_decisions(tables, contrasts, training_rows):
    classes = {}
    for number, role in CLASSIFIED:
        window = contrasts["P1", role, A_WINDOW] if number == "P1" else None
        rows = contrasts[number, role, A_X10]
        label, reason = c4_analysis.classify(rows, tolerance=TOLERANCE, window=window)
        example = rows[c7.SEEDS[0]]
        tables["classifications"].append({"effect": number, "role": role, "a": example["a"], "b": example["b"],
                                          "classification": label, "reason": reason})
        classes[number, role] = label
    statuses = {row["seed"]: row["status"] for row in training_rows}
    p1 = classes["P1", "b/pilot7"]
    adoption = c6_analysis.adoption(statuses, p1, contrasts["P3", "c2", A_X10], contrasts["P4", "b/pilot7", A_X10])
    c_costs = contrasts["P3", "c2", C_X10]
    tdl_c_retained = c6_analysis.upper_ok(c_costs, TOLERANCE)
    c_h0 = {row["seed"]: row for row in tables["x10"]
            if row["role"] == "c2" and row["channel"] == "tdl-c300" and row["receiver"] == "h0"}
    p5 = classes["P5", "c2"], classes["P5", "b"]
    p6 = classes["P6", "b"]
    mapping_row, recommendation = mapping(adoption, tdl_c_retained, p6)
    return {
        "adoption": adoption,
        "tdl_c_retained": tdl_c_retained,
        "tdl_c_retention_reasons": retention_reasons(c_costs),
        "tdl_c_seed_stable": tdl_c_seed_stable(c_h0),
        "p5_mechanism": {
            ("improvement", "improvement"): "置零条件下，raw-LS 在两套 TDL-A 数据上优于插值 LS",
            ("observationally equivalent", "observationally equivalent"): "置零条件下，raw-LS 与插值 LS 无可分辨差别",
        }.get(p5, "未定"),
        "p6_mechanism": {
            "observationally equivalent": "给定 raw-LS，置零（含归一化变化）无可分辨代价",
            "degradation": "给定 raw-LS，置零（含归一化变化）有代价",
            "strong degradation": "给定 raw-LS，置零（含归一化变化）有代价",
        }.get(p6, "未定"),
        "mapping_row": mapping_row,
        "recommendation": recommendation,
    }


def summarize(curves, training_rows, *, smoke=False, replicates=REPLICATES):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    tables = {name: [] for name in ("x10", "window_bler", "differences", "classifications")}
    tables["training"] = training_rows
    training = {row["seed"]: row for row in training_rows}
    contrasts = {}
    for seed in c7.SEEDS:
        groups = curves[seed]
        has_weights = training[seed]["has_weights"]
        draws = sample_roles(groups, rng=rng, replicates=replicates)
        estimates = {}
        for group, definitions in GROUP_METRICS.items():
            role = c7.GROUP_ROLES[group]
            curve = groups[group]
            for definition in definitions:
                count, complete = metric_points(curve, definition)
                if not smoke and (not complete or (definition[1] == "x10" and count != 33)):
                    raise ValueError(f"Formal C7 grid is incomplete for {group}, {definition}")
                values = _estimates(curve, draws[group], seed, None, *definition)[0] if complete else {}
                estimates[group, definition] = values, count
                for arm in (*c7.CURVE_SOURCES[group], "h0"):
                    row = {"seed": seed, "role": role, "slot": c7.SLOTS[role], "receiver": arm}
                    if arm in values:
                        value, kind, bounds, samples = values[arm]
                        row.update(value=value, kind=kind, lo=float(bounds[0]), hi=float(bounds[1]), **_ci(samples))
                    else:
                        row.update(value=None, kind="unavailable", lo=None, hi=None, ci_lo=None, ci_hi=None)
                    tables[definition[1]].append(row | metric_context(definition, count))
        for comparison in COMPARISONS:
            present = operand_coverage(groups, seed, comparison, has_weights=has_weights)
            row = difference(estimates, seed, comparison, operands_present=present, smoke=smoke)
            tables["differences"].append(row)
            if comparison.number != "P2":
                contrasts.setdefault(comparison.key, {})[seed] = row
    return tables, None if smoke else formal_decisions(tables, contrasts, training_rows)


def smoke_acceptance(training_rows):
    if any(not row["has_weights"] for row in training_rows):
        return "no_weights"
    if any(row["status"] != "completed" for row in training_rows):
        return "training_unstable"
    return "passed"


def report_lines(tables, decision, *, smoke):
    lines = [
        "# C7 MCS 9 raw-LS 与导频 IQ 置零", "",
        "范围为两 UE、四根接收天线、MCS 9、TDL-A 训练分布和 slot 7。采用判定仅适用于 B1-MU。",
        "H0 的输入分布在导频支撑及功率固定、使用当前 slot 的正确导频、噪声为圆对称复高斯的条件下"
        "与导频序列无关。逐样本的 raw-LS 仍包含由各自导频旋转的噪声。",
        "同一 SNR 点内整帧配对重抽样。两个种子分别给出区间，C2 使用独立测试集。", "",
    ]
    if smoke:
        lines.extend([f"冒烟诊断验收状态为 `{smoke_acceptance(tables['training'])}`。"
                      "点集不足的指标留空，分类与采用判定等待正式点集。", ""])
    else:
        lines.extend([f"H0 判定为**{ADOPTION[decision['adoption']]}**。{decision['recommendation']}",
                      "TDL-C 保持。" if decision["tdl_c_retained"] else "TDL-C 未证实保持。",
                      "TDL-C 种子稳定。" if decision["tdl_c_seed_stable"] else "TDL-C 种子稳定性未确立。",
                      f"P5 {decision['p5_mechanism']}。P6 {decision['p6_mechanism']}。", ""])
        for seed, reasons in decision["tdl_c_retention_reasons"].items():
            lines.append(f"- 种子 {seed} 的 TDL-C 保持条件未通过（{'、'.join(reasons)}）。")
        lines.extend(["", "| 比较 | 测试集 | 分类 |", "| --- | --- | --- |"])
        for row in tables["classifications"]:
            lines.append(f"| {row['effect']} | {row['role']} | {CLASSIFICATIONS[row['classification']]} |")
        lines.append("")
    lines.extend(["| 种子 | 训练状态 | 步数 |", "| --- | --- | --- |"])
    for row in tables["training"]:
        lines.append(f"| {row['seed']} | {row['status']} | {row.get('step', '')} |")
    lines.extend(["", "逐种子的差值、点估计截尾界和区间形状见 [differences.csv](differences.csv)。"
                  "x10 差以 dB 表示，窗口 BLER 差以比例表示（0.5 对应 50 个百分点）。"])
    return lines


def analyze(main_run, output, *, smoke=False, qualification=None):
    if smoke and qualification is not None:
        raise ValueError("C7 gate fallback requires a formal run")
    main_run = main_run.resolve()
    failed = [] if qualification is None else read_qualification(main_run, qualification)
    paths = c7.analysis_inputs(main_run, failed)
    reports = c7.report_inputs(main_run, failed)
    output = output_path(output, *paths.values(), *reports, *c7.datasets().values(),
                         *((main_run,) if qualification is not None else ()))
    if smoke:
        state = shards.read_json(main_run / "state.json")
        if (state["smoke"] is not True or state["formal"] is not False
                or any(state["jobs"][c7.training_name(arm, seed, stage)]["status"] != "completed"
                       for arm, seed in c7.TRAININGS for stage in ("gate", "train", "check"))):
            raise ValueError("C7 smoke requires completed diagnostic gate, training and check tasks")
    digests = {name: shards.sha256(path / "manifest.json") for name, path in paths.items()}
    report_digests = evaluation_digests(reports)
    curves, training_rows, history = load_curves(paths, failed, smoke=smoke)
    tables, decision = summarize(curves, training_rows, smoke=smoke)
    tables["training_history"] = history
    if (any(shards.sha256(path / "manifest.json") != digests[name] for name, path in paths.items())
            or evaluation_digests(reports) != report_digests):
        raise ValueError("C7 inputs changed during analysis")
    manifest = {"status": "completed", "kind": "c7_analysis", "topology": c7.TOPOLOGY,
                "smoke": smoke, "diagnostic": smoke, "formal": not smoke, "pairing": "exact",
                "paired_groups": ["b/tdl-a", "pilot7"], "independent_groups": ["b/other", "c2"],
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
