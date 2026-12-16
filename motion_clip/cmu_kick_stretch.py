#!/usr/bin/env python3
"""리타게터 K1 CSV (30 fps, k=1) -> 정지 구간 팔 보간 + 부분 시간 늘리기 -> K1 CSV (30 fps).

CMU 킥 파이프라인의 마지막 단계:
  cmu_kick_clean.py -> cmu_bvh_to_soma_bvh.py -> soma-retargeter -> cmu_kick_stretch.py

  python cmu_kick_stretch.py <입력.csv> <입력 meta.json> <출력.csv> [--meta-out <meta.json>] [--config <json>]
      [--k 3.4] [--core-src 시작 끝] [--ramp 앞 뒤] [--arm-pose official|none|<json 또는 k1_rev1.py>]
      [--interp cubic|pchip] [--impact-src 166] [--variant 이름]
  입력 meta.json: cmu_kick_clean.py 가 만든 <가공본>.json
  --config 의 키: k, core_src_s [시작, 끝], ramp_s [앞, 뒤], arm_pose (문자열 또는 {관절 패턴: rad}), interp, impact_src_frame, variant
  명령줄 인자가 설정 파일보다 우선한다. 출력 파일이 이미 있으면 멈춘다.

팔: 어깨 3축·팔꿈치·손목만. 앞 정지 구간(pad 프레임)에서 목표 자세 -> 클립 첫 자세, 뒤 정지 구간에서 클립 끝 자세 -> 목표 자세 (5차 보간).
    official = 공식 맵 K1_REV1_INIT_STATE (목록에 없는 팔 관절은 0). none = 팔을 바꾸지 않음.
시간: 원본 시간 t 의 재생 속도 s(t) = 1 - (1 - 1/k) w(t). w 는 [a - 앞, a] 에서 0->1, [a, c] 에서 1, [c, c + 뒤] 에서 1->0.
    core-src 를 주지 않으면 a = 왼발 착지(meta.noflight.left_land)의 출력 시각, c = 1.50 s.
재표본: 출력 시간을 30 fps 로. 관절·루트 위치는 --interp (cubic: 3차 스플라인 not-a-knot, pchip), 루트 회전은 항상 RotationSpline.
"""
import argparse, ast, copy, csv, json, os, re
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation as R, RotationSpline

OFFICIAL = "~/rl_project/official/kw_rl_termprj_2026/third_party/cyclo_mjlab/source/assets/robots/robotis_k1/k1_rev1.py"
DEFAULTS = dict(k=3.4, core_src_s=None, ramp_s=[0.20, 0.20], arm_pose="official", interp="cubic", impact_src_frame=166, variant=None)
CORE_END = 1.50

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("inp"); ap.add_argument("meta"); ap.add_argument("out")
ap.add_argument("--meta-out"); ap.add_argument("--config")
ap.add_argument("--k", type=float)
ap.add_argument("--core-src", type=float, nargs=2, metavar=("A", "C"), dest="core_src_s")
ap.add_argument("--ramp", type=float, nargs=2, metavar=("IN", "OUT"), dest="ramp_s")
ap.add_argument("--arm-pose")
ap.add_argument("--interp", choices=("cubic", "pchip"))
ap.add_argument("--impact-src", type=int, dest="impact_src_frame")
ap.add_argument("--variant")
args = ap.parse_args()

P = dict(DEFAULTS)
if args.config:
    cfg = json.load(open(args.config))
    unknown = set(cfg) - set(DEFAULTS)
    assert not unknown, f"설정 파일의 모르는 키: {sorted(unknown)}"
    P.update(cfg)
P.update({key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None})
assert P["interp"] in ("cubic", "pchip") and P["k"] >= 1

meta0 = json.load(open(args.meta))
pad, fps, start = meta0["pad_frames"], meta0["fps"], meta0["start"]
assert fps == 30, "입력은 30 fps"
src_time = lambda f: (pad + (f - start) / (120 / fps)) / fps          # 원본 BVH 프레임 -> k=1 출력 시각 (s)
if P["core_src_s"] is None:
    assert "noflight" in meta0, "--core-src 를 주거나 meta 에 noflight.left_land 가 있어야 함"
    P["core_src_s"] = [src_time(meta0["noflight"]["left_land"]), CORE_END]
a, c = P["core_src_s"]; rin, rout = P["ramp_s"]; k = P["k"]
assert a < c and rin > 0 and rout > 0

header = open(args.inp).readline().strip().split(",")
D = np.array([[float(row[h]) for h in header] for row in csv.DictReader(open(args.inp))])
col = {h: i for i, h in enumerate(header)}
pos = [col["root_translate" + x] for x in "XYZ"]
rot = [col["root_rotate" + x] for x in "XYZ"]
joint = [i for i, h in enumerate(header) if h.endswith("_dof")]
names = [header[i][:-4] for i in joint]
T = len(D)
assert T == len(meta0["src_frames"]), "입력 CSV 와 meta 의 프레임 수가 다름"
assert a - rin > pad / fps and c + rout < (T - 1 - pad) / fps, "늘림 구간이 앞뒤 정지 구간과 겹침"


def s5(u):
    u = np.clip(u, 0, 1); return u ** 3 * (10 - 15 * u + 6 * u ** 2)


# ---------------- 팔
def load_pose(spec):
    if isinstance(spec, dict):
        return spec, "dict"
    path = os.path.expanduser(OFFICIAL if spec == "official" else spec)
    if path.endswith(".py"):
        tree = ast.parse(open(path).read())
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "K1_REV1_INIT_STATE")
        return ast.literal_eval(next(kw.value for kw in node.value.keywords if kw.arg == "joint_pos")), path
    return json.load(open(path)), path


A = D.copy()
arm_used = None
if P["arm_pose"] != "none":
    patterns, arm_source = load_pose(P["arm_pose"])
    target = np.zeros(len(names))
    for pat, val in patterns.items():
        for i, n in enumerate(names):
            if re.fullmatch(pat, n):
                target[i] = val
    arm = [i for i, n in enumerate(names) if any(x in n for x in ("shoulder", "elbow", "wrist"))]
    for i in arm:
        j = joint[i]; d0 = np.degrees(target[i]); last = T - 1 - pad
        for f in range(pad + 1):
            w = s5(f / pad); A[f, j] = (1 - w) * d0 + w * D[f, j]
        for f in range(last, T):
            w = s5((f - last) / pad); A[f, j] = (1 - w) * D[f, j] + w * d0
    arm_used = {names[i]: float(target[i]) for i in arm}
else:
    arm_source = "none"

# ---------------- 시간 늘리기
tk = np.arange(T) / fps; dur = tk[-1]
fine = np.arange(0, dur + 5e-6, 1e-5); fine[-1] = dur
w = np.where(fine < a, s5((fine - (a - rin)) / rin), np.where(fine > c, 1 - s5((fine - c) / rout), 1.0))
speed = 1 - (1 - 1 / k) * w
tau = np.concatenate([[0], np.cumsum((1 / speed[1:] + 1 / speed[:-1]) / 2 * np.diff(fine))])
N = int(np.ceil(tau[-1] * fps - 1e-4)) + 1
ts = np.interp(np.arange(N) / fps, tau, fine); ts[-1] = dur
ts = np.where(np.abs(ts * fps - np.round(ts * fps)) < 1e-6, np.round(ts * fps) / fps, ts)
to_out = lambda t: float(np.interp(t, fine, tau))

spline = {"cubic": CubicSpline, "pchip": PchipInterpolator}[P["interp"]]
out = np.zeros((N, len(header)))
out[:, col["Frame"]] = np.arange(N)
out[:, pos] = spline(tk, A[:, pos])(ts)
out[:, joint] = spline(tk, A[:, joint])(ts)
out[:, rot] = RotationSpline(tk, R.from_euler("xyz", A[:, rot], degrees=True))(ts).as_euler("xyz", degrees=True)

with open(args.out, "x") as f:
    f.write(",".join(header) + "\n")
    for row in out:
        f.write(",".join([str(int(row[0]))] + [repr(float(x)) for x in row[1:]]) + "\n")

if args.meta_out:
    meta = copy.deepcopy(meta0)
    meta.update(variant=P["variant"] or os.path.splitext(os.path.basename(args.out))[0], k=k, interp=P["interp"], core_src_s=[a, c], ramp_s=[rin, rout],
                n_frames=N, arm_pose_source=arm_source, arm_pose_rad=arm_used,
                warp_out_s=[to_out(a - rin), to_out(c + rout)], core_out_s=[to_out(a), to_out(c)],
                t_imp_out_s=to_out(src_time(P["impact_src_frame"])), impact_src_frame=P["impact_src_frame"], src_time_s=[float(t) for t in ts])
    for lk in meta["locks"]:
        if lk["out"] is not None:
            x, z = lk["out"]
            lk["out"] = [int(np.ceil(to_out(x / fps) * fps - 1e-6)), min(int(np.floor(to_out(z / fps) * fps + 1e-6)), N - 1)]
    with open(args.meta_out, "x") as f:
        json.dump(meta, f, indent=1)

print(f"입력 {args.inp} ({T} 프레임)  출력 {args.out} ({N} 프레임, {(N-1)/fps:.3f} s)")
print(f"k {k}, 핵심 원본 {a:.4f}~{c:.4f} s, 램프 {rin}/{rout} s, 보간 {P['interp']}, 팔 목표 {arm_source}")
print(f"늘림 구간(출력 s) {to_out(a-rin):.4f}~{to_out(c+rout):.4f}, 핵심 {to_out(a):.4f}~{to_out(c):.4f}, 임팩트 추정(원본 f{P['impact_src_frame']}) {to_out(src_time(P['impact_src_frame'])):.4f} s")
