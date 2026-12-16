#!/usr/bin/env python3
"""리타게터 CSV (30 fps) 와 변환 NPZ (50 fps) 검증. 파일을 만들지 않고 표만 출력한다.

  python cmu_kick_verify.py --csv csv/cmu_kick_right.csv --meta bvh/cmu_kick_right_clean.json [--npz npz/cmu_kick_right.npz]

관절·발 위치는 ai_sapiens 의 MuJoCo K1 모델(k1.xml) 순기구학으로 계산한다.
50 fps 값은 soma_retargeter_csv_converter.py 의 보간(선형+slerp)·속도(torch.gradient) 방식을 그대로 옮겨 계산한다.
"""
import argparse, ast, csv, json, math, os, re
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp

RL = os.path.expanduser("~/rl_project")
CONV = f"{RL}/cyclo_lab/scripts/tools/motion/soma_retargeter_csv_converter.py"
ASSET = f"{RL}/cyclo_lab/source/cyclo_lab/cyclo_lab/assets/robots/K1_rev1.py"
MJCF = f"{RL}/ai_sapiens/ai_sapiens_description/mujoco/k1/k1.xml"
URDF = f"{RL}/cyclo_lab/third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev1/k1.urdf"

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--meta", required=True)
ap.add_argument("--npz"); ap.add_argument("--brief", action="store_true", help="스케일 비교용 요약")
args = ap.parse_args()
meta = json.load(open(args.meta))

# ---------------- 변환기·에셋에서 정의 읽기
src = open(CONV).read(); mod = ast.parse(src)
JN = next(ast.literal_eval(n.value) for n in mod.body if isinstance(n, ast.Assign) and n.targets[0].id == "K1_REV1_MOTION_CSV_JOINT_NAMES")
REQ = ["Frame", "root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ", *[f"{n}_dof" for n in JN]]
asrc = open(ASSET).read()
blk = asrc[asrc.index("K1_REV1_INERTIA_TUNED_CFG = ArticulationCfg("):]
init = blk[blk.index("init_state="):blk.index("soft_joint_pos_limit_factor")]
soft_factor = float(re.search(r"soft_joint_pos_limit_factor=([\d.]+)", blk).group(1))
base_z = float(re.search(r"pos=\(0\.0, 0\.0, ([\d.]+)\)", init).group(1))
pairs = re.findall(r'"([^"]+_joint|\.\*_[a-z_]+_joint)":\s*(-?[\d.]+)', init)
default = np.zeros(len(JN))
for pat, v in pairs:
    for i, n in enumerate(JN):
        if re.fullmatch(pat, n):
            default[i] = float(v)
env = {"math": math}
for line in asrc.splitlines():
    m = re.match(r"^(MAX_SPEED_\w+)\s*=\s*(.+)$", line)
    if m:
        env[m.group(1)] = eval(m.group(2), {"math": math})
act = blk[blk.index("actuators={"):]
act = act[:act.index("\nK1_REV1_") if "\nK1_REV1_" in act else len(act)]
vlim = np.full(len(JN), np.nan)
for grp in re.split(r'\n        "(?=[a-z_]+": ImplicitActuatorCfg)', act)[1:]:
    names = re.findall(r'"([^"]*joint)"', grp[grp.index("joint_names_expr"):grp.index("]", grp.index("joint_names_expr"))])
    seg = grp[grp.index("velocity_limit_sim"):grp.index("stiffness")]
    table = re.findall(r'"([^"]*joint)":\s*(MAX_SPEED_\w+)', seg)
    if table:
        for pat, var in table:
            for i, n in enumerate(JN):
                if re.fullmatch(pat, n):
                    vlim[i] = env[var]
    else:
        var = re.search(r"velocity_limit_sim=(MAX_SPEED_\w+)", seg).group(1)
        for pat in names:
            for i, n in enumerate(JN):
                if re.fullmatch(pat, n):
                    vlim[i] = env[var]
assert not np.isnan(vlim).any()
urdf = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint") if j.get("type") == "revolute"}
ulo = np.array([float(urdf[n].get("lower")) for n in JN]); uhi = np.array([float(urdf[n].get("upper")) for n in JN])
uvel = np.array([float(urdf[n].get("velocity")) for n in JN])
model = mujoco.MjModel.from_xml_path(MJCF); data = mujoco.MjData(model)
jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JN]
qadr = [model.jnt_qposadr[j] for j in jid]
mlo = model.jnt_range[jid, 0]; mhi = model.jnt_range[jid, 1]
mid, half = (ulo + uhi) / 2, (uhi - ulo) / 2 * soft_factor
slo, shi = mid - half, mid + half

# ---------------- CSV
rows = list(csv.DictReader(open(args.csv)))
header = open(args.csv).readline().strip().split(",")
D = np.array([[float(r[c]) for c in REQ] for r in rows])
rp = D[:, 1:4] * 0.01
rq = R.from_euler("xyz", D[:, 4:7], degrees=True)
q = np.radians(D[:, 7:])
FPS = meta["fps"]; T = len(rows)

def fk(rp, rq, q):
    names = ["pelvis"] + [s + "_ankle_roll_link" for s in ("left", "right")]
    bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    out = {k: [] for k in ("L", "R", "pelvis", "Lm", "Rm", "Ls", "Rs", "Ltip", "Rtip", "con")}
    geoms = {s: [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g] + model.geom_conaffinity[g] > 0]
             for s, b in (("L", bid[1]), ("R", bid[2]))}
    for f in range(len(rp)):
        data.qpos[:] = 0
        data.qpos[0:3] = rp[f]; data.qpos[3:7] = rq[f].as_quat()[[3, 0, 1, 2]]
        data.qpos[qadr] = q[f]
        mujoco.mj_forward(model, data)
        out["pelvis"].append(data.xpos[bid[0]].copy())
        for s, b in (("L", bid[1]), ("R", bid[2])):
            m = data.xmat[b].reshape(3, 3).copy()
            out[s].append(data.xpos[b].copy()); out[s + "m"].append(m)
            out[s + "s"].append(min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in geoms[s]))
            out[s + "tip"].append(data.xpos[b] + m @ np.array([0.125, 0, -0.047]))
        cs = []
        for c in data.contact[:data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if b1 and b2 and c.dist < -0.005:
                cs.append((tuple(sorted((model.body(b1).name, model.body(b2).name))), -c.dist))
        out["con"].append(cs)
    return {k: (v if k == "con" else np.array(v)) for k, v in out.items()}

K = fk(rp, rq, q)
d = K["pelvis"][-1] - K["pelvis"][0]; d[2] = 0; fwd = d / np.linalg.norm(d); left = np.cross([0, 0, 1], fwd)
rel = lambda p, o: (np.dot(p - o, fwd), np.dot(p - o, left), (p - o)[2])
flat = {s: [w for w in meta["locks"] if w["side"] == n and w["kind"] == "flat"] for s, n in (("L", "Left"), ("R", "Right"))}

# 50 fps (변환기 방식)
dur = (T - 1) / FPS; t50 = np.arange(0, np.float32(dur), 0.02, dtype=np.float32).astype(float)
ph = t50 / dur * (T - 1); i0 = np.floor(ph).astype(int); i1 = np.minimum(i0 + 1, T - 1); bl = (ph - i0)[:, None]
q50 = q[i0] * (1 - bl) + q[i1] * bl
rp50 = rp[i0] * (1 - bl) + rp[i1] * bl
rq50 = Slerp(np.arange(T), rq)(np.clip(ph, 0, T - 1))
v50 = np.gradient(q50, 0.02, axis=0)
K50 = fk(rp50, rq50, q50)

def window_stats(P, s, a, z):
    p = P[s][a:z + 1]; h = np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max()
    tilt = np.degrees(np.arccos(np.clip(P[s + "m"][a:z + 1][:, 2, 2], -1, 1)))
    return h, np.ptp(p[:, 2]), p[:, 2].mean(), P[s + "s"][a:z + 1].min(), P[s + "s"][a:z + 1].max(), tilt.mean(), tilt.max()

kick30 = 5 + int(np.linalg.norm(K["R"][10:] - K["R"][:-10], axis=1).argmax()) if T > 10 else 0
v1 = np.zeros(T); v1[1:-1] = np.linalg.norm(K["R"][2:] - K["R"][:-2], axis=1) * FPS / 2
kick = int(v1.argmax())
ankle = [i for i, n in enumerate(JN) if "ankle" in n]
TOL = 0.01

def at_limit(qq, i):
    return (qq[:, i] <= ulo[i] + TOL) | (qq[:, i] >= uhi[i] - TOL)

print(f"== {args.csv}: {T} 프레임 @ {FPS} fps;  50 fps 환산 {len(t50)} 프레임")
extra = [c for c in header if c not in REQ]; missing = [c for c in REQ if c not in header]
print(f"헤더: 변환기 필수 열 {len(REQ)}개 중 누락 {missing or '없음'}, 추가 열 {extra or '없음'}, 순서 동일 {header == REQ}")
print(f"진행 방향(월드 xy) {np.round(fwd[:2],3)}, 루트 시작->끝 수평 {np.linalg.norm(d):.3f} m, 루트 높이 처음 {rp[0,2]:.4f} / 최소 {rp[:,2].min():.4f} / 최대 {rp[:,2].max():.4f} / 끝 {rp[-1,2]:.4f} (K1 기본 {base_z})")

print("\n[접지(flat) 구간 (30 fps): ankle_roll_link 수평 이동·높이 범위(cm), 평균 높이(m), 발바닥 최저점 z 범위(cm), 발 기울기(deg)]")
for s in ("L", "R"):
    for w in flat[s]:
        a, z = w["out"]; h, dz, mz, s0, s1, t0, t1 = window_stats(K, s, a, z)
        a5, z5 = int(np.ceil(a / FPS / 0.02 - 1e-6)), min(int(z / FPS / 0.02 + 1e-6), len(t50) - 1)
        h5, dz5 = window_stats(K50, s, a5, z5)[:2]
        print(f"  {s} out{a:2d}-{z:2d}: 수평 {h*100:6.2f} 높이범위 {dz*100:5.2f} 평균z {mz:.4f} | 바닥 {s0*100:+6.2f}..{s1*100:+6.2f} | 기울기 평균 {t0:4.1f} 최대 {t1:4.1f}   (50 fps {a5}-{z5}: 수평 {h5*100:.2f} 높이 {dz5*100:.2f})")

def to50(i):
    return int(np.ceil(i / FPS / 0.02 - 1e-6))
v50r = np.linalg.norm(np.gradient(K50["R"], 0.02, axis=0), axis=1)
v50t = np.linalg.norm(np.gradient(K50["Rtip"], 0.02, axis=0), axis=1)
kick = int(v50r.argmax()); L2 = to50(flat["L"][-1]["out"][0]); R2 = to50(flat["R"][-1]["out"][0])
o = K50["R"][0]
print("\n[K1 거리 (m), 50 fps. 원점: 시작 시 오른발목(ankle_roll_link). 전후(+앞), 좌우(+왼), 높이]")
for nm, p in (("시작 오른발목", K50["R"][0]), ("시작 오른발끝(앞쪽 충돌 구)", K50["Rtip"][0]), ("시작 왼발목", K50["L"][0]),
              (f"디딤발(왼) 착지 f{L2} 발목", K50["L"][L2]), (f"디딤발(왼) 착지 f{L2} 발끝", K50["Ltip"][L2]),
              (f"킥 발목속도 최대 f{kick} 오른발목", K50["R"][kick]), (f"킥 발목속도 최대 f{kick} 오른발끝", K50["Rtip"][kick]),
              (f"오른발 착지 f{R2} 발목", K50["R"][R2]), ("끝 오른발목", K50["R"][-1]), ("끝 왼발목", K50["L"][-1])):
    f_, l_, u_ = rel(p, o); print(f"  {nm:34s} {f_:+.3f} {l_:+.3f} {u_:+.3f}")
f_, l_, _ = rel(K50["R"][kick], K50["L"][kick]); print(f"  킥 순간 오른발목 - 디딤발목: 전후 {f_:+.3f} 좌우 {l_:+.3f}")
f_, l_, _ = rel(K50["Rtip"][kick], K50["L"][kick]); print(f"  킥 순간 오른발끝 - 디딤발목: 전후 {f_:+.3f} 좌우 {l_:+.3f}")
a_, b_ = rel(K50["L"][L2], K50["L"][0]), rel(K50["R"][R2], K50["R"][0])
print(f"  보폭: 왼발 시작->착지 전후 {a_[0]:+.3f} 좌우 {a_[1]:+.3f} | 오른발 시작->착지 전후 {b_[0]:+.3f} 좌우 {b_[1]:+.3f}")

print(f"\n[킥 오른발목 속도(50 fps) 와 진행 방향 대비 yaw(좌+)/pitch(위+). 발목 최대 {v50r[kick]:.2f} m/s (f{kick}, t={kick*0.02:.2f} s), 발끝 최대 {v50t.max():.2f} m/s (f{v50t.argmax()})]")
for w in (1, 2, 5):
    v = (K50["R"][kick + w] - K50["R"][kick - w]) / (2 * w * 0.02)
    print(f"  f{kick} ±{w}: {np.linalg.norm(v):5.2f} m/s yaw {np.degrees(np.arctan2(v@left, v@fwd)):+6.1f} pitch {np.degrees(np.arctan2(v[2], np.hypot(v@fwd, v@left))):+6.1f}")

print("\n[발목 관절이 한계에 닿는 프레임 수 (한계 ±0.01 rad 이내) 30 fps / 50 fps, soft(0.9) 밖 50 fps]")
for i in ankle:
    n30 = int(at_limit(q, i).sum()); n50 = int(at_limit(q50, i).sum()); ns = int(((q50[:, i] < slo[i]) | (q50[:, i] > shi[i])).sum())
    print(f"  {JN[i]:24s} {n30:3d} / {n50:3d} | soft 밖 {ns:3d} | 범위 {q50[:,i].min():+.3f}..{q50[:,i].max():+.3f} (한계 {ulo[i]:+.3f}..{uhi[i]:+.3f})")

print("\n[관절 속도·위치 한계, 50 fps]  Isaac: K1_rev1.py velocity_limit_sim / URDF 위치 / soft 0.9.  MuJoCo: k1.xml range (속도 한계 정의 없음)")
print(f"  URDF 와 MuJoCo 위치 한계 차이 최대 {max(np.abs(ulo-mlo).max(), np.abs(uhi-mhi).max()):.6f} rad; URDF 속도와 velocity_limit_sim 차이 최대 {np.abs(uvel-vlim).max():.3f} rad/s")
print(f"  {'관절':26s} {'|v|max':>7s} {'v한계':>6s} {'비율':>5s} {'초과':>4s} | {'q min':>7s} {'q max':>7s} {'하한':>7s} {'상한':>7s} {'hard초과':>6s} {'hard접촉':>6s} {'soft밖':>5s}")
over = {}; worst = -1e9
for i, n in enumerate(JN):
    vm = np.abs(v50[:, i]).max(); nv = int((np.abs(v50[:, i]) > vlim[i]).sum())
    exc = float(np.maximum(ulo[i] - q50[:, i], q50[:, i] - uhi[i]).max())
    nh = int(((q50[:, i] < ulo[i] - 1e-3) | (q50[:, i] > uhi[i] + 1e-3)).sum()); nt = int(at_limit(q50, i).sum())
    worst = max(worst, exc)
    ns = int(((q50[:, i] < slo[i]) | (q50[:, i] > shi[i])).sum())
    print(f"  {n:26s} {vm:7.2f} {vlim[i]:6.2f} {vm/vlim[i]:5.2f} {nv:4d} | {q50[:,i].min():+7.3f} {q50[:,i].max():+7.3f} {ulo[i]:+7.3f} {uhi[i]:+7.3f} {nh:6d} {nt:6d} {ns:5d}")
    if nv:
        over[n] = (nv, vm, np.where(np.abs(v50[:, i]) > vlim[i])[0])
print(f"  hard초과 = 한계를 1 mrad 넘게 벗어난 프레임. 전 관절 최대 초과량 {max(worst,0)*1000:.3f} mrad")
print("  속도 초과 관절:", ", ".join(f"{n} {v[0]}프레임 (50fps {v[2].min()}~{v[2].max()}, 최대 {v[1]:.1f})" for n, v in over.items()) or "없음")

print("\n[시작·끝 자세 - K1 기본 자세 (rad), 기본값: K1_REV1_INERTIA_TUNED_CFG.init_state]")
for nm, f in (("시작", 0), ("끝", -1)):
    e = q[f] - default; order = np.argsort(-np.abs(e))
    print(f"  {nm}: 최대 |차| {np.abs(e).max():.3f} ({JN[order[0]]}), 평균 {np.abs(e).mean():.3f};  큰 순서: " + ", ".join(f"{JN[i].replace('_joint','')} {e[i]:+.2f}" for i in order[:7]))
e = q[-1] - q[0]; i = np.abs(e).argmax(); print(f"  끝-시작 최대 |차| {abs(e[i]):.3f} ({JN[i]})")

stand = {s: np.median(np.concatenate([K50[s + "s"][int(np.ceil(w['out'][0] / FPS / 0.02 - 1e-6)):int(w['out'][1] / FPS / 0.02) + 1] for w in flat[s]])) for s in ("L", "R")}
print(f"\n[체공 (50 fps): 접지 구간 발바닥 최저점 중앙값 L {stand['L']*100:+.2f} cm / R {stand['R']*100:+.2f} cm 기준]")
for h in (0.01, 0.02, 0.03):
    air = (K50["Ls"] > stand["L"] + h) & (K50["Rs"] > stand["R"] + h)
    idx = np.where(air)[0]
    runs = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    print(f"  두 발 모두 +{h*100:.0f} cm 초과: " + (", ".join(f"{a}-{z} ({(z-a+1)*0.02:.2f} s)" for a, z in runs) or "없음"))
low = np.minimum(K50["Ls"], K50["Rs"]); print(f"  낮은 쪽 발바닥 높이: 최소 {low.min()*100:+.2f} cm, 최대 {low.max()*100:+.2f} cm (frame {low.argmax()}); 지면(z=0) 아래 최대 {min(0, low.min())*100:.2f} cm")

pairs_ = {}
for f, cs in enumerate(K50["con"]):
    for p, depth in cs:
        n, m = pairs_.get(p, (set(), 0)); n.add(f); pairs_[p] = (n, max(m, depth))
print("\n[MuJoCo 자기 충돌 (침투 > 5 mm), 50 fps]")
for p, (n, m) in sorted(pairs_.items(), key=lambda x: -len(x[1][0])):
    print(f"  {p[0]} - {p[1]}: {len(n)}프레임 ({min(n)}~{max(n)}), 최대 {m*1000:.1f} mm")
if not pairs_:
    print("  없음")

# ---------------- NPZ
if args.npz:
    z = np.load(args.npz)
    need = ["fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"]
    print(f"\n== NPZ {args.npz}: 키 {sorted(z.files)}; 필수 7개 누락 {[k for k in need if k not in z.files] or '없음'}; fps {z['fps']}")
    for k in need[1:]:
        print(f"  {k:15s} {z[k].shape} finite={np.isfinite(z[k]).all()}")
    jp, jv, bp = z["joint_pos"], z["joint_vel"], z["body_pos_w"]
    n = min(len(jp), len(q50)); print(f"  프레임 {len(jp)} (예상 {len(q50)})")
    perm = [int(np.abs(jp[:n] - q50[:n, i:i + 1]).max(0).argmin()) for i in range(len(JN))]
    err = max(np.abs(jp[:n, perm[i]] - q50[:n, i]).max() for i in range(len(JN)))
    ev = max(np.abs(jv[:n, perm[i]] - v50[:n, i]).max() for i in range(len(JN)))
    print(f"  관절 열 대응(값으로 추정) 1:1 {len(set(perm)) == len(JN)}; joint_pos 최대 차 {err:.2e} rad, joint_vel 최대 차 {ev:.2e} rad/s (호스트 환산 대비)")
    nb = {s: int(np.linalg.norm(bp[:n] - K50[s][:n][:, None, :], axis=2).mean(0).argmin()) for s in ("L", "R")}
    for s in ("L", "R"):
        e = np.linalg.norm(bp[:n, nb[s]] - K50[s][:n], axis=1).max()
        print(f"  {s} 발목 바디 index {nb[s]}: MuJoCo FK 와 위치 차 최대 {e*1000:.2f} mm")
        for w in flat[s]:
            a5, z5 = int(np.ceil(w['out'][0] / FPS / 0.02 - 1e-6)), min(int(w['out'][1] / FPS / 0.02 + 1e-6), n - 1)
            p = bp[a5:z5 + 1, nb[s]]
            print(f"    NPZ 접지 {a5}-{z5}: 수평 최대 {np.linalg.norm(p[:,:2]-p[0,:2],axis=1).max()*100:.2f} cm, 높이 {p[:,2].min():.4f}..{p[:,2].max():.4f} m")
    print(f"  루트(body 0) z {bp[0,0,2]:.4f} -> {bp[-1,0,2]:.4f}; |joint_vel| 최대 {np.abs(jv).max():.2f} rad/s")
