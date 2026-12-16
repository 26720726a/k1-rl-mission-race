#!/usr/bin/env python3
"""가공한 CMU BVH (cmu_kick_clean.py 출력) -> SOMA 78관절 BVH (y-up, cm, +Z 앞).

  python cmu_bvh_to_soma_bvh.py <SOMA 템플릿> <SOMA 중립> <CMU 가공 BVH> <출력.bvh> [--scale 0.069815]
  템플릿: soma-retargeter/assets/motions/bvh/Neutral_walk_forward_002__A057.bvh (계층·채널 배치만 사용)
  중립  : soma-retargeter/soma_retargeter/configs/soma/soma_zero_frame0.bvh (OFFSET·중립 자세, 좌우 대칭)

규약 (json_to_soma_bvh.py 참고): HIERARCHY 의 관절 이름·계층·채널 순서는 템플릿 그대로,
Root 는 0, Hips 에 위치 채널, 매핑 안 되는 관절(손가락·눈·턱·쇄골·발가락)은 중립 자세.
다른 점:
  * 체형: --scale 로 정한 사람 크기를 반영한다. 다리(고관절 오프셋·대퇴·정강이)는 CMU 좌우 평균 x scale.
    SOMA 관절 배치 비율은 유지하고 부위별 배율만 곱한다: 몸통·목·머리·쇄골 k_torso(CMU 골반->머리끝 길이 / SOMA),
    팔·손 k_arm(CMU 위팔+아래팔 평균 / SOMA), 발 k_leg(CMU 다리 / SOMA 다리).
    어깨 너비(쇄골·위팔 OFFSET 의 좌우 성분)는 키 비율 k_width(CMU 키 / SOMA 키)를 곱한다.
  * 상체: 부위 방향을 CMU 중립(회전 0) 자세에 맞춘 상수 회전을 CMU 전역 회전에 곱한다.
  * 다리: 발목 목표(CMU 발목 x scale)에 2본 IK. 발은 접지(flat) 구간에서 SOMA 중립의 평평한 발,
    그 밖에는 접지 기준 CMU 발 회전 변화량. 좌우 접지 발목 높이는 같게 맞춘다.
  * 바닥 높이: 접지 발목 높이는 리타게터 설정에서 역산해 K1 발바닥이 z=0 에 놓이게 한다.
입력 옆의 <입력>.json 에서 접지 구간을 읽는다.
"""
import argparse, json, os
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation as R
import cmu_bvh as bvh

ap = argparse.ArgumentParser()
ap.add_argument("template"); ap.add_argument("neutral"); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--scale", type=float, default=0.069815, help="CMU unit -> m")
ap.add_argument("--blend", type=int, default=3, help="접지 구간 밖 발 수평화 감쇠 프레임 (30 fps)")
ap.add_argument("--retargeter", default=os.path.expanduser("~/ext/soma-retargeter"))
ap.add_argument("--k1-mjcf", default=os.path.expanduser("~/rl_project/ai_sapiens/ai_sapiens_description/mujoco/k1/k1.xml"))
args = ap.parse_args()
S = args.scale
UP = np.array([0, 1.0, 0])

# ---------------- CMU
c = bvh.load(args.inp); cN = c["names"]; ci = {n: i for i, n in enumerate(cN)}
croot, cloc = bvh.decode(c); cP, cG = bvh.fk(c, croot, cloc)
meta = json.load(open(os.path.splitext(args.inp)[0] + ".json"))
T = len(croot)
conv = R.from_euler("y", -90, degrees=True)            # CMU 가공본 +x 앞 -> SOMA +Z 앞
cPw = conv.apply((cP * S).reshape(-1, 3)).reshape(T, -1, 3)          # m
cGw = [conv * g for g in cG]

# ---------------- SOMA 템플릿(배치) + 중립(첫 프레임)
h = bvh.load(args.template)
s = bvh.load(args.neutral); N = s["names"]
assert h["names"] == N and h["par"] == s["par"], "템플릿과 중립 BVH 의 관절 계층이 다름"; si = {n: i for i, n in enumerate(N)}; par = s["par"]; J = len(N)
s["M"] = s["M"][:1]; zroot, zloc = bvh.decode(s); zP, zG = bvh.fk(s, zroot, zloc)
zG1 = [g[0] for g in zG]
off0 = s["off"].copy()
L0 = lambda n: np.linalg.norm(off0[si[n]])
cL = lambda n: np.linalg.norm(c["off"][ci[n]])
soma_leg = (L0("LeftShin") + L0("LeftFoot") + L0("RightShin") + L0("RightFoot")) / 2 / 100
cmu_thigh = (cL("LeftLeg") + cL("RightLeg")) / 2 * S
cmu_shin = (cL("LeftFoot") + cL("RightFoot")) / 2 * S
k = (cmu_thigh + cmu_shin) / soma_leg

# ---------------- 부위 매핑: SOMA 관절 -> (CMU 관절, CMU 중립 뼈 방향, CMU 중립 보조축, SOMA 로컬 뼈 방향, SOMA 로컬 보조축)
def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)
LEFT = np.array([1.0, 0, 0])
elbow_dir = np.array([0, 0.5, 0.866])                  # CMU 위팔 중립에서 팔꿈치가 굽는 방향 (측정값)
MAP = {}
def local_lat(j):
    return zG1[j].inv().apply(LEFT)
for sn, cn, cdir, sc in (("Hips", "Hips", UP, "Spine1"), ("Spine1", "LowerBack", c["off"][ci["Spine"]], "Spine2"),
                         ("Spine2", "Spine", c["off"][ci["Spine1"]], "Chest"), ("Chest", "Spine1", UP, "Neck1"),
                         ("Neck1", "Neck", c["off"][ci["Neck1"]], "Neck2"), ("Neck2", "Neck1", c["off"][ci["Head"]], "Head"),
                         ("Head", "Head", c["ends"][ci["Head"]], "HeadEnd")):
    MAP[sn] = (cn, unit(cdir), LEFT, unit(off0[si[sc]]), local_lat(si[sn]))
for side, sgn in (("Left", 1.0), ("Right", -1.0)):
    up, fa, hd = (side + x for x in ("Arm", "ForeArm", "Hand"))
    u_w = unit(zP[0, si[fa]] - zP[0, si[up]]); f_w = unit(zP[0, si[hd]] - zP[0, si[fa]])
    n_w = unit(np.cross(u_w, f_w))
    s_up = zG1[si[up]].inv().apply(unit(f_w - u_w * np.dot(f_w, u_w)))
    s_fa = zG1[si[fa]].inv().apply(unit(np.cross(n_w, f_w)))
    s_hd = zG1[si[hd]].inv().apply(zG1[si[fa]].apply(s_fa))
    MAP[up] = (up, unit(c["off"][ci[fa]]), elbow_dir, unit(off0[si[fa]]), s_up)
    MAP[fa] = (fa, unit(c["off"][ci[hd]]), elbow_dir, unit(off0[si[hd]]), s_fa)
    MAP[hd] = (hd, np.array([sgn, 0, 0]), elbow_dir, unit(off0[si[side + "HandMiddle1"]]), s_hd)
    MAP[side + "Leg"] = (side + "UpLeg", unit(c["off"][ci[side + "Leg"]]), LEFT, unit(off0[si[side + "Shin"]]), local_lat(si[side + "Leg"]))
    MAP[side + "Shin"] = (side + "Leg", unit(c["off"][ci[side + "Foot"]]), LEFT, unit(off0[si[side + "Foot"]]), local_lat(si[side + "Shin"]))

def two_axis(b_from, s_from, b_to, s_to):
    s_from = unit(s_from - b_from * np.dot(s_from, b_from)); s_to = unit(s_to - b_to * np.dot(s_to, b_to))
    r, _ = R.align_vectors([b_to, s_to], [b_from, s_from], weights=[10, 1])
    return r

Nrot = {n: two_axis(sb, ss, cd, cs) for n, (cn, cd, cs, sb, ss) in MAP.items()}
trG = {n: cGw[ci[MAP[n][0]]] * Nrot[n] for n in MAP}   # 회전 전달 결과 (전역)

# ---------------- OFFSET (체형)
torso_chain = ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd")
cmu_torso = (sum(cL(n) for n in ("Spine", "Spine1", "Neck1", "Head")) + np.linalg.norm(c["ends"][ci["Head"]])) * S
k_torso = cmu_torso / (sum(L0(n) for n in torso_chain) / 100)
cmu_arm = (cL("LeftForeArm") + cL("RightForeArm") + cL("LeftHand") + cL("RightHand")) / 2 * S
soma_arm = (L0("LeftForeArm") + L0("RightForeArm") + L0("LeftHand") + L0("RightHand")) / 2 / 100
k_arm = cmu_arm / soma_arm
off = off0.copy()
for j, n in enumerate(N):
    if n in ("Root", "Hips"):
        continue
    side_arm = any(n.startswith(p) for p in ("LeftForeArm", "LeftHand", "RightForeArm", "RightHand"))
    legs = any(n.startswith(p) for p in ("LeftToe", "RightToe", "LeftFoot", "RightFoot", "LeftShin", "RightShin", "LeftLeg", "RightLeg"))
    off[j] = off0[j] * (k if legs else k_arm if side_arm else k_torso)
cmu_height = meta["tpose_height_units"] * S
k_width = cmu_height / (zP[0, si["HeadEnd"], 1] / 100)
for n in ("LeftShoulder", "LeftArm", "RightShoulder", "RightArm"):
    j = si[n]; w = zG1[par[j]].apply(off0[j])             # 중립 자세의 월드 벡터 (x = 좌우)
    off[j] = zG1[par[j]].inv().apply(w * [k_width, k_torso, k_torso])
hip_v = np.array([(c["off"][ci["LeftUpLeg"]][0] - c["off"][ci["RightUpLeg"]][0]) / 2,
                  (c["off"][ci["LeftUpLeg"]][1] + c["off"][ci["RightUpLeg"]][1]) / 2,
                  (c["off"][ci["LeftUpLeg"]][2] + c["off"][ci["RightUpLeg"]][2]) / 2]) * S * 100
for side, sgn in (("Left", 1.0), ("Right", -1.0)):
    off[si[side + "Leg"]] = Nrot["Hips"].inv().apply(hip_v * [sgn, 1, 1])
    off[si[side + "Shin"]] = unit(off0[si[side + "Shin"]]) * cmu_thigh * 100
    off[si[side + "Foot"]] = unit(off0[si[side + "Foot"]]) * cmu_shin * 100

# ---------------- 발 목표
flat = {side: [w for w in meta["locks"] if w["side"] == side and w["kind"] == "flat"] for side in ("Left", "Right")}
# 평평한 접지 발목 높이: 리타게터의 발 목표 z = SOMA 발목 z x ratio + (발 오프셋의 z) 가
# K1 이 평평하게 설 때의 발목 높이(발바닥 충돌 구의 최저점)와 같아지게 정한다
cfgdir = os.path.join(args.retargeter, "soma_retargeter", "configs", "ai_sapiens")
rcfg = json.load(open(os.path.join(cfgdir, "soma_to_ai_sapiens_retargeter_config.json")))
scfg = json.load(open(os.path.join(cfgdir, "soma_to_ai_sapiens_target_frame_scaler_config.json")))
ratio = scfg["joint_scales"]["LeftFoot"] * rcfg["model_height"] / scfg["human_height_assumption"]
t_off, q_off = scfg["joint_offsets"]["LeftFoot"]
q_flat = R.from_euler("x", 90, degrees=True) * zG1[si["LeftFoot"]] * R.from_quat(q_off)   # 리타게터(z-up) 좌표
dz = float(q_flat.apply(t_off)[2])
foot_body = next(b_ for b_ in ET.parse(args.k1_mjcf).getroot().iter("body") if b_.get("name") == "left_ankle_roll_link")
k1_ankle = -min(float(g.get("pos").split()[2]) - float(g.get("size").split()[0])
                for g in foot_body.findall("geom") if g.get("class") == "collision" and g.get("type") == "sphere")
H_ankle = (k1_ankle - dz) / ratio
def smooth(u):
    u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)

delta, delta_seg = {}, {}
for side in flat:          # 구간마다 접지 발목이 H_ankle 이 되도록, 구간 사이는 부드럽게 잇는다
    xs, ys, vals = [], [], []
    for w in flat[side]:
        a, z = w["out"]; v = H_ankle - float(np.median(cPw[a:z + 1, ci[side + "Foot"], 1]))
        xs += [a, z]; ys += [v, v]; vals.append(v)
    d = np.interp(np.arange(T), xs, ys)
    for (z, a) in zip(xs[1::2], xs[2::2]):
        u = smooth((np.arange(z, a + 1) - z) / (a - z)); d[z:a + 1] = d[z] + (d[a] - d[z]) * u
    delta[side], delta_seg[side] = d, vals
d_mean = (delta["Left"] + delta["Right"]) / 2

foot_T, foot_G = {}, {}
for side in flat:
    cf, ct = ci[side + "Foot"], ci[side + "ToeBase"]; sf = si[side + "Foot"]
    foot_T[side] = cPw[:, cf] + np.outer(delta[side], UP)
    def heading(f):
        d = cPw[f, ct] - cPw[f, cf]; return np.arctan2(d[0], d[2])
    flat_G = lambda f: R.from_euler("y", heading(f)) * zG1[sf]       # 평평한 SOMA 발 (방향만 CMU)
    ref = flat[side][0]["out"][0]
    base = cGw[cf] * cGw[cf][ref].inv() * flat_G(ref)
    g = [base[f] for f in range(T)]
    for w in flat[side]:
        a, z = w["out"]
        q = flat_G(a) * base[a].inv()
        for f in range(T):
            dist = max(a - f, f - z, 0)
            wt = float(smooth(1 - dist / (args.blend + 1)))
            if wt > 0:
                g[f] = R.from_rotvec(q.as_rotvec() * wt) * g[f]
    foot_G[side] = R.concatenate(g)

# ---------------- 루트와 다리 IK
hips = cPw[:, ci["Hips"]] + np.outer(d_mean, UP)
REACH = 0.99999
need = np.zeros(T)
for side in flat:
    H = hips + trG["Hips"].apply(off[si[side + "Leg"]] / 100)
    reach = (cmu_thigh + cmu_shin) * (REACH - 2e-5)
    v = H - foot_T[side]; d = np.linalg.norm(v, axis=1); h2 = v[:, 0] ** 2 + v[:, 2] ** 2
    nd = np.where(d > reach, v[:, 1] - np.sqrt(np.maximum(reach ** 2 - h2, 0)), 0)
    need = np.maximum(need, nd)
W = 2
drop = uniform_filter1d(maximum_filter1d(need, 2 * W + 1, mode="nearest"), 2 * W + 1, mode="nearest")
assert np.all(drop >= need - 1e-9)
hips[:, 1] -= drop

clamp = 0; G_leg = {}
for side in flat:
    th, sh = si[side + "Leg"], si[side + "Shin"]
    H = hips + trG["Hips"].apply(off[th] / 100)
    gt, gs = [], []
    for f in range(T):
        v = foot_T[side][f] - H[f]; d = np.linalg.norm(v); u = v / d
        if d > (cmu_thigh + cmu_shin) * REACH:
            clamp += 1; d = (cmu_thigh + cmu_shin) * REACH
        # 무릎 방향: CMU 무릎이 hip-ankle 선에서 벗어난 방향 (거의 편 다리는 대퇴 앞방향으로 안정화)
        h0 = cPw[f, ci[side + "UpLeg"]]; kn = cPw[f, ci[side + "Leg"]] - h0; an = cPw[f, ci[side + "Foot"]] - h0
        an = unit(an); p = kn - an * np.dot(kn, an) + 0.005 * cGw[ci[side + "UpLeg"]][f].apply([0, 0, 1.0])
        p = unit(p - u * np.dot(p, u))
        ca = np.clip((cmu_thigh ** 2 + d ** 2 - cmu_shin ** 2) / (2 * cmu_thigh * d), -1, 1)
        K = H[f] + cmu_thigh * (ca * u + np.sqrt(1 - ca ** 2) * p)
        A = H[f] + d * u
        for lst, name, bone in ((gt, side + "Leg", K - H[f]), (gs, side + "Shin", A - K)):
            child = side + ("Shin" if name.endswith("Leg") else "Foot")
            sb = unit(off[si[child]]); ss = MAP[name][4]
            lat = trG[name][f].apply(ss)
            lst.append(two_axis(sb, ss, unit(bone), lat))
    G_leg[side + "Leg"] = R.concatenate(gt); G_leg[side + "Shin"] = R.concatenate(gs)

# ---------------- 전체 로컬 회전
G = [None] * J; loc = [None] * J
zl = [l[0] for l in zloc]
for j in range(J):
    n = N[j]; p = par[j]
    if n == "Root":
        G[j] = R.from_quat(np.tile([0, 0, 0, 1.0], (T, 1)))
    elif n in ("LeftFoot", "RightFoot"):
        G[j] = foot_G[n.replace("Foot", "")]
    elif n in G_leg:
        G[j] = G_leg[n]
    elif n in trG:
        G[j] = trG[n]
    else:
        G[j] = G[p] * zl[j]
    loc[j] = G[j] if p < 0 else G[p].inv() * G[j]

# ---------------- 쓰기
hier = list(h["hier"])
for j in range(J):
    li = h["off_line"][j]; ind = hier[li][:len(hier[li]) - len(hier[li].lstrip())]
    hier[li] = ind + "OFFSET " + " ".join(f"{x:.6f}" for x in off[j])
pos = {si["Root"]: np.zeros((T, 3)), si["Hips"]: hips * 100}
# 위치 채널이 없는 관절의 OFFSET 이 체형을 담는다
assert [j for j in range(J) if any("position" in x for x in h["ch"][j])] == sorted(pos), "템플릿의 위치 채널 배치가 예상과 다름"
bvh.write(args.out, hier, h["ch"], pos, loc, 1 / meta["fps"])

# ---------------- 검증 (출력 파일을 다시 읽어서)
o = bvh.load(args.out); oroot, oloc = bvh.decode(o); oP, oG = bvh.fk(o, oroot, oloc); oP = oP / 100
print(f"출력 {args.out}: 관절 {len(o['names'])}, 프레임 {len(oroot)}, scale {S} m/unit, k {k:.4f}")
print(f"  체형: 대퇴 {cmu_thigh:.4f} m, 정강이 {cmu_shin:.4f} m (SOMA 원래 {L0('LeftShin')/100:.4f}/{L0('LeftFoot')/100:.4f}), 고관절 폭 {2*abs(hip_v[0])/100:.4f} m")
print(f"  어깨 너비 배율 k_width {k_width:.4f} (피험자 키 {cmu_height:.3f} m), 어깨 관절 간격 SOMA {np.linalg.norm(oP[0,si['LeftArm']]-oP[0,si['RightArm']]):.3f} m / CMU {np.linalg.norm(cPw[0,ci['LeftArm']]-cPw[0,ci['RightArm']]):.3f} m")
print(f"  상체 배율 k_torso {k_torso:.4f} (CMU 골반->머리끝 {cmu_torso:.4f} m), k_arm {k_arm:.4f} (CMU 팔 {cmu_arm:.4f} m)")
print(f"  첫 프레임 서 있는 키(HeadEnd 높이) {oP[0, si['HeadEnd'], 1]:.4f} m, CMU 가공본 같은 프레임 머리끝 {((cP[0, ci['Head']] + cG[ci['Head']][0].apply(c['ends'][ci['Head']])) * S)[1]:.4f} m, Hips 높이 SOMA {oP[0, si['Hips'], 1]:.4f} / CMU {cPw[0, ci['Hips'], 1]:.4f}")
print(f"  접지 발목 높이 {H_ankle:.4f} m = (K1 평지 발목 {k1_ankle:.4f} - 오프셋 z {dz:+.4f}) / 비율 {ratio:.4f}; 접지 구간별 높이 보정 (cm) L {[round(v*100,2) for v in delta_seg['Left']]} / R {[round(v*100,2) for v in delta_seg['Right']]}, Hips {d_mean.min()*100:+.2f}..{d_mean.max()*100:+.2f}")
print(f"  루트 높이 낮춤 최대 {drop.max()*1000:.2f} mm (out {drop.argmax()}), 0.5 mm 초과 {int((drop>0.0005).sum())} 프레임; IK 도달 초과 {clamp}")

def ang(a, b):
    a = a / np.linalg.norm(a, axis=1)[:, None]; b = b / np.linalg.norm(b, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))

def seg(P, idx, a, b):
    return P[:, idx[b]] - P[:, idx[a]]

print("\n[방향 오차 SOMA vs CMU (deg): 평균 / 최대]")
pairs = [("대퇴 L", ("LeftLeg", "LeftShin"), ("LeftUpLeg", "LeftLeg")), ("대퇴 R", ("RightLeg", "RightShin"), ("RightUpLeg", "RightLeg")),
         ("정강이 L", ("LeftShin", "LeftFoot"), ("LeftLeg", "LeftFoot")), ("정강이 R", ("RightShin", "RightFoot"), ("RightLeg", "RightFoot")),
         ("위팔 L", ("LeftArm", "LeftForeArm"), ("LeftArm", "LeftForeArm")), ("위팔 R", ("RightArm", "RightForeArm"), ("RightArm", "RightForeArm")),
         ("아래팔 L", ("LeftForeArm", "LeftHand"), ("LeftForeArm", "LeftHand")), ("아래팔 R", ("RightForeArm", "RightHand"), ("RightForeArm", "RightHand")),
         ("몸통 Spine1-2", ("Spine1", "Spine2"), ("LowerBack", "Spine")), ("몸통 Spine2-Chest", ("Spine2", "Chest"), ("Spine", "Spine1")),
         ("목 Neck1-2", ("Neck1", "Neck2"), ("Neck", "Neck1")), ("목 Neck2-Head", ("Neck2", "Head"), ("Neck1", "Head"))]
for nm, a, b in pairs:
    e = ang(seg(oP, si, *a), seg(cPw, ci, *b))
    print(f"  {nm:18s} {e.mean():5.2f} / {e.max():5.2f} (out {e.argmax()})")
hip_s = oP[:, si["LeftLeg"]] - oP[:, si["RightLeg"]]; hip_c = cPw[:, ci["LeftUpLeg"]] - cPw[:, ci["RightUpLeg"]]
sh_s = oP[:, si["LeftArm"]] - oP[:, si["RightArm"]]; sh_c = cPw[:, ci["LeftArm"]] - cPw[:, ci["RightArm"]]
for nm, a, b in (("골반 좌우축", hip_s, hip_c), ("어깨 좌우축", sh_s, sh_c)):
    e = ang(a, b); print(f"  {nm:18s} {e.mean():5.2f} / {e.max():5.2f}")
e = ang(oP[:, si["Chest"]] - oP[:, si["Hips"]], cPw[:, ci["Spine1"]] - cPw[:, ci["Hips"]])
print(f"  {'몸통 Hips->Chest':18s} {e.mean():5.2f} / {e.max():5.2f}")
for side in flat:                                   # 발: 방향(yaw) 오차와 pitch 차
    a = seg(oP, si, side + "Foot", side + "ToeBase"); b = seg(cPw, ci, side + "Foot", side + "ToeBase")
    y = np.degrees(np.angle(np.exp(1j * (np.arctan2(a[:, 0], a[:, 2]) - np.arctan2(b[:, 0], b[:, 2])))))
    p = lambda v: np.degrees(np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2])))
    d = p(a) - p(b)
    print(f"  발 {side:5s} yaw 오차 평균 {np.abs(y).mean():.2f} / 최대 {np.abs(y).max():.2f}; pitch 차 중앙값 {np.median(d):+.2f} (범위 {d.min():+.1f}..{d.max():+.1f}; 중립 발 모양 차이 포함)")
print("\n[접지(flat) 구간 발 고정 (cm)]")
for side in flat:
    for w in flat[side]:
        a, z = w["out"]
        for n in ("Foot", "ToeBase"):
            q = oP[a:z + 1, si[side + n]] * 100
            print(f"  {side:5s} out{a:2d}-{z:2d} {n:7s}: 수평 최대 {np.linalg.norm(q[:,[0,2]]-q[0,[0,2]],axis=1).max():.4f}, 높이 {q[:,1].min():.3f}..{q[:,1].max():.3f}")
for side in flat:
    err = np.linalg.norm(oP[:, si[side + "Foot"]] - foot_T[side], axis=1)
    print(f"  {side} 발목 목표 오차 최대 {err.max()*1000:.3f} mm")
a = np.stack([np.degrees((oloc[j][:-1].inv() * oloc[j][1:]).magnitude()) for j in range(J)], 1)
i, j = np.unravel_index(a.argmax(), a.shape)
print(f"\n프레임당(30 fps) 로컬 회전 최대 {a.max():.1f} deg ({N[j]} out{i+1})")
for sn, cn in (("LeftLeg", "LeftUpLeg"), ("RightLeg", "RightUpLeg"), ("LeftShin", "LeftLeg"), ("RightShin", "RightLeg"), ("LeftFoot", "LeftFoot"), ("RightFoot", "RightFoot")):
    d = np.degrees((cloc[ci[cn]][:-1].inv() * cloc[ci[cn]][1:]).magnitude())
    print(f"  {sn:10s} SOMA {a[:, si[sn]].max():5.1f}  (CMU 가공본 {cn} {d.max():5.1f})")
