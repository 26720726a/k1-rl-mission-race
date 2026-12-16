#!/usr/bin/env python3
"""CMU 74_06 킥 -> 가공 BVH (CMU 골격 그대로, 30 fps, +x 진행, 시작 루트 xz 원점).

  python cmu_kick_clean.py bvh/cmu/74_06.bvh bvh/cmu_kick_right_clean.bvh

처리 순서 (120 fps 에서 처리 후 30 fps 추출):
  1) 튀는 프레임만 slerp: RightFoot f160~170, RightToeBase f167~175 (로컬 회전, 앞뒤 정상 프레임 사이)
  2) 접지 구간 발 고정 + 다리 2본 IK. 루트 수평은 바꾸지 않고, 다리가 목표에 닿지 않는 프레임만
     루트 높이를 부드럽게 낮춘다
       flat  : 발가락 관절 위치·발/발가락 전역 회전 고정 (미끄럼 0)
       pivot : 발가락 관절 위치만 고정 (뒤꿈치 들림 유지)
  3) f67~f270 자르기, 30 fps (4프레임 간격) 추출, 앞뒤 정지 0.5 s
  4) 루트 진행 방향(f67->f270)을 +x 로, f67 루트 xz 를 원점으로
프레임 번호는 원본 BVH 0-기준 (f0 = 변환자가 넣은 T-pose).
같은 폴더에 <출력>.json (접지 구간·설정)을 함께 쓴다.
다른 클립은 --config <json> 으로 start, end, spikes, locks, kick_frames 를 바꾼다 (없으면 74_06 값).
"""
import argparse, json, os
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation as R
import cmu_bvh as bvh

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--scale", type=float, default=0.069815, help="수치 보고용 m/unit")
ap.add_argument("--config", help="클립별 설정 json (start, end, spikes, locks, kick_frames)")
ap.add_argument("--noflight", help='체공 제거 json (주지 않으면 기존 동작). 키: left_land 왼발 착지(마지막 왼발 flat 시작, 원본 프레임), '
                'right_off 차는 발 발가락 pivot 끝 프레임, short_m 왼발 착지점을 진행 방향 뒤로 당기는 거리(m, --scale 로 환산), '
                'blend_left / blend_right 착지 앞·발 뗀 뒤 보정량 감쇠 프레임. short_m 은 --scale 을 실제 사용할 값으로 주고 쓴다')
args = ap.parse_args()

START, END, PAD_S, FPS_OUT = 67, 270, 0.5, 30
SPIKES = [("RightFoot", 160, 170), ("RightToeBase", 167, 175)]
# (발, 종류, 시작, 끝)  pivot 은 바로 앞 flat 에 이어지거나(attach) 단독
LOCKS = [("Left", "flat", 67, 121), ("Left", "pivot", 122, 126), ("Left", "flat", 161, 270),
         ("Right", "flat", 67, 99), ("Right", "pivot", 100, 102), ("Right", "pivot", 125, 145),
         ("Right", "flat", 219, 270)]
BLEND = 8          # 접지 구간 앞뒤로 보정량을 줄여 가는 프레임 수 (120 fps)
KICK_FRAMES = (168, 170)
if args.config:
    cfg = json.load(open(args.config))
    START, END = cfg["start"], cfg["end"]
    SPIKES = [tuple(x) for x in cfg["spikes"]]
    LOCKS = [tuple(x) for x in cfg["locks"]]
    KICK_FRAMES = tuple(cfg["kick_frames"])

# 체공 제거 옵션: 접지 구간을 늘리되, 발 고정 위치는 원래 구간에서 계산한다
NF = None
POS_SRC = {}            # 늘린 구간 -> 고정 위치를 계산할 원래 구간
BLEND_AT = {}           # (발, 접지 경계 프레임) -> 그 경계의 감쇠 프레임
if args.noflight:
    NF = json.loads(args.noflight)
    iL = max((i for i, s in enumerate(LOCKS) if s[0] == "Left" and s[1] == "flat"), key=lambda i: LOCKS[i][2])
    iR = max((i for i, s in enumerate(LOCKS) if s[0] == "Right" and s[1] == "pivot"), key=lambda i: LOCKS[i][2])
    for i, new in ((iL, ("Left", "flat", NF["left_land"], LOCKS[iL][3])), (iR, ("Right", "pivot", LOCKS[iR][2], NF["right_off"]))):
        POS_SRC[new] = (LOCKS[i][2], LOCKS[i][3])
        LOCKS[i] = new
    BLEND_AT[("Left", NF["left_land"])] = NF.get("blend_left", BLEND)
    BLEND_AT[("Right", NF["right_off"])] = NF.get("blend_right", BLEND)

b = bvh.load(args.inp)
N = b["names"]; ix = {n: i for i, n in enumerate(N)}; par = b["par"]
root, loc = bvh.decode(b)
T = len(root); dt = 1 / 120.0; SC = args.scale
P0, G0 = bvh.fk(b, root, loc)

# ---------------- 1) spike slerp
loc1 = list(loc)
for name, a, z in SPIKES:
    j = ix[name]; q = loc[j].as_quat()
    w = (np.arange(a, z + 1) - (a - 1)) / (z + 1 - (a - 1))
    q[a:z + 1] = bvh.rot_slerp(loc[j][a - 1], loc[j][z + 1], w).as_quat()
    loc1[j] = R.from_quat(q)
P1, G1 = bvh.fk(b, root, loc1)

# ---------------- 2) foot lock targets
def smooth(u):
    u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)

loc2_q = [l.as_quat() for l in loc1]
ik_clamp = 0; ik_max_excess = 0.0; corr = {}; plan = {}
REACH = 0.99999
for side in ("Left", "Right"):
    up, kn, ft, toe = (ix[side + s] for s in ("UpLeg", "Leg", "Foot", "ToeBase"))
    segs = [s for s in LOCKS if s[0] == side]
    flat_frames = np.concatenate([np.arange(a, z + 1) for _, k, a, z in segs if k == "flat"])
    floor_y = float(np.median(P1[flat_frames, toe, 1]))
    # 구간별 목표: {frame: (toe_pos, foot_G, toe_G or None)}
    tgt = {}; last_flat = None
    for _, kind, a, z in segs:
        fr = np.arange(a, z + 1)
        pa, pz = POS_SRC.get((side, kind, a, z), (a, z)); fp_ = np.arange(pa, pz + 1)
        if kind == "flat":
            p = np.median(P1[fp_, toe], axis=0); p[1] = floor_y
            if NF and side == "Left" and (side, kind, a, z) in POS_SRC and NF.get("short_m", 0):
                tv = (root[END] - root[START]) * np.array([1.0, 0, 1.0])
                p = p - tv / np.linalg.norm(tv) * NF["short_m"] / SC
            Rf = G1[ft][fp_].mean(); Rt = G1[toe][fp_].mean()
            for f in fr:
                tgt[f] = (p, Rf, Rt)
            last_flat = (p, Rf, z)
        elif last_flat is not None and last_flat[2] == a - 1:      # flat 에 이어지는 pivot
            p, Rf, zf = last_flat
            D = Rf * G1[ft][zf].inv()
            for f in fr:
                tgt[f] = (p, D * G1[ft][f], None)
        else:                                                      # 단독 pivot
            p = np.median(P1[fp_, toe], axis=0); p[1] = floor_y
            for f in fr:
                tgt[f] = (p, G1[ft][f], None)
    # 보정량 (위치 d, 회전 D) 과 구간 밖 감쇠
    delta = {}
    for f, (p, Rf, Rt) in tgt.items():
        delta[f] = (p - P1[f, toe], Rf * G1[ft][f].inv(), None if Rt is None else Rt * G1[toe][f].inv())
    keys = np.array(sorted(delta)); frames = {}
    for f in range(START, END + 1):
        if f in delta:
            d, D, Dt = delta[f]
        else:
            near = keys[np.abs(keys - f).argmin()]
            w = float(smooth(1 - abs(int(near) - f) / (BLEND_AT.get((side, int(near)), BLEND) + 1)))
            if w <= 0:
                continue
            d0, D0, Dt0 = delta[near]
            d = d0 * w; D = R.from_rotvec(D0.as_rotvec() * w)
            Dt = None if Dt0 is None else R.from_rotvec(Dt0.as_rotvec() * w)
        Rf = D * G1[ft][f]
        toe_p = P1[f, toe] + d
        frames[f] = (toe_p - Rf.apply(b["off"][toe]), Rf, Dt)
    plan[side] = frames
    corr[side] = dict(floor_y_m=floor_y * SC)

# 루트 높이 보정: 두 발 모두 다리 길이 안에 들어오도록 필요한 만큼만, 부드럽게
need = np.zeros(T)
for side, frames in plan.items():
    up, kn, ft = (ix[side + s] for s in ("UpLeg", "Leg", "Foot"))
    reach = (np.linalg.norm(b["off"][kn]) + np.linalg.norm(b["off"][ft])) * (REACH - 2e-5)
    for f, (ankle_T, _, _) in frames.items():
        v = P1[f, up] - ankle_T; h2 = v[0] ** 2 + v[2] ** 2
        if np.linalg.norm(v) > reach:
            need[f] = max(need[f], v[1] - np.sqrt(max(reach ** 2 - h2, 0.0)))
W = 8
mx = maximum_filter1d(need, 2 * W + 1, mode="nearest")
drop = uniform_filter1d(mx, 2 * W + 1, mode="nearest")
assert np.all(drop[START:END + 1] >= need[START:END + 1] - 1e-9)
root2 = root.copy(); root2[:, 1] -= drop
P1 = P1.copy(); P1[:, :, 1] -= drop[:, None]

for side, frames in plan.items():
    up, kn, ft, toe = (ix[side + s] for s in ("UpLeg", "Leg", "Foot", "ToeBase"))
    for f, (ankle_T, Rf, Dt) in frames.items():
        # 2본 IK: 무릎 굽힘을 현재 평면에서 맞추고, 다리 전체를 목표로 회전
        H, K, A = P1[f, up], P1[f, kn], P1[f, ft]
        a_len, b_len = np.linalg.norm(K - H), np.linalg.norm(A - K)
        dist = np.linalg.norm(ankle_T - H)
        reach = a_len + b_len
        if dist > reach * REACH:
            ik_clamp += 1; ik_max_excess = max(ik_max_excess, (dist - reach * REACH) * SC); dist = reach * REACH
        n = np.cross(K - H, A - K); nn = np.linalg.norm(n)
        if nn < 1e-8:
            n = G1[ix["Hips"]][f].apply([1.0, 0, 0]); nn = np.linalg.norm(n)
        n = n / nn
        cur = np.arccos(np.clip(np.dot(K - H, A - K) / (a_len * b_len), -1, 1))      # 현재 굽힘각
        new = np.arccos(np.clip((dist ** 2 - a_len ** 2 - b_len ** 2) / (2 * a_len * b_len), -1, 1))
        Rb = R.from_rotvec(n * (new - cur))
        A1 = K + Rb.apply(A - K)
        S = bvh.arc(A1 - H, ankle_T - H)
        g1 = S * G1[up][f]; g2 = S * Rb * G1[kn][f]
        loc2_q[up][f] = (G1[par[up]][f].inv() * g1).as_quat()
        loc2_q[kn][f] = (g1.inv() * g2).as_quat()
        loc2_q[ft][f] = (g2.inv() * Rf).as_quat()
        Gt = G1[toe][f] if Dt is None else Dt * G1[toe][f]
        if Dt is None:                      # pivot/구간 밖: 발가락 로컬 회전 유지
            pass
        else:
            loc2_q[toe][f] = (Rf.inv() * Gt).as_quat()
loc2 = [R.from_quat(q) for q in loc2_q]
P2, G2 = bvh.fk(b, root2, loc2)
P1 = P1 + np.array([0, 1.0, 0]) * drop[:, None, None]      # 이하 비교용은 낮추기 전

# ---------------- 3,4) cut, align, resample
trav = root[END] - root[START]
heading = np.degrees(np.arctan2(trav[0], trav[2]))          # +z 기준
theta = 90.0 - heading                                      # +x 의 heading = 90
A = R.from_euler("y", theta, degrees=True)
origin = np.array([root[START, 0], 0.0, root[START, 2]])
pad = int(round(PAD_S * FPS_OUT)); step = int(round(120 / FPS_OUT))
src = [START] * pad + list(range(START, END + 1, step)) + [END] * pad
root_out = A.apply(root2[src] - origin)
loc_out = [l[src] for l in loc2]
loc_out[0] = A * loc_out[0]
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
bvh.write(args.out, b["hier"][:], b["ch"], {0: root_out}, loc_out, 1 / FPS_OUT)

def out_index(f):          # 원본 프레임 -> 출력 인덱스 (구간 안, 4프레임 격자)
    return pad + (f - START) / step

windows = []
for side, kind, a, z in LOCKS:
    o = [i for i, f in enumerate(src) if a <= f <= z]
    windows.append(dict(side=side, kind=kind, src=[a, z], out=[o[0], o[-1]] if o else None))   # None: 30 fps 격자에 프레임 없음
E0 = {j: P0[0, j] + G0[j][0].apply(v) for j, v in b["ends"].items()}        # f0 = T-pose
h_units = float(E0[ix["Head"]][1] - min(P0[0, :, 1].min(), min(v[1] for v in E0.values())))
meta = dict(source=os.path.basename(args.inp), tpose_height_units=h_units, start=START, end=END, fps=FPS_OUT, pad_frames=pad,
            src_frames=[int(f) for f in src], yaw_applied_deg=float(theta),
            travel_heading_deg_from_pz=float(heading), locks=windows,
            spikes=[dict(joint=n, src=[a, z]) for n, a, z in SPIKES])
if NF:
    meta["noflight"] = dict(NF, scale=SC)
json.dump(meta, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)

# ---------------- report (m, 1.7 m 스케일)
print(f"입력 {args.inp}  출력 {args.out}  프레임 {len(src)} @ {FPS_OUT} fps ({(len(src)-1)/FPS_OUT:.3f} s)")
print(f"진행 방향 f{START}->f{END}: +z 기준 {heading:.2f} deg, 적용 yaw {theta:.2f} deg, 루트 이동 {np.hypot(trav[0],trav[2])*SC:.3f} m")
for k in KICK_FRAMES:
    d = root[k] - root[START]; h = np.degrees(np.arctan2(d[0], d[2]))
    print(f"  참고: f{START}->f{k} 방향 {h:.2f} deg (+x 와의 차 {(h - heading + 180) % 360 - 180:+.2f} deg)")
print(f"IK 도달 한계 초과 프레임(120 fps, 발별 합) {ik_clamp}, 최대 초과 {ik_max_excess*1000:.2f} mm")
print(f"루트 높이 낮춤: 최대 {drop[START:END+1].max()*SC*1000:.2f} mm (f{drop[START:END+1].argmax()+START}), 0.5 mm 초과 프레임 {int((drop[START:END+1]*SC>0.0005).sum())} / {END-START+1}")
for s, v in corr.items():
    print(f"  {s} 고정 바닥(발가락 관절) 높이 {v['floor_y_m']:.4f} m")

print("\n[접지 구간: 수평 최대 이동 / 높이 범위 (cm), 120 fps]  전 -> 후")
for side, kind, a, z in LOCKS:
    for nm in ("Foot", "ToeBase"):
        j = ix[side + nm]; r = []
        for P in (P0, P2):
            q = P[a:z + 1, j] * SC * 100
            r.append((np.linalg.norm(q[:, [0, 2]] - q[0, [0, 2]], axis=1).max(), np.ptp(q[:, 1])))
        print(f"  {side:5s} {kind:5s} f{a}-{z} {nm:7s}: 수평 {r[0][0]:5.2f} -> {r[1][0]:5.2f} | 높이 {r[0][1]:5.2f} -> {r[1][1]:5.2f}")

print(f"\n[프레임당(1/120 s) 로컬 회전 최대 변화 (deg), f{START}~f{END}]  전 -> 후")
for j, n in enumerate(N):
    if any(s in n for s in ("Finger", "Thumb", "Index")):
        continue
    r = [np.degrees((l[j][START:END].inv() * l[j][START + 1:END + 1]).magnitude()) for l in (loc, loc2)]
    if max(r[0].max(), r[1].max()) > 15 or n.startswith(("Left", "Right")) and ("Leg" in n or "Foot" in n or "Toe" in n):
        print(f"  {n:13s} {r[0].max():6.1f} (f{r[0].argmax()+START+1}) -> {r[1].max():6.1f} (f{r[1].argmax()+START+1}); >30: {int((r[0]>30).sum())} -> {int((r[1]>30).sum())}")

print("\n[킥 부근 오른발 방향 (deg): f67 평평한 발 기준, +x 앞 / yaw 좌+, pitch 위+, roll 왼쪽 올라감+]  전 -> 후")
def foot_ypr(P, G, f):
    j, t = ix["RightFoot"], ix["RightToeBase"]
    d = P[START, t] - P[START, j]; fwd = np.array([d[0], 0, d[2]]); fwd /= np.linalg.norm(fwd)
    Yu = np.array([0, 1.0, 0]); left = np.cross(Yu, fwd)
    D = G[j][f] * G[j][START].inv()
    to_x = lambda v: A.apply(v)                 # +x 정렬 좌표
    fv, lv, uv = (to_x(D.apply(v)) for v in (fwd, left, Yu))
    zup = lambda v: np.array([v[0], -v[2], v[1]])   # (x 앞, y 왼, z 위)
    fv, lv, uv = zup(fv), zup(lv), zup(uv)
    return np.degrees([np.arctan2(fv[1], fv[0]), np.arcsin(np.clip(fv[2], -1, 1)), np.arctan2(lv[2], uv[2])])

def vel_dir(P, j, f, w):
    v = A.apply((P[f + w, j] - P[f - w, j]) * SC / (2 * w * dt))
    return np.degrees(np.arctan2(-v[2], v[0])), np.degrees(np.arctan2(v[1], np.hypot(v[0], v[2]))), np.linalg.norm(v)

for f in KICK_FRAMES:
    a0, a2 = foot_ypr(P0, G0, f), foot_ypr(P2, G2, f)
    print(f"  f{f}: yaw {a0[0]:+7.1f} -> {a2[0]:+7.1f}  pitch {a0[1]:+7.1f} -> {a2[1]:+7.1f}  roll {a0[2]:+7.1f} -> {a2[2]:+7.1f}")
print("\n[발목·발끝 속도 (m/s) 와 +x 대비 방향]  (yaw 좌+, pitch 위+)")
for f in KICK_FRAMES:
    for w in (1, 3, 5):
        for nm, j in (("ankle", ix["RightFoot"]),):
            r0, r2 = vel_dir(P0, j, f, w), vel_dir(P2, j, f, w)
            print(f"  f{f} ±{w} {nm}: 속도 {r0[2]:5.2f} -> {r2[2]:5.2f}  yaw {r0[0]:+6.1f} -> {r2[0]:+6.1f}  pitch {r0[1]:+6.1f} -> {r2[1]:+6.1f}")
W0, W1 = min(KICK_FRAMES) - 21, min(max(KICK_FRAMES) + 30, END + 1)
for w in (1, 5):
    out = []
    for loc_, P, G in ((loc, P0, G0), (loc2, P2, G2)):
        tip = P[:, ix["RightToeBase"]] + G[ix["RightToeBase"]].apply(b["ends"][ix["RightToeBase"]])
        v = np.linalg.norm(tip[2 * w:] - tip[:-2 * w], axis=1) * SC / (2 * w * dt)
        s = v[W0 - w:W1 - w]; out.append((s.max(), s.argmax() + W0))
    print(f"  발끝 ±{w} 최대(f{W0}~{W1-1}): {out[0][0]:.2f} (f{out[0][1]}) -> {out[1][0]:.2f} (f{out[1][1]})")
for w in (5,):
    out = []
    for P in (P0, P2):
        x = P[:, ix["RightFoot"]]
        v = np.linalg.norm(x[2 * w:] - x[:-2 * w], axis=1) * SC / (2 * w * dt)
        s = v[W0 - w:W1 - w]; out.append((s.max(), s.argmax() + W0))
    print(f"  발목 ±{w} 최대(f{W0}~{W1-1}): {out[0][0]:.2f} (f{out[0][1]}) -> {out[1][0]:.2f} (f{out[1][1]})")

print(f"\n[IK 로 바뀐 로컬 회전 최대 (deg, f{START}~f{END})]")
for n in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"):
    d = np.degrees((loc1[ix[n]][START:END + 1].inv() * loc2[ix[n]][START:END + 1]).magnitude())
    print(f"  {n:13s} {d.max():5.2f} (f{d.argmax()+START})")
for side in ("Left", "Right"):
    for n in ("Foot", "ToeBase"):
        d = np.linalg.norm(P2[START:END + 1, ix[side + n]] - P1[START:END + 1, ix[side + n]], axis=1) * SC * 100
        print(f"  {side} {n} 위치 보정 최대 {d.max():.2f} cm (f{d.argmax()+START})")
    low = (P2[START:END + 1, ix[side + 'ToeBase'], 1] * SC - corr[side]['floor_y_m']).min() * 100
    print(f"  {side} 발가락 관절이 고정 바닥보다 내려간 최대 {min(low,0):.2f} cm")

# ---------------- 출력 파일 재확인
c = bvh.load(args.out); r2, l2 = bvh.decode(c); Pc, _ = bvh.fk(c, r2, l2)
ref = A.apply((P2[src] - origin).reshape(-1, 3)).reshape(len(src), -1, 3)
print(f"\n[출력 재읽기] 관절 위치 최대 오차 {np.abs(Pc-ref).max()*SC*1000:.4f} mm, 루트 시작 {np.round(r2[0]*SC,4)}, 끝 {np.round(r2[-1]*SC,4)} (x 앞, y 위, z 오른)")
print(f"  정지 구간 프레임 간 관절 이동 최대: 앞 {np.abs(np.diff(Pc[:pad+1],axis=0)).max()*SC*1000:.4f} mm, 뒤 {np.abs(np.diff(Pc[-pad:],axis=0)).max()*SC*1000:.4f} mm")
print(f"  경계 프레임 간 최대 관절 이동: 앞 {np.linalg.norm(Pc[pad+1]-Pc[pad],axis=1).max()*SC*100:.2f} cm, 뒤 {np.linalg.norm(Pc[-pad]-Pc[-pad-1],axis=1).max()*SC*100:.2f} cm")
for w in windows:
    if w["kind"] == "flat":
        a, z = w["out"]
        for n in ("Foot", "ToeBase"):
            q = Pc[a:z + 1, ix[w["side"] + n]] * SC * 100
            print(f"  30 fps {w['side']} flat out{a}-{z} {n}: 이동 최대 {np.linalg.norm(q-q[0],axis=1).max():.4f} cm")
