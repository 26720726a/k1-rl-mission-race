#!/usr/bin/env python3
"""BVH 읽기/쓰기·FK 공용 모듈 (cmu_kick_clean.py, cmu_bvh_to_soma_bvh.py 에서 사용)."""
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


def load(path):
    """-> dict(lines, names, par, off, ch, ends, ft, M)  (M: 프레임 x 채널 원값)"""
    lines = open(path).read().splitlines()
    names, par, off, ch, stack, ends = [], [], [], [], [], {}
    off_line = []
    in_end, last, i = False, None, 0
    while lines[i].strip() != "MOTION":
        t = lines[i].split()
        i += 1
        if not t:
            continue
        if t[0] in ("ROOT", "JOINT"):
            names.append(t[1]); par.append(stack[-1] if stack else -1)
            off.append(None); ch.append(None); off_line.append(None); last = len(names) - 1
        elif t[0] == "End":
            in_end = True
        elif t[0] == "{":
            stack.append(("end", stack[-1]) if in_end else last)
        elif t[0] == "}":
            if isinstance(stack.pop(), tuple):
                in_end = False
        elif t[0] == "OFFSET":
            v = np.array(list(map(float, t[1:4])))
            if in_end:
                ends[stack[-1][1]] = v
            else:
                off[stack[-1]] = v; off_line[stack[-1]] = i - 1
        elif t[0] == "CHANNELS":
            ch[stack[-1]] = t[2:]
    hier = lines[:i]
    n = int(lines[i + 1].split()[1]); ft = float(lines[i + 2].split()[-1])
    M = np.array([[float(v) for v in l.split()] for l in lines[i + 3:] if l.strip()])
    assert len(M) == n, (len(M), n)
    return dict(hier=hier, names=names, par=par, off=np.array(off), ch=ch, ends=ends,
                off_line=off_line, ft=ft, M=M)


def decode(b):
    """-> root positions (T,3) [파일 단위], 로컬 회전 리스트 [J] (각 T개)"""
    c, root, loc = 0, None, []
    for j in range(len(b["names"])):
        ch = b["ch"][j]; v = b["M"][:, c:c + len(ch)]; c += len(ch)
        ri = [k for k, n in enumerate(ch) if "rotation" in n]
        pi = [k for k, n in enumerate(ch) if "position" in n]
        loc.append(R.from_euler("".join(ch[k][0] for k in ri), v[:, ri], degrees=True))
        if b["par"][j] < 0:
            order = ["XYZ".index(ch[k][0]) for k in pi]
            root = np.zeros((len(v), 3)); root[:, order] = v[:, pi]
        elif b["names"][j] == "Hips" and pi:      # SOMA: Root 아래 Hips 도 위치 채널
            order = ["XYZ".index(ch[k][0]) for k in pi]
            hp = np.zeros((len(v), 3)); hp[:, order] = v[:, pi]
            b["hips_local_pos"] = hp
    assert c == b["M"].shape[1]
    return root, loc


def fk(b, root, loc, off=None):
    """-> 관절 전역 위치 (T,J,3), 전역 회전 [J]"""
    off = b["off"] if off is None else off
    T, J = len(root), len(b["names"])
    P = np.zeros((T, J, 3)); G = [None] * J
    for j in range(J):
        p = b["par"][j]
        if p < 0:
            P[:, j] = root; G[j] = loc[j]
        else:
            t = b["hips_local_pos"] if (b["names"][j] == "Hips" and "hips_local_pos" in b) else off[j]
            P[:, j] = P[:, p] + G[p].apply(t); G[j] = G[p] * loc[j]
    return P, G


def write(path, hier, channels, pos_by_joint, loc, frame_time):
    """pos_by_joint: {joint_index: (T,3)} — 위치 채널이 있는 관절."""
    T = len(loc[0]); cols = []
    for j, ch in enumerate(channels):
        order = "".join(n[0] for n in ch if "rotation" in n)
        e = loc[j].as_euler(order, degrees=True).reshape(T, 3); ei = 0
        for n in ch:
            if "position" in n:
                cols.append(pos_by_joint[j][:, "XYZ".index(n[0])])
            else:
                cols.append(e[:, ei]); ei += 1
    M = np.column_stack(cols)
    with open(path, "w") as f:
        f.write("\n".join(hier) + "\nMOTION\n")
        f.write(f"Frames: {T}\nFrame Time: {frame_time:.7f}\n")
        f.write("\n".join(" ".join(f"{x:.6f}" for x in row) for row in M) + "\n")


def rot_slerp(a, b, w):
    """a, b: 단일 Rotation, w: 0..1"""
    return Slerp([0, 1], R.concatenate([a, b]))(w)


def arc(u, v):
    """u 방향을 v 방향으로 보내는 최소 회전"""
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    c = np.cross(u, v); s = np.linalg.norm(c); d = float(np.dot(u, v))
    if s < 1e-12:
        return R.identity()
    return R.from_rotvec(c / s * np.arctan2(s, d))
