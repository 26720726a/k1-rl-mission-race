"""K1 기상 학습용 리셋 테이블 생성.

입력: soma-retargeter K1 CSV (cm, deg, root euler xyz)
출력: getup_reset_table.npz
  joint_names (J,)         : 관절 이름 (Isaac에서 이름으로 매칭)
  joint_pos   (N, J) rad   : 관절 각도 (URDF 한계 안으로 clip)
  root_z      (N,)   m     : 충돌체 최저점이 바닥 위 1 cm가 되도록 보정한 루트 높이
  root_quat_xyzw (N, 4)    : 루트 방향 (yaw 제거, Isaac Lab 3 형식 x,y,z,w)
  clip_id     (N,)         : 0=front, 1=side, 2=back_rev
  frame_id    (N,)
"""
import csv, sys
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

URDF = 'k1.urdf'
CLIPS = [  # (이름, csv, 사용할 프레임 구간 [start, end))
    ('front', 'front.csv', (0, 60)),
    ('side', 'side.csv', (0, 50)),
    ('back_rev', 'falldown_back_rev.csv', (0, 78)),
]
CLEARANCE = 0.01        # 최저점을 바닥 위 1 cm에 둠
SELF_PEN_MAX = 0.01     # 자기 충돌 관통이 1 cm 넘는 프레임은 제외
LIMIT_MARGIN = np.radians(1.0)

spec = mujoco.MjSpec.from_file(URDF)
spec.worldbody.bodies[0].add_freejoint(name='root')
m = spec.compile(); d = mujoco.MjData(m)
col = [g for g in range(m.ngeom) if m.geom_contype[g] == 1]
joint_names = [m.joint(i).name for i in range(1, m.njnt)]
jadr = np.array([m.jnt_qposadr[i] for i in range(1, m.njnt)])
jlo = np.array([m.jnt_range[i][0] for i in range(1, m.njnt)]) + LIMIT_MARGIN
jhi = np.array([m.jnt_range[i][1] for i in range(1, m.njnt)]) - LIMIT_MARGIN


def lowest_z():
    zmin = 1e9
    for g in col:
        t = m.geom_type[g]; p = d.geom_xpos[g]; Rm = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = p[2] - sz[0]
        elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            # Isaac은 cylinder를 capsule로 바꿈(replace_cylinders_with_capsules=True)
            z = p[2] - abs(Rm[2, 2]) * sz[1] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            z = p[2] - np.abs(Rm[2, :]) @ sz[:3]
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]
            z = (m.mesh_vert[a:a + n] @ Rm.T + p)[:, 2].min()
        else:
            continue
        zmin = min(zmin, z)
    return zmin


def self_penetration():
    mujoco.mj_collision(m, d)
    worst = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        worst = max(worst, -c.dist)
    return worst


out = {k: [] for k in ['joint_pos', 'root_z', 'root_quat_xyzw', 'clip_id', 'frame_id']}
report = []
for cid, (name, path, (s, e)) in enumerate(CLIPS):
    rows = list(csv.reader(open(path))); hdr = rows[0]
    A = np.array([list(map(float, r)) for r in rows[1:] if r])
    c = {h: i for i, h in enumerate(hdr)}
    kept = dropped = 0; corr = []
    for f in range(s, min(e, len(A))):
        a = A[f]
        q = R.from_euler('xyz', [a[c['root_rotateX']], a[c['root_rotateY']], a[c['root_rotateZ']]], degrees=True)
        # yaw 제거 (리셋 때 무작위 yaw를 줌): heading을 0으로 돌림
        fwd = q.apply([1, 0, 0]); yaw = np.arctan2(fwd[1], fwd[0])
        if np.hypot(fwd[0], fwd[1]) > 1e-3:
            q = R.from_euler('z', -yaw) * q
        jp = np.clip(np.radians([a[c[n + '_dof']] for n in joint_names]), jlo, jhi)
        d.qpos[:] = 0; d.qpos[0:3] = [0, 0, a[c['root_translateZ']] / 100]
        xyzw = q.as_quat(); d.qpos[3:7] = [xyzw[3], *xyzw[:3]]
        d.qpos[jadr] = jp
        mujoco.mj_kinematics(m, d)
        z0 = lowest_z()
        root_z = d.qpos[2] - z0 + CLEARANCE
        pen = self_penetration()
        if pen > SELF_PEN_MAX:
            dropped += 1; continue
        out['joint_pos'].append(jp); out['root_z'].append(root_z); out['root_quat_xyzw'].append(xyzw)
        out['clip_id'].append(cid); out['frame_id'].append(f)
        corr.append(-z0); kept += 1
    report.append((name, kept, dropped, max(corr) if corr else 0))

np.savez('getup_reset_table.npz', joint_names=np.array(joint_names),
         **{k: np.array(v, dtype=np.float32 if k not in ('clip_id', 'frame_id') else np.int32) for k, v in out.items()})
for name, k, dr, cmax in report:
    print(f'{name:9s} kept {k:3d} dropped(self-pen) {dr:3d}  max root lift {cmax*100:5.1f} cm')
print('total', len(out['root_z']))
