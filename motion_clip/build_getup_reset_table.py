"""K1 기상 학습용 리셋 테이블 생성 (Isaac Lab 2.3.0 형식).

실행(호스트, mujoco 있는 ai_sapiens venv 사용, scipy 불필요):
  ai_sapiens/docker/workspace/kick_test/.venv/bin/python -I motion_clip/build_getup_reset_table.py \
      [--diag] [--out PATH]

입력: motion_clip/csv/falldown_{front,side,back}.csv  (root cm, root euler xyz deg, 관절 deg, 열 이름 *_dof)
출력 npz:
  joint_names (J,)       관절 이름 (Isaac에서 이름으로 매칭)
  joint_pos (N,J) rad    URDF 한계 안으로 clip
  root_z (N,) m          충돌체 최저점이 바닥 위 CLEARANCE 가 되도록 보정한 루트 높이
  root_quat_wxyz (N,4)   yaw 제거, Isaac Lab 2.3.0 순서 (w,x,y,z)
  clip_id (N,) 0=front 1=side 2=back_rev ; frame_id (N,) CSV 원본 프레임 인덱스
"""
import argparse, csv, os, re, tempfile
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
URDF_DIR = os.path.abspath(os.path.join(HERE, '../ai_sapiens/ai_sapiens_description'))
URDF = os.path.join(URDF_DIR, 'urdf/k1_rev1/k1.urdf')
CSV = os.path.join(HERE, 'csv')
DEFAULT_OUT = os.path.abspath(os.path.join(
    HERE, '../cyclo_lab/source/cyclo_lab/cyclo_lab/manager_based/locomotion/velocity/config/k1_getup/data/getup_reset_table.npz'))

CLEARANCE = 0.01       # 최저점을 바닥 위 1 cm
SELF_PEN_MAX = 0.01    # 자기 충돌 관통 1 cm 초과 프레임 제외
LIMIT_MARGIN = np.radians(1.0)

# (이름, csv, reverse, 사용 구간 [start,end)) -- 구간은 --diag 결과를 보고 조정 (reports 참고)
CLIPS = [
    ('front', 'falldown_front.csv', False, (0, 60)),
    ('side', 'falldown_side.csv', False, (0, 50)),
    ('back_rev', 'falldown_back.csv', False, (0, 78))  # 디스크의 falldown_back.csv가 이미 누움→기립(=back_rev)이라 뒤집지 않음,
]


def quat_from_euler_xyz(r, p, y):  # Isaac Lab utils/math.py:271-298 와 동일 (w,x,y,z), R = Rz Ry Rx
    cy, sy, cr, sr, cp, sp = np.cos(y/2), np.sin(y/2), np.cos(r/2), np.sin(r/2), np.cos(p/2), np.sin(p/2)
    return np.array([cy*cr*cp + sy*sr*sp, cy*sr*cp - sy*cr*sp, cy*cr*sp + sy*sr*cp, sy*cr*cp - cy*sr*sp])


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_rot(q, v):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]) @ v


def load_model():
    txt = open(URDF).read().replace('package://ai_sapiens_description', URDF_DIR)
    tmp = tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False); tmp.write(txt); tmp.close()
    spec = mujoco.MjSpec.from_file(tmp.name); os.unlink(tmp.name)
    spec.worldbody.bodies[0].add_freejoint(name='root')
    m = spec.compile()
    return m, mujoco.MjData(m)


m, d = load_model()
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
            z = p[2] - abs(Rm[2, 2]) * sz[1] - sz[0]   # Isaac은 cylinder를 capsule로 바꿈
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
    return max([0.0] + [-d.contact[i].dist for i in range(d.ncon)])


def read_csv(path, reverse):
    rows = list(csv.reader(open(path))); hdr = rows[0]
    A = np.array([[float(x) for x in r] for r in rows[1:] if r])
    return hdr, (A[::-1] if reverse else A)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--diag', action='store_true'); ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    print(f'collision geoms: {len(col)}  joints: {len(joint_names)}  (URDF <collision> 개수와 비교용)')
    out = {k: [] for k in ['joint_pos', 'root_z', 'root_quat_wxyz', 'clip_id', 'frame_id']}
    report = []
    for cid, (name, fn, rev, (s, e)) in enumerate(CLIPS):
        hdr, A = read_csv(os.path.join(CSV, fn), rev)
        c = {h: i for i, h in enumerate(hdr)}
        if args.diag:
            s, e = 0, len(A)
            print(f'\n== {name} ({fn}, reverse={rev}, {len(A)} frames)\n idx  rawZ  lift  upright selfpen')
        kept = dropped = 0; lifts = []; drop_ids = []
        for f in range(s, min(e, len(A))):
            a = A[f]
            r, p, y = np.radians([a[c['root_rotateX']], a[c['root_rotateY']], a[c['root_rotateZ']]])
            q = quat_from_euler_xyz(r, p, y)
            fwd = quat_rot(q, np.array([1.0, 0, 0])); yaw = np.arctan2(fwd[1], fwd[0])   # yaw 제거
            if np.hypot(fwd[0], fwd[1]) > 1e-3:
                q = quat_mul(quat_from_euler_xyz(0, 0, -yaw), q)
            jp = np.clip(np.radians([a[c[n + '_dof']] for n in joint_names]), jlo, jhi)
            d.qpos[:] = 0; d.qpos[0:3] = [0, 0, a[c['root_translateZ']] / 100]; d.qpos[3:7] = q; d.qpos[jadr] = jp
            mujoco.mj_kinematics(m, d)
            z0 = lowest_z(); root_z = d.qpos[2] - z0 + CLEARANCE
            pen = self_penetration()
            gz = quat_rot(np.array([q[0], -q[1], -q[2], -q[3]]), np.array([0, 0, -1.0]))[2]  # projected gravity z (body)
            upright = 0.5 * (1 - gz)
            if args.diag:
                print(f' {f:3d} {a[c["root_translateZ"]]/100:5.2f} {(root_z - d.qpos[2])*100:5.1f} {upright:6.2f} {pen*100:6.1f}')
            if pen > SELF_PEN_MAX:
                dropped += 1; drop_ids.append(f); continue
            out['joint_pos'].append(jp); out['root_z'].append(root_z); out['root_quat_wxyz'].append(q)
            out['clip_id'].append(cid); out['frame_id'].append(f)
            lifts.append(root_z - d.qpos[2]); kept += 1
        report.append((name, kept, dropped, max(lifts) if lifts else 0, drop_ids))
    if args.diag:
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, joint_names=np.array(joint_names),
             **{k: np.array(v, dtype=np.int32 if k in ('clip_id', 'frame_id') else np.float32) for k, v in out.items()})
    for name, k, dr, lmax, ids in report:
        print(f'{name:9s} kept {k:3d}  dropped(self-pen>{SELF_PEN_MAX*100:.0f}cm) {dr:3d} {ids}  max root lift {lmax*100:5.1f} cm')
    print('total', len(out['root_z']), '->', args.out)


if __name__ == '__main__':
    main()
