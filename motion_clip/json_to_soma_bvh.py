#!/usr/bin/env python3
"""kjs-motion-clip/v2 (amp_humanoid 15관절, z-up, m, +x 앞) -> SOMA BVH (y-up, cm, +Z 앞)

사용법:
  python3 json_to_soma_bvh.py <soma 예제 BVH 또는 soma_hierarchy.txt> <입력.json> <출력.bvh>
  예) python3 json_to_soma_bvh.py assets/motions/bvh/Neutral_walk_forward_002__A057.bvh kick_right.json kick_right_soma.bvh

- 골격(HIERARCHY)은 예제 BVH를 그대로 복사하고, 예제의 첫 프레임을 '매핑 안 되는 관절'(손가락, 발가락, 눈, 턱, 쇄골)의 자세로 쓴다.
- 매핑: pelvis->Hips, torso->Spine1/Spine2/Chest(1/3씩 분배), head->Neck1/Neck2/Head, upper_arm->Arm, lower_arm->ForeArm,
  hand->Hand, thigh->Leg, shin->Shin, foot->Foot. 각 SOMA 관절의 '중립 자세 회전'에 원본 세그먼트의 월드 회전을 곱한다.
- 루트(Hips) 위치: contacts에서 많이 딛고 있는 발을 바닥에 고정하도록 계산한다.
필요 패키지: numpy, scipy
"""
import sys,json,re,numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

# ---- SOMA BVH utils
def parse_hierarchy(path):
    lines=open(path).read().splitlines()
    end=next(i for i,l in enumerate(lines) if l.strip()=="MOTION")
    hier=lines[:end]
    names,parents,offsets,chans=[],[],[],[];stack=[]
    for l in hier:
        t=l.split()
        if not t: continue
        if t[0] in("ROOT","JOINT"): names.append(t[1]);parents.append(stack[-1] if stack else -1)
        elif t[0]=="{": stack.append(len(names)-1)
        elif t[0]=="}": stack.pop()
        elif t[0]=="OFFSET": offsets.append([float(v) for v in t[1:4]])
        elif t[0]=="CHANNELS": chans.append(t[2:])
    vals=None
    for l in lines[end:]:
        t=l.split()
        if t and re.match(r"^-?\d",t[0]): vals=np.array([float(v) for v in t]);break
    return dict(hier=hier,names=names,parents=parents,offsets=np.array(offsets),chans=chans,frame0=vals)
def split_frame(sk,vals):
    """-> pos (J,3 or None) cm, eul (J,3) deg in channel order"""
    i=0;pos={};rot=[]
    for j,c in enumerate(sk["chans"]):
        v=vals[i:i+len(c)];i+=len(c)
        p=[v[k] for k,n in enumerate(c) if "position" in n];r=[v[k] for k,n in enumerate(c) if "rotation" in n]
        if p: pos[j]=np.array(p)
        rot.append(r)
    assert i==len(vals),(i,len(vals))
    return pos,np.array(rot)
def rot_order(c): return "".join(n[0] for n in c if "rotation" in n)  # e.g. ZYX
def local_rots(sk,eul):
    return [R.from_euler(rot_order(sk["chans"][j]),eul[j],degrees=True) for j in range(len(eul))]
def fk(sk,pos,lr):
    J=len(sk["names"]);gp=np.zeros((J,3));gr=[None]*J
    for j in range(J):
        p=sk["parents"][j];t=pos[j] if j in pos else sk["offsets"][j]
        if p<0: gp[j]=t;gr[j]=lr[j]
        else: gp[j]=gp[p]+gr[p].apply(t);gr[j]=gr[p]*lr[j]
    return gp,gr

# ---- amp_humanoid FK
def amp_fk(d,root,q):
    sk=d["skeleton"];par=sk["parent_indices"];lt=np.array(sk["local_translation"])
    T,J=q.shape[:2];gp=np.zeros((T,J,3));gr=[None]*J
    for j in range(J):
        lr=R.from_quat(q[:,j])
        if par[j]<0: gr[j]=lr;gp[:,j]=root
        else:
            p=par[j];gp[:,j]=gp[:,p]+gr[p].apply(lt[j]);gr[j]=gr[p]*lr
    return gp,gr

# ---- main
HIER,INP,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
sk=parse_hierarchy(HIER);N=sk["names"];ix={n:i for i,n in enumerate(N)};par=sk["parents"];J=len(N)
pos0,eul0=split_frame(sk,sk["frame0"]);lw=local_rots(sk,eul0);gw_p,gw=fk(sk,pos0,lw)
UP=np.array([0,1.,0]);LEFT=np.array([1.,0,0]);FWD=np.array([0,0,1.])
C=R.from_matrix(np.column_stack([FWD,LEFT,UP]))          # amp(x fwd,y left,z up) -> soma
# ---- neutral (amp zero-pose) global rotations for mapped SOMA joints
child={"Hips":"Spine1","Spine1":"Spine2","Spine2":"Chest","Chest":"Neck1","Neck1":"Neck2","Neck2":"Head","Head":"HeadEnd"}
for s in("Left","Right"):
    child.update({f"{s}Arm":f"{s}ForeArm",f"{s}ForeArm":f"{s}Hand",f"{s}Hand":f"{s}HandMiddle1",
                  f"{s}Leg":f"{s}Shin",f"{s}Shin":f"{s}Foot",f"{s}Foot":f"{s}ToeBase"})
lf=gw_p[ix["LeftToeBase"]]-gw_p[ix["LeftFoot"]];drop=-lf[1];hor=np.linalg.norm(lf[[0,2]])
foot_dir=(hor*FWD-drop*UP);foot_dir/=np.linalg.norm(foot_dir)
def target_dir(n):
    if n in("Hips","Spine1","Spine2","Chest","Neck1","Neck2","Head"): return UP
    if n.endswith("Foot"): return foot_dir
    return -UP
Nrot={}
for n,c in child.items():
    j=ix[n];b=sk["offsets"][ix[c]];b=b/np.linalg.norm(b)
    if n=="Hips": s=sk["offsets"][ix["LeftLeg"]]-sk["offsets"][ix["RightLeg"]]
    elif n=="Chest": s=sk["offsets"][ix["LeftShoulder"]]-sk["offsets"][ix["RightShoulder"]]
    elif n in("Spine1","Spine2","Neck1","Neck2","Head"): s=np.array([0,0,1.])
    else: s=gw[j].inv().apply(LEFT)
    s=s-b*np.dot(s,b);s/=np.linalg.norm(s)
    t=target_dir(n);tl=LEFT-t*np.dot(LEFT,t);tl/=np.linalg.norm(tl)
    Nrot[n],_=R.align_vectors([t,tl],[b,s],weights=[10,1])
# ---- amp clip
d=json.load(open(INP));T=d["num_frames"]
_,ga=amp_fk(d,np.array(d["root_translation"]),np.array(d["local_rotation"]))
A={k:i for i,k in enumerate(d["skeleton"]["node_names"])}
M={k:C*ga[i]*C.inv() for k,i in A.items()}               # world-frame segment rotation, identity at amp zero pose
def sl(a,b,w): return R.from_quat([Slerp([0,1],R.concatenate([a[t],b[t]]))([w]).as_quat()[0] for t in range(T)])
seg={"Hips":M["pelvis"],"Spine1":sl(M["pelvis"],M["torso"],1/3),"Spine2":sl(M["pelvis"],M["torso"],2/3),"Chest":M["torso"],
     "Neck1":sl(M["torso"],M["head"],1/3),"Neck2":sl(M["torso"],M["head"],2/3),"Head":M["head"]}
for s,a in(("Left","left"),("Right","right")):
    seg.update({f"{s}Arm":M[f"{a}_upper_arm"],f"{s}ForeArm":M[f"{a}_lower_arm"],f"{s}Hand":M[f"{a}_hand"],
                f"{s}Leg":M[f"{a}_thigh"],f"{s}Shin":M[f"{a}_shin"],f"{s}Foot":M[f"{a}_foot"]})
# ---- per-frame local rotations
LR=np.zeros((T,J,4))
for t in range(T):
    G=[None]*J
    for j in range(J):
        n=N[j];p=par[j]
        G[j]=seg[n][t]*Nrot[n] if n in seg else (lw[j] if p<0 else G[p]*lw[j])
        LR[t,j]=(G[j] if p<0 else G[p].inv()*G[j]).as_quat()
# ---- root translation: pin stance foot (contacts) / both at start
lp=np.array(d["contacts"]["left_foot_planted"]);rp=np.array(d["contacts"]["right_foot_planted"])
stance="LeftFoot" if lp.sum()>=rp.sum() else "RightFoot"
hips=np.zeros((T,3));rel=np.zeros((T,3));toe_rel=np.zeros((T,3))
for t in range(T):
    lr=[R.from_quat(q) for q in LR[t]];gp,_=fk(sk,{ix["Root"]:np.zeros(3),ix["Hips"]:np.zeros(3)},lr)
    rel[t]=gp[ix[stance]];toe_rel[t]=gp[ix[stance.replace("Foot","ToeBase")]]
ground_toe=gw_p[ix["LeftToeBase"]][1]                    # toe-base height when planted in sample (cm)
target=np.array([0.,0.,0.]);target[[0,2]]=rel[0][[0,2]];target[1]=ground_toe+(rel[0][1]-toe_rel[0][1])
hips=target-rel
# ---- write BVH
rows=[]
for t in range(T):
    v=[]
    for j in range(J):
        ch=sk["chans"][j];o=rot_order(ch);e=R.from_quat(LR[t,j]).as_euler(o,degrees=True)
        p={"Root":np.zeros(3),"Hips":hips[t]}.get(N[j]);ei=0
        for c in ch:
            if "position" in c: v.append(p["XYZ".index(c[0])])
            else: v.append(e[ei]);ei+=1
    rows.append(" ".join(f"{x:.6f}" for x in v))
with open(OUT,"w") as f:
    f.write("\n".join(sk["hier"])+"\nMOTION\n");f.write(f"Frames: {T}\nFrame Time: {1/d['fps']:.6f}\n");f.write("\n".join(rows)+"\n")
print("wrote",OUT,"frames",T,"stance",stance,"foot drop/hor",round(drop,2),round(hor,2))
