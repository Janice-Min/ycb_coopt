"""자연 놓임 자세: 물체를 무작위 자세에서 평면에 떨어뜨려 실제로 멈추는 자세와 그 확률 π를 구한다.

1) 낙하 n번: 무작위 방향, 가장 낮은 점이 바닥 위 2 mm, 작은 회전 속도. 멈출 때까지(최대 drop_time_s).
2) 멈춘 자세의 '아래' 방향(물체 좌표)을 v1 안정 면(objects.pkl의 rest.d)에 붙인다.
3) 면들을 cluster_deg 안이면 같은 자세로 묶는다.
4) 무게중심 높이가 family_mm 안인 자세 = 한 묶음 (원통 옆면, 구처럼 구르는 물체).
5) 묶음을 π 큰 순으로, 묶음마다 대표 자세 family_reps개까지, 누적 π ≥ cum_pi 또는 max_poses개가 될 때까지.
6) 고른 자세의 π를 합 1로 다시 맞춘다.

자세 하나 = dict(d: 책상 쪽 '아래' 단위벡터 (물체 좌표), sigma: 그 방향 지지값, pi, facet, family, h_com_mm, n)
"""
import mujoco
import numpy as np

from coopt.objects import object_snippet, quat_to_mat


def _drop_model(obj, mass, floor_mu):
    asset, body = object_snippet(obj, mass, (floor_mu, 0.005, 0.0001))
    xml = (f'<mujoco><option timestep="0.002" integrator="implicitfast"/>'
           f'<asset>{asset}</asset><worldbody>'
           f'<geom name="floor" type="plane" size="2 2 0.1" friction="{floor_mu} 0.005 0.0001"/>'
           f'{body}</worldbody></mujoco>')
    return mujoco.MjModel.from_xml_string(xml)


def drop_directions(obj, n, rng, mass=0.3, floor_mu=0.8, t_max=3.0):
    """n번 낙하 → 멈춘 자세의 '아래' 방향 (n,3) (물체 좌표)."""
    m = _drop_model(obj, mass, floor_mu)
    d = mujoco.MjData(m)
    pts = obj["hull_pts"]
    out = []
    for _ in range(n):
        mujoco.mj_resetData(m, d)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_mat(q)
        zmin = float((pts @ R.T)[:, 2].min())
        d.qpos[:3] = [0.0, 0.0, -zmin + 0.002]
        d.qpos[3:7] = q
        d.qvel[3:6] = rng.normal(scale=0.5, size=3)
        still = 0
        while d.time < t_max:
            mujoco.mj_step(m, d)
            if np.linalg.norm(d.qvel[:3]) < 2e-3 and np.linalg.norm(d.qvel[3:6]) < 2e-2:
                still += 1
                if still >= 150:
                    break
            else:
                still = 0
        Rf = quat_to_mat(d.qpos[3:7])
        out.append(Rf.T @ np.array([0.0, 0.0, -1.0]))
    return np.array(out)


def natural_poses(obj, nc, rng):
    """물체 하나 → (자세 목록, 진단 dict)."""
    rest = obj.get("rest")
    if rest is None or len(rest["d"]) == 0:
        return [], dict(note="no_rest_facets")
    D, S = rest["d"], rest["sigma"]
    downs = drop_directions(obj, int(nc["n_drops"]), rng, floor_mu=float(nc["floor_friction"]),
                            t_max=float(nc["drop_time_s"]))
    dots = downs @ D.T
    facet = np.argmax(dots, axis=1)
    snap_deg = np.degrees(np.arccos(np.clip(dots[np.arange(len(facet)), facet], -1, 1)))
    counts = np.bincount(facet, minlength=len(D))

    # 면 → 자세 묶기 (cluster_deg)
    cos_c = np.cos(np.radians(nc["cluster_deg"]))
    clusters = []   # [대표 면, 개수, 면 목록]
    for f in np.argsort(counts)[::-1]:
        if counts[f] == 0:
            break
        for c in clusters:
            if D[c[0]] @ D[f] >= cos_c:
                c[1] += int(counts[f])
                c[2].append(int(f))
                break
        else:
            clusters.append([int(f), int(counts[f]), [int(f)]])
    com = obj["com"]
    h_com = {c[0]: float(S[c[0]] - com @ D[c[0]]) for c in clusters}

    # 무게중심 높이로 묶음
    fams = []       # [대표 높이, [cluster...]]
    for c in sorted(clusters, key=lambda c: -c[1]):
        for fm in fams:
            if abs(h_com[c[0]] - fm[0]) * 1000 <= nc["family_mm"]:
                fm[1].append(c)
                break
        else:
            fams.append([h_com[c[0]], [c]])
    n_tot = float(counts.sum())
    fams.sort(key=lambda fm: -sum(c[1] for c in fm[1]))

    poses, cum = [], 0.0
    for fi, (_, cl) in enumerate(fams):
        fam_pi = sum(c[1] for c in cl) / n_tot
        reps = sorted(cl, key=lambda c: -c[1])[: int(nc["family_reps"])]
        rep_n = float(sum(c[1] for c in reps))
        for c in reps:
            if len(poses) >= int(nc["max_poses"]):
                break
            f = c[0]
            poses.append(dict(d=D[f].copy(), sigma=float(S[f]), pi=fam_pi * c[1] / rep_n, facet=f,
                              family=fi, h_com_mm=round(h_com[f] * 1000, 1), n=c[1]))
        cum += fam_pi
        if cum >= nc["cum_pi"] - 1e-9 or len(poses) >= int(nc["max_poses"]):
            break
    tot = sum(p["pi"] for p in poses)
    for p in poses:
        p["pi_raw"] = p["pi"]
        p["pi"] = p["pi"] / tot
    diag = dict(n_drops=int(n_tot), n_clusters=len(clusters), n_families=len(fams),
                covered_pi=round(sum(p["pi_raw"] for p in poses), 3),
                snap_deg_p95=round(float(np.percentile(snap_deg, 95)), 1))
    return poses, diag
