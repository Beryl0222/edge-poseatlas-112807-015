"""等价姿态归约算子。

把同一零件的多个观察位姿按对称群归约为候选组：组内连续分支融合成
一个低残差姿态，仅外观等价的分支在可行性分析之后才按类合并。规划端
在抓取约束下取得仍可行的等价候选；训练端沿公开位姿扰动约定取回伴随
梯度；标定人可按观察索引回溯训练残差。

约定（与 README 一致）：
- 位姿为 (tx,ty,tz,qw,qx,qy,qz)，右手单位四元数，q 与 -q 表示同一旋转。
- 对称群以右乘施加；目标点先乘旋转后加位移：p_world = R p + t。
- 输入先整体标准化（单位化并取最大分量正号），扰动在标准化之后按局部
  旋转 omega 与局部平移 v 表达：R ← R·exp(omega^)，t ← t + R·v。
- 测地角 theta ∈ [0,pi]；单观察残差 = 置信权·theta² + 接触位移残差平方和，
  接触残差比较同一接触点在观察与候选位姿下的世界坐标。
- k_valid：测地病态门限（theta 近 0 的级数切换、theta 近 pi 的分支告警）。
- cut_zone：等价容差（代表元并列、代价并列、法向对准的判据）。

内存：观察按 block 分块处理，瞬时块至多为 block×K×C（观察×对称变换×
握位），不分配全部观察乘全部变换与握位的稠密张量。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy

__all__ = [
    "SymmetryGroup",
    "PoseMerger",
    "GroupResult",
    "Stage",
    "GraspPlan",
    "PullbackResult",
    "qmul",
    "qconj",
    "qnormalize",
    "qrot",
    "qexp",
    "qlog",
    "qmat",
    "skew",
    "right_jacobian_inv",
    "left_jacobian_inv",
    "canonical",
    "standardize",
    "public_tangent",
]

_EZ = numpy.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- 四元数基础

def qmul(a, b):
    """Hamilton 积，(qw,qx,qy,qz)，末维广播。"""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return numpy.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def qconj(q):
    return numpy.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def qnormalize(q):
    return q / numpy.linalg.norm(q, axis=-1, keepdims=True)


def qrot(q, p):
    """用 q 旋转向量 p，前导维度广播。"""
    qv = q[..., 1:]
    t = 2.0 * numpy.cross(qv, p)
    return p + q[..., :1] * t + numpy.cross(qv, t)


def qexp(omega):
    """旋转向量 -> 单位四元数。"""
    omega = numpy.asarray(omega, dtype=numpy.float64)
    theta = numpy.linalg.norm(omega, axis=-1, keepdims=True)
    half = 0.5 * theta
    with numpy.errstate(divide="ignore", invalid="ignore"):
        scale = numpy.where(
            theta > 1e-8, numpy.sin(half) / theta, 0.5 - theta * theta / 48.0
        )
    return numpy.concatenate([numpy.cos(half), scale * omega], axis=-1)


def qlog(q, k_valid):
    """旋转对数（右平凡化）。返回 (u, theta, near_pi)，|u|=theta ∈ [0,pi]。

    双覆盖在内部吸收（w<0 取反）；theta 距 pi 不足 k_valid 时分支不唯一，
    由 near_pi 标出。
    """
    q = numpy.asarray(q, dtype=numpy.float64)
    q = numpy.where(q[..., :1] < 0.0, -q, q)
    w = q[..., 0]
    v = q[..., 1:]
    vn = numpy.linalg.norm(v, axis=-1)
    theta = 2.0 * numpy.arctan2(vn, w)
    small = vn <= k_valid
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio = numpy.where(
            small, 2.0 * (1.0 + vn * vn / 6.0), theta / numpy.maximum(vn, 1e-300)
        )
    near_pi = theta > numpy.pi - k_valid
    return ratio[..., None] * v, theta, near_pi


def qmat(q):
    """单位四元数 -> 旋转矩阵。"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return numpy.stack(
        [
            numpy.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            numpy.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            numpy.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def skew(a):
    """向量 -> 叉乘矩阵 [a]×。"""
    zero = numpy.zeros_like(a[..., 0])
    return numpy.stack(
        [
            numpy.stack([zero, -a[..., 2], a[..., 1]], axis=-1),
            numpy.stack([a[..., 2], zero, -a[..., 0]], axis=-1),
            numpy.stack([-a[..., 1], a[..., 0], zero], axis=-1),
        ],
        axis=-2,
    )


def right_jacobian_inv(u, k_valid):
    """SO(3) 右雅可比的逆 J_r^{-1}(u)，theta<=k_valid 走级数。"""
    theta = numpy.linalg.norm(u, axis=-1)
    big_u = skew(u)
    u2 = numpy.matmul(big_u, big_u)
    small = theta <= k_valid
    half = 0.5 * theta
    with numpy.errstate(divide="ignore", invalid="ignore"):
        b_full = (1.0 - half / numpy.tan(half)) / numpy.maximum(theta * theta, 1e-300)
    b = numpy.where(small, 1.0 / 12.0 + theta * theta / 720.0, b_full)
    return numpy.eye(3) + 0.5 * big_u + b[..., None, None] * u2


def left_jacobian_inv(u, k_valid):
    """SO(3) 左雅可比的逆 J_l^{-1}(u) = J_r^{-1}(-u)。"""
    return right_jacobian_inv(-u, k_valid)


def canonical(q):
    """稳定展示符号：绝对值最大的分量取正号。"""
    idx = numpy.argmax(numpy.abs(q), axis=-1, keepdims=True)
    val = numpy.take_along_axis(q, idx, axis=-1)
    return q * numpy.where(val < 0.0, -1.0, 1.0)


def standardize(pose):
    """输入整体标准化：平移照抄，四元数单位化并取展示符号。"""
    pose = numpy.asarray(pose, dtype=numpy.float64)
    if pose.ndim < 1 or pose.shape[-1] != 7:
        raise ValueError("位姿应为 (…,7)：tx,ty,tz,qw,qx,qy,qz")
    return pose[..., :3].copy(), canonical(qnormalize(pose[..., 3:]))


def public_tangent(ref_pose, pose, k_valid=1e-9):
    """公开位姿扰动约定下的输出切向量。

    tau = (log(R_ref^{-1} R), R_ref^{-1} (t - t_ref))；在 ref 处为零，
    对 (omega, v) 扰动的微分为恒等。
    """
    qrel = qmul(qconj(numpy.asarray(ref_pose)[3:]), numpy.asarray(pose)[3:])
    u, _, _ = qlog(qrel, k_valid)
    v = qrot(qconj(numpy.asarray(ref_pose)[3:]), numpy.asarray(pose)[:3] - numpy.asarray(ref_pose)[:3])
    return numpy.concatenate([u, v])


# ---------------------------------------------------------------- 对称群

class SymmetryGroup:
    """零件局部对称群：右乘施加的单位四元数有限群。"""

    def __init__(self, quats, tol=1e-6):
        q = numpy.asarray(quats, dtype=numpy.float64)
        if q.ndim != 2 or q.shape[1] != 4 or len(q) == 0:
            raise ValueError("对称群应为 (K,4) 四元数表")
        nrm = numpy.linalg.norm(q, axis=-1)
        if numpy.any(nrm <= 0.0):
            raise ValueError("对称群存在零模四元数")
        q = canonical(q / nrm[:, None])
        for i in range(len(q)):
            for j in range(i):
                if numpy.linalg.norm(q[i] - q[j]) < tol:
                    raise ValueError(f"对称元素重复：{j} 与 {i}")
        size = len(q)
        table = numpy.zeros((size, size), dtype=numpy.int64)
        for a in range(size):
            for b in range(size):
                prod = canonical(qmul(q[a], q[b]))
                dist = numpy.linalg.norm(q - prod, axis=-1)
                c = int(numpy.argmin(dist))
                if dist[c] > tol:
                    raise ValueError("对称群不封闭，无法构成有限群")
                table[a, b] = c
        self.quats = q
        self.table = table
        self.size = size

    def shifts(self, q):
        """q⊗s_j 的全部对称副本，q (…,4) -> (…,K,4)。"""
        return qmul(q[..., None, :], self.quats)

    def align(self, q, cut_zone):
        """规范代表元：取 |qw| 最大的右乘位移（并列取最前排位并标记）。

        返回 (rep, jstar, cell_amb)：rep 为代表元四元数，jstar 为位移排位，
        cell_amb 表示是否落在基本域边界 cut_zone 内（代表元不连续）。
        """
        sh = self.shifts(q)
        key = numpy.abs(sh[..., 0])
        jstar = numpy.argmax(key, axis=-1)
        rep = numpy.take_along_axis(sh, jstar[..., None, None], axis=-2)[..., 0, :]
        maxk = numpy.take_along_axis(key, jstar[..., None], axis=-1)
        near = key >= maxk - cut_zone
        numpy.put_along_axis(near, jstar[..., None], False, axis=-1)
        return rep, jstar, near.any(axis=-1)


# ---------------------------------------------------------------- 结果结构

@dataclass
class GroupResult:
    """一个候选组：连续分支融合出的低残差姿态及其证据。"""

    index: int
    pose: numpy.ndarray          # (7,)，融合姿态（未取展示符号）
    cost: float                  # 组代价 = rot_cost + contact_cost
    rot_cost: float              # Σ 置信权·theta²
    contact_cost: float          # Σ 接触位移残差平方
    weight: float                # 组内置信权和
    members: int                 # 组内分支数
    feasible: bool               # 融合姿态在阶段约束下可行
    grad_valid: bool             # 该分支可产生可靠梯度
    ambiguity: dict              # 二义性证据（near_pi/degenerate/cell/…）
    contact_world: numpy.ndarray  # (C,3) 独立接触点的实际世界位置


@dataclass
class Stage:
    """一次 project 的快照：训练端取损失与伴随的凭据。"""

    name: str
    groups: list
    train_group: int             # 训练分支（可靠组中代价最小、并列取最小组号）
    train_reliable: bool
    display: dict | None         # 稳定展示值与并列代价证据
    residuals: numpy.ndarray     # (N,3) 训练残差按观察索引回溯：旋转/接触/合计
    weights: numpy.ndarray       # 观测权重（回显）
    constraints: dict            # 所用约束（回显）
    normal: numpy.ndarray | None
    ambiguity: dict
    fused_q: numpy.ndarray = field(repr=False)   # (K,4) 快照
    fused_t: numpy.ndarray = field(repr=False)   # (K,3) 快照


@dataclass
class GraspPlan:
    """规划端结果：可行等价候选、稳定展示值与并列代价证据。"""

    constraint: str
    candidates: list             # 每项含 kind(fused/member)/pose/cost/feasible/contact_world/ambiguity
    selected: int | None         # candidates 下标；无可行候选时为 None
    display: dict | None         # 稳定展示值与并列代价证据
    weights: numpy.ndarray
    constraints: dict
    normal: numpy.ndarray | None


@dataclass
class PullbackResult:
    """伴随结果：对标准化后输入的局部扰动 (omega,v) 与置信度的梯度。"""

    stage: str
    train_group: int
    grad_pose: numpy.ndarray     # (N,6)，每观察局部 (omega, v)
    grad_conf: numpy.ndarray     # (N,)
    grad_valid: bool
    weights: numpy.ndarray
    constraints: dict


# ---------------------------------------------------------------- 归约算子

class PoseMerger:
    """等价姿态归约算子。

    用法与采集事件一致：observe 分块送入观察，project 归约并记录阶段，
    grasp 在指定约束下重判可行方向，restrict 切换当前约束集，pullback
    对已记录阶段的旧损失发起伴随。
    """

    def __init__(
        self,
        symmetric,
        contacts,
        allowed,
        *,
        k_valid,
        cut_zone,
        normal=None,
        block=1024,
        newton_tol=1e-13,
        max_iter=64,
    ):
        self.sym = symmetric if isinstance(symmetric, SymmetryGroup) else SymmetryGroup(symmetric)
        contacts = numpy.asarray(contacts, dtype=numpy.float64)
        if contacts.ndim != 2 or contacts.shape[1] != 3 or len(contacts) == 0:
            raise ValueError("接触点应为 (C,3) 且至少一点")
        self.contacts = contacts
        self.allowed = {}
        for name, planes in allowed.items():
            pl = numpy.asarray(planes, dtype=numpy.float64).reshape(-1, 4)
            nrm = numpy.linalg.norm(pl[:, :3], axis=-1)
            if numpy.any(nrm <= 0.0):
                raise ValueError(f"约束集 {name} 存在零法向")
            self.allowed[name] = pl / nrm[:, None]  # 平面偏移量随法向单位化，保留正负号
        if k_valid <= 0.0 or cut_zone <= 0.0:
            raise ValueError("k_valid 与 cut_zone 需为正")
        self.k_valid = float(k_valid)
        self.cut_zone = float(cut_zone)
        self.normal = self._unit_normal(normal)
        if int(block) < 1:
            raise ValueError("block 需为正整数")
        self.block = int(block)
        self.newton_tol = float(newton_tol)
        self.max_iter = int(max_iter)
        self._t = numpy.zeros((0, 3))
        self._q = numpy.zeros((0, 4))
        self._w = numpy.zeros(0)
        self.stages = {}
        self._plans = {}
        self._fusion = None
        self._active = None
        self.stats = {"max_block_obs": 0}

    # ---------------------------- 输入

    @staticmethod
    def _unit_normal(normal):
        if normal is None:
            return None
        normal = numpy.asarray(normal, dtype=numpy.float64).reshape(3)
        nrm = numpy.linalg.norm(normal)
        if nrm <= 0.0:
            raise ValueError("接近方向 normal 为零向量")
        return normal / nrm

    def observe(self, pose, conf):
        """送入一块观察：pose (n,7)，conf (n,)。返回自身便于链式。"""
        t, q = standardize(pose)
        w = numpy.asarray(conf, dtype=numpy.float64).reshape(-1)
        if len(w) != len(t):
            raise ValueError("置信度与观察数不符")
        if not (numpy.all(numpy.isfinite(t)) and numpy.all(numpy.isfinite(q)) and numpy.all(numpy.isfinite(w))):
            raise ValueError("观察含非有限值")
        if numpy.any(w < 0.0):
            raise ValueError("置信度需非负")
        self._t = numpy.concatenate([self._t, t])
        self._q = numpy.concatenate([self._q, q])
        self._w = numpy.concatenate([self._w, w])
        self.stages.clear()
        self._plans.clear()
        self._fusion = None
        return self

    @property
    def n_obs(self):
        return len(self._w)

    def _blocks(self):
        for qs in range(0, self.n_obs, self.block):
            qe = min(qs + self.block, self.n_obs)
            self.stats["max_block_obs"] = max(self.stats["max_block_obs"], qe - qs)
            yield qs, qe

    def _aligned(self, qs, qe):
        """块内观察的组对齐旋转 (n,K,4)、代表元排位与基本域边界标记。"""
        rep, jstar, amb = self.sym.align(self._q[qs:qe], self.cut_zone)
        aligned = qmul(rep[:, None, :], self.sym.quats[None, :, :])
        return aligned, jstar, amb

    # ---------------------------- 归约（分块扫描，不分配稠密张量）

    def _means(self):
        """第一遍：组内累积（符号对齐的加权四元数和、平移加权和）。"""
        size = self.sym.size
        quatsum = numpy.zeros((size, 4))
        ref = None
        amb_cell = numpy.zeros(self.n_obs, dtype=bool)
        degen = []
        wsum = 0.0
        tsum = numpy.zeros(3)
        for qs, qe in self._blocks():
            aligned, _, amb = self._aligned(qs, qe)
            amb_cell[qs:qe] = amb
            if ref is None:
                ref = aligned[0].copy()
            dot = numpy.einsum("nkg,kg->nk", aligned, ref)
            sign = numpy.where(dot < 0.0, -1.0, 1.0)
            dg = numpy.abs(dot) <= self.k_valid
            if dg.any():
                # 双覆盖中点：对齐退化，按展示符号约定取号并记录二义性
                idx = numpy.argmax(numpy.abs(aligned), axis=-1)
                can = numpy.take_along_axis(aligned, idx[..., None], axis=-1)[..., 0]
                can = numpy.where(can < 0.0, -1.0, 1.0)
                sign = numpy.where(dg, can, sign)
                degen.extend((int(qs + i), int(g)) for i, g in numpy.argwhere(dg))
            w = self._w[qs:qe]
            quatsum += numpy.einsum("nk,nkg->kg", w[:, None] * sign, aligned)
            tsum += numpy.einsum("n,ni->i", w, self._t[qs:qe])
            wsum += float(w.sum())
        nq = numpy.linalg.norm(quatsum, axis=-1, keepdims=True)
        q0 = numpy.where(nq > 1e-12, quatsum / numpy.maximum(nq, 1e-300), ref)
        base = tsum / wsum if wsum > 0.0 else tsum / max(self.n_obs, 1)
        t0 = numpy.broadcast_to(base, (size, 3)).copy()
        info = {"amb_cell": amb_cell, "degen": degen, "wsum": wsum, "nmem": self.n_obs}
        return q0, t0, info

    def _fh(self, qg, tg):
        """驻点方程 F 与其对公开扰动 (omega,v) 的精确雅可比（逐组）。

        F 即组代价在公开位姿扰动坐标下的梯度：
          F_w = -2Σ w_i u_i - 2Σ A_c^T γ_ic
          F_v =  2Σ R^T γ_ic
        其中 u_i = log(R^T R_i)，A_c = R[p_c]×，γ_ic = R p_c + t - b_ic。
        """
        size = self.sym.size
        F = numpy.zeros((size, 6))
        H = numpy.zeros((size, 6, 6))
        Rm = qmat(qg)
        P = skew(self.contacts)
        A = numpy.einsum("kim,cmj->kcij", Rm, P)          # R[p]×
        pw = qrot(qg[:, None, :], self.contacts[None, :, :]) + tg[:, None, :]
        for qs, qe in self._blocks():
            aligned, _, _ = self._aligned(qs, qe)
            qrel = qmul(qconj(qg)[None, :, :], aligned)
            u, _, _ = qlog(qrel, self.k_valid)            # (n,K,3)
            Jl = left_jacobian_inv(u, self.k_valid)       # d u / d（左乘扰动）
            b = qrot(aligned[:, :, None, :], self.contacts[None, None, :, :])
            b = b + self._t[qs:qe][:, None, None, :]
            gamma = pw[None] - b                          # (n,K,C,3)
            w = self._w[qs:qe]
            F[:, :3] += -2.0 * numpy.einsum("n,nka->ka", w, u)
            F[:, :3] += -2.0 * numpy.einsum("kcba,nkcb->ka", A, gamma)
            F[:, 3:] += 2.0 * numpy.einsum("kba,nkcb->ka", Rm, gamma)
            rtg = numpy.einsum("kba,nkcb->nkca", Rm, gamma)   # R^T γ
            skg = skew(rtg)
            H[:, :3, :3] += 2.0 * numpy.einsum("n,nkab->kab", w, Jl)
            H[:, :3, :3] += 2.0 * (
                numpy.einsum("cab,nkcbd->kad", P, skg)
                + (qe - qs) * numpy.einsum("kcba,kcbd->kad", A, A)
            )
            H[:, :3, 3:] += -2.0 * (qe - qs) * numpy.einsum("kcba,kbd->kad", A, Rm)
            H[:, 3:, :3] += 2.0 * (
                numpy.einsum("nkcab->kab", skg) - (qe - qs) * P.sum(axis=0)
            )
            H[:, 3:, 3:] += 2.0 * (qe - qs) * len(self.contacts) * numpy.eye(3)
        return F, H

    def _newton(self, q0, t0):
        """以精确牛顿把每组融合为组代价的驻点（低残差姿态）。"""
        q = q0.copy()
        t = t0.copy()
        size = len(q)
        conv = numpy.zeros(size, dtype=bool)
        hsing = numpy.zeros(size, dtype=bool)
        for _ in range(self.max_iter):
            F, H = self._fh(q, t)
            delta = numpy.zeros((size, 6))
            for k in range(size):
                try:
                    delta[k] = numpy.linalg.solve(H[k], -F[k])
                except numpy.linalg.LinAlgError:
                    delta[k] = numpy.linalg.lstsq(H[k], -F[k], rcond=None)[0]
                    hsing[k] = True
            step = numpy.linalg.norm(delta[:, :3], axis=-1)
            big = step > 0.5
            if big.any():
                delta[big] *= (0.5 / step[big])[:, None]
            t = t + qrot(q, delta[:, 3:])
            q = qnormalize(qmul(q, qexp(delta[:, :3])))
            conv = numpy.abs(delta).max(axis=-1) <= self.newton_tol
            if conv.all():
                break
        return q, t, conv, hsing

    def _evaluate(self, qg, tg):
        """第二遍：逐组代价（旋转/接触分列）与近 pi 分支告警。"""
        size = len(qg)
        rot = numpy.zeros(size)
        con = numpy.zeros(size)
        near_pi = numpy.zeros(size, dtype=bool)
        pw = qrot(qg[:, None, :], self.contacts[None, :, :]) + tg[:, None, :]
        for qs, qe in self._blocks():
            aligned, _, _ = self._aligned(qs, qe)
            qrel = qmul(qconj(qg)[None, :, :], aligned)
            _, theta, npi = qlog(qrel, self.k_valid)
            b = qrot(aligned[:, :, None, :], self.contacts[None, None, :, :])
            b = b + self._t[qs:qe][:, None, None, :]
            gamma = pw[None] - b
            rot += numpy.einsum("n,nk->k", self._w[qs:qe], theta ** 2)
            con += numpy.einsum("nkca->k", gamma ** 2)
            near_pi |= npi.any(axis=0)
        return rot, con, near_pi

    def _residuals(self, qg, tg, g):
        """训练残差按观察索引回溯：每观察的旋转/接触分列。"""
        out = numpy.zeros((self.n_obs, 2))
        pw = qrot(qg[None, :], self.contacts) + tg[None, :]
        for qs, qe in self._blocks():
            aligned, _, _ = self._aligned(qs, qe)
            ag = aligned[:, g]
            qrel = qmul(qconj(qg)[None, :], ag)
            _, theta, _ = qlog(qrel, self.k_valid)
            b = qrot(ag[:, None, :], self.contacts[None, :, :])
            b = b + self._t[qs:qe][:, None, :]
            gamma = pw - b
            out[qs:qe, 0] = self._w[qs:qe] * theta ** 2
            out[qs:qe, 1] = numpy.einsum("nca->n", gamma ** 2)
        return out

    # ---------------------------- 可行性

    def _feasible(self, q, t, planes, normal):
        """位姿 (M,4)/(M,3) 的可行性：所有必须接触点满足 n·p>=d，法向可选。"""
        pw = qrot(q[:, None, :], self.contacts[None, :, :]) + t[:, None, :]
        ok = numpy.ones(len(q), dtype=bool)
        if len(planes):
            d = numpy.einsum("pa,mca->mpc", planes[:, :3], pw)
            ok &= (d >= planes[:, 3][None, :, None] - 1e-12).all(axis=(1, 2))
        if normal is not None:
            z = qrot(q, _EZ)
            ok &= numpy.einsum("ma,a->m", z, normal) >= 1.0 - self.cut_zone
        return ok

    def _member_scan(self, qg, tg, planes, normal):
        """逐组扫描仍可行的等价候选（成员位姿），按成员残差取最优。"""
        size = len(qg)
        best_res = numpy.full(size, numpy.inf)
        best_obs = numpy.full(size, -1, dtype=numpy.int64)
        best_pose = numpy.zeros((size, 7))
        count = numpy.zeros(size, dtype=numpy.int64)
        pw = qrot(qg[:, None, :], self.contacts[None, :, :]) + tg[:, None, :]
        for qs, qe in self._blocks():
            aligned, _, _ = self._aligned(qs, qe)
            n = qe - qs
            b = qrot(aligned[:, :, None, :], self.contacts[None, None, :, :])
            b = b + self._t[qs:qe][:, None, None, :]      # (n,K,C,3)
            ok = numpy.ones((n, size), dtype=bool)
            if len(planes):
                d = numpy.einsum("pa,nkca->npkc", planes[:, :3], b)
                ok &= (d >= planes[:, 3][None, :, None, None] - 1e-12).all(axis=(1, 3))
            if normal is not None:
                z = qrot(aligned, _EZ)
                ok &= numpy.einsum("nka,a->nk", z, normal) >= 1.0 - self.cut_zone
            count += ok.sum(axis=0)
            if not ok.any():
                continue
            qrel = qmul(qconj(qg)[None, :, :], aligned)
            _, theta, _ = qlog(qrel, self.k_valid)
            gamma = pw[None] - b
            res = self._w[qs:qe][:, None] * theta ** 2 + numpy.einsum("nkca->nk", gamma ** 2)
            res = numpy.where(ok, res, numpy.inf)
            for g in range(size):
                i = int(numpy.argmin(res[:, g]))
                if res[i, g] < best_res[g]:
                    best_res[g] = res[i, g]
                    best_obs[g] = qs + i
                    best_pose[g, :3] = self._t[qs + i]
                    best_pose[g, 3:] = aligned[i, g]
        return {"res": best_res, "obs": best_obs, "pose": best_pose, "count": count}

    # ---------------------------- 事件接口

    def project(self, name, *, normal=None):
        """归约观察并以 name 约束集记录阶段快照。"""
        if self.n_obs == 0:
            raise ValueError("尚未 observe")
        planes = self._planes(name)
        normal = self._normal(normal)
        q0, t0, info = self._means()
        q, t, conv, hsing = self._newton(q0, t0)
        rot, con, near_pi = self._evaluate(q, t)
        pw = qrot(q[:, None, :], self.contacts[None, :, :]) + t[:, None, :]
        feas = self._feasible(q, t, planes, normal)
        cell_any = bool(info["amb_cell"].any())
        degen_groups = sorted({g for _, g in info["degen"]})
        groups = []
        for g in range(self.sym.size):
            ambiguity = {
                "near_pi": bool(near_pi[g]),
                "degenerate": g in degen_groups,
                "cell": cell_any,
                "hessian_singular": bool(hsing[g]),
                "converged": bool(conv[g]),
            }
            grad_valid = (
                conv[g]
                and not hsing[g]
                and not cell_any
                and g not in degen_groups
                and not near_pi[g]
            )
            groups.append(
                GroupResult(
                    index=g,
                    pose=numpy.concatenate([t[g], q[g]]),
                    cost=float(rot[g] + con[g]),
                    rot_cost=float(rot[g]),
                    contact_cost=float(con[g]),
                    weight=float(info["wsum"]),
                    members=int(info["nmem"]),
                    feasible=bool(feas[g]),
                    grad_valid=bool(grad_valid),
                    ambiguity=ambiguity,
                    contact_world=pw[g].copy(),
                )
            )
        self._fusion = {"q": q, "t": t, "rot": rot, "con": con, "groups": groups}
        # 训练分支：可产生可靠梯度的唯一分支；代价在等价容差内并列时取最小
        # 组号，该约定与展示次序无关
        reliable = [g for g in groups if g.grad_valid]
        pool = reliable if reliable else groups
        cmin = min(g.cost for g in pool)
        train_group = min(g.index for g in pool if g.cost <= cmin + self.cut_zone)
        plan = self.grasp(name, normal=normal)
        res = self._residuals(q[train_group], t[train_group], train_group)
        stage = Stage(
            name=name,
            groups=groups,
            train_group=train_group,
            train_reliable=bool(reliable),
            display=plan.display,
            residuals=numpy.concatenate([res, res.sum(axis=1, keepdims=True)], axis=1),
            weights=self._w.copy(),
            constraints={"name": name, "planes": planes.copy()},
            normal=normal,
            ambiguity={
                "cell_obs": numpy.flatnonzero(info["amb_cell"]),
                "degenerate": list(info["degen"]),
            },
            fused_q=q.copy(),
            fused_t=t.copy(),
        )
        self.stages[name] = stage
        return stage

    def grasp(self, name=None, *, normal=None):
        """规划端：在指定（或当前）约束集下重判可实际进入的方向。"""
        if self._fusion is None:
            raise ValueError("尚未 project")
        name = name or self._active
        if name is None:
            raise ValueError("未指定约束集")
        normal = self._normal(normal)
        key = (name, None if normal is None else normal.tobytes())
        if key not in self._plans:
            self._plans[key] = self._compute_plan(name, normal)
        return self._plans[key]

    def restrict(self, name):
        """夹具临时收紧：切换当前约束集，旧阶段快照保留可伴随。"""
        self._planes(name)
        self._active = name

    def _compute_plan(self, name, normal):
        planes = self._planes(name)
        fz = self._fusion
        q, t, groups = fz["q"], fz["t"], fz["groups"]
        size = len(q)
        pw = qrot(q[:, None, :], self.contacts[None, :, :]) + t[:, None, :]
        feas = self._feasible(q, t, planes, normal)
        scan = self._member_scan(q, t, planes, normal)
        # 合成跨越抓取限制的组：为仍可行的等价成员补算精确组代价
        fallback = [g for g in range(size) if not feas[g] and scan["count"][g] > 0]
        fb_cost = {}
        if fallback:
            q2, t2 = q.copy(), t.copy()
            for g in fallback:
                q2[g] = scan["pose"][g][3:]
                t2[g] = scan["pose"][g][:3]
            rot2, con2, _ = self._evaluate(q2, t2)
            for g in fallback:
                fb_cost[g] = float(rot2[g] + con2[g])
        candidates = []
        for g in range(size):
            candidates.append(
                {
                    "kind": "fused",
                    "group": g,
                    "member": None,
                    "pose": numpy.concatenate([t[g], q[g]]),
                    "cost": float(fz["rot"][g] + fz["con"][g]),
                    "residual": 0.0,
                    "feasible": bool(feas[g]),
                    "contact_world": pw[g].copy(),
                    "ambiguity": groups[g].ambiguity,
                }
            )
            if g in fallback:
                mp = scan["pose"][g]
                candidates.append(
                    {
                        "kind": "member",
                        "group": g,
                        "member": int(scan["obs"][g]),
                        "pose": mp.copy(),
                        "cost": fb_cost[g],
                        "residual": float(scan["res"][g]),
                        "feasible": True,
                        "contact_world": qrot(mp[3:], self.contacts) + mp[:3],
                        "ambiguity": groups[g].ambiguity,
                    }
                )
        feas_idx = [i for i, c in enumerate(candidates) if c["feasible"]]
        if feas_idx:
            # 并列在等价容差内判定，选中次序固定：融合优先、组号、成员号
            cmin = min(candidates[i]["cost"] for i in feas_idx)
            eligible = [i for i in feas_idx if candidates[i]["cost"] <= cmin + self.cut_zone]
            sel = min(
                eligible,
                key=lambda i: (
                    0 if candidates[i]["kind"] == "fused" else 1,
                    candidates[i]["group"],
                    -1 if candidates[i]["member"] is None else candidates[i]["member"],
                ),
            )
            c0 = candidates[sel]["cost"]
            ties = [
                {"group": c["group"], "kind": c["kind"], "cost": c["cost"], "member": c["member"]}
                for c in candidates
                if c["feasible"] and abs(c["cost"] - c0) <= self.cut_zone
            ]
            dp = candidates[sel]["pose"].copy()
            dp[3:] = canonical(dp[3:])
            display = {
                "pose": dp,
                "cost": c0,
                "group": candidates[sel]["group"],
                "kind": candidates[sel]["kind"],
                "ties": ties,
            }
        else:
            sel = None
            display = None
        return GraspPlan(
            constraint=name,
            candidates=candidates,
            selected=sel,
            display=display,
            weights=self._w.copy(),
            constraints={"name": name, "planes": planes.copy()},
            normal=normal,
        )

    def pullback(self, stage_name, *, cotangent_contacts=None, cotangent_pose=None, cost_weight=0.0):
        """对已记录阶段的旧损失发起伴随。

        cotangent_contacts：(C,3) 对训练分支接触点世界位置的余切；
        cotangent_pose：(6,) 对公开位姿切向量（见 public_tangent）的余切；
        cost_weight：叠加训练分支组代价自身的权重（包络定理，解析求导）。
        返回对标准化后输入的局部扰动 (omega,v) 与置信度的梯度。
        """
        if stage_name not in self.stages:
            raise KeyError(f"未知阶段 {stage_name}，请先 project")
        stage = self.stages[stage_name]
        g = stage.train_group
        qg = stage.fused_q[g]
        tg = stage.fused_t[g]
        Rm = qmat(qg)
        P = skew(self.contacts)
        A = numpy.einsum("im,cmj->cij", Rm, P)            # R[p_c]×
        lam = numpy.zeros(6)
        if cotangent_pose is not None:
            lam = lam + numpy.asarray(cotangent_pose, dtype=numpy.float64).reshape(6)
        if cotangent_contacts is not None:
            lam_c = numpy.asarray(cotangent_contacts, dtype=numpy.float64)
            if lam_c.shape != self.contacts.shape:
                raise ValueError("cotangent_contacts 形状应与接触点一致")
            lam[:3] += -numpy.einsum("cba,cb->a", A, lam_c)   # (-A)^T λ
            lam[3:] += numpy.einsum("ba,cb->a", Rm, lam_c)    # R^T λ
        _, H = self._fh(stage.fused_q, stage.fused_t)
        try:
            z = numpy.linalg.solve(H[g], lam)
            hsing = False
        except numpy.linalg.LinAlgError:
            z = numpy.linalg.lstsq(H[g], lam, rcond=None)[0]
            hsing = True
        mu = float(cost_weight)
        grad = numpy.zeros((self.n_obs, 6))
        grad_w = numpy.zeros(self.n_obs)
        pw = qrot(qg, self.contacts) + tg
        n_c = len(self.contacts)
        for qs, qe in self._blocks():
            aligned, jstar, _ = self._aligned(qs, qe)
            ag = aligned[:, g]                                 # (n,4) 组对齐成员旋转
            Ra = qmat(ag)                                      # (n,3,3)
            Rin = qmat(self._q[qs:qe])                         # (n,3,3) 输入观察旋转
            # 输入局部旋转 alpha 经对齐共轭作用到成员旋转：alpha_a = M^T alpha，
            # M = s_j*·s_g；局部平移相对输入观察旋转表达
            Mc = qmat(qmul(self.sym.quats[jstar], self.sym.quats[g][None, :]))
            qrel = qmul(qconj(qg)[None, :], ag)
            u, theta, _ = qlog(qrel, self.k_valid)
            Jr = right_jacobian_inv(u, self.k_valid)           # d u / d（右乘扰动）
            b = qrot(ag[:, None, :], self.contacts[None, :, :])
            b = b + self._t[qs:qe][:, None, :]
            gamma = pw[None] - b                               # (n,C,3)
            w = self._w[qs:qe]
            # B_i = ∂F/∂ξ_i，ξ_i 为观察 i 的局部扰动 (alpha, beta)
            B = numpy.zeros((qe - qs, 6, 6))
            B[:, :3, :3] = -2.0 * w[:, None, None] * Jr - 2.0 * numpy.einsum(
                "cba,nbd,cde->ncae", A, Ra, P
            ).sum(axis=1)
            B[:, :3, 3:] = 2.0 * numpy.einsum("cba,nbd->ncad", A, Rin).sum(axis=1)
            B[:, 3:, :3] = 2.0 * numpy.einsum("ba,nbd,cde->ncae", Rm, Ra, P).sum(axis=1)
            B[:, 3:, 3:] = -2.0 * n_c * numpy.einsum("ba,nbd->nad", Rm, Rin)
            B[:, :, :3] = numpy.einsum("nfa,nag->nfg", B[:, :, :3], Mc.transpose(0, 2, 1))
            grad[qs:qe] = -numpy.einsum("nab,a->nb", B, z)
            rtg_in = numpy.einsum("nba,ncb->nca", Rin, gamma)  # R_in^T γ
            if mu:
                rtg_a = numpy.einsum("nba,ncb->nca", Ra, gamma)
                env_a = 2.0 * w[:, None] * u - 2.0 * numpy.einsum("cab,ncb->na", P, rtg_a)
                grad[qs:qe, :3] += mu * numpy.einsum("nab,nb->na", Mc, env_a)
                grad[qs:qe, 3:] += mu * (-2.0) * rtg_in.sum(axis=1)
            grad_w[qs:qe] = 2.0 * numpy.einsum("na,a->n", u, z[:3])
            if mu:
                grad_w[qs:qe] += mu * theta ** 2
        grad_valid = bool(stage.groups[g].grad_valid and not hsing)
        return PullbackResult(
            stage=stage_name,
            train_group=g,
            grad_pose=grad,
            grad_conf=grad_w,
            grad_valid=grad_valid,
            weights=self._w.copy(),
            constraints=stage.constraints,
        )

    # ---------------------------- 辅助

    def _planes(self, name):
        if name not in self.allowed:
            raise KeyError(f"未知约束集 {name}")
        return self.allowed[name]

    def _normal(self, normal):
        got = self._unit_normal(normal)
        return got if got is not None else self.normal


# ---------------------------------------------------------------- 演示

def _fmt_pose(pose):
    return "[" + ", ".join(f"{v:+.4f}" for v in pose) + "]"


def main():
    """按 samples/capture.json 的事件序列回放归约、抓取与伴随。"""
    here = Path(__file__).resolve().parent
    cap = json.loads((here / "samples" / "capture.json").read_text(encoding="utf-8"))
    import materials

    pose = materials.read("pose")
    conf = materials.read("conf").astype(numpy.float64)
    contacts = materials.read("contacts").astype(numpy.float64)
    sym = materials.read("symmetric")
    cot = materials.read("cotangent")

    mer = PoseMerger(
        sym,
        contacts,
        cap["allowed"],
        k_valid=cap["k_valid"],
        cut_zone=cap["cut_zone"],
        block=cap["observation_chunk"],
    )
    for ev in cap["events"]:
        if ev[0] == "observe":
            mer.observe(pose[ev[1] : ev[2]], conf[ev[1] : ev[2]])
            print(f"observe [{ev[1]},{ev[2]})  累计观察 {mer.n_obs}")
        elif ev[0] == "project":
            stage = mer.project(ev[1])
            print(f"project {ev[1]}")
            for g in stage.groups:
                print(
                    f"  组{g.index} 代价 {g.cost:.6f} (旋转 {g.rot_cost:.6f} + 接触 {g.contact_cost:.6f})"
                    f" 可行 {g.feasible} 梯度可靠 {g.grad_valid} 姿态 {_fmt_pose(g.pose)}"
                )
            dp = stage.display
            print(f"  展示姿态 {_fmt_pose(dp['pose'])} 代价 {dp['cost']:.6f} 并列 {len(dp['ties'])} 项")
            print(f"  训练分支 组{stage.train_group} 可靠 {stage.train_reliable}")
            print("  训练残差回溯（观察: 旋转 接触 合计）")
            for i, r in enumerate(stage.residuals):
                print(f"    观察{i}: {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
        elif ev[0] == "grasp":
            plan = mer.grasp(ev[1])
            sel = plan.candidates[plan.selected] if plan.selected is not None else None
            print(f"grasp {ev[1]}  可行候选 {sum(c['feasible'] for c in plan.candidates)}/{len(plan.candidates)}")
            if sel is not None:
                print(f"  选中 {sel['kind']} 组{sel['group']} 姿态 {_fmt_pose(sel['pose'])} 代价 {sel['cost']:.6f}")
            else:
                print("  无可行候选")
        elif ev[0] == "restrict":
            mer.restrict(ev[1])
            print(f"restrict {ev[1]}  夹具收紧，规划端重判")
        elif ev[0] == "pullback":
            pb = mer.pullback(ev[1], cotangent_contacts=cot)
            print(f"pullback {ev[1]}  训练分支 组{pb.train_group} 梯度可靠 {pb.grad_valid}")
            for i, g6 in enumerate(pb.grad_pose):
                print(f"  观察{i} 局部梯度 omega={_fmt_pose(g6[:3])} v={_fmt_pose(g6[3:])}")
    nt = cap.get("near_tie")
    if nt:
        side = PoseMerger(
            numpy.array([[1.0, 0.0, 0.0, 0.0]]),
            contacts,
            cap["allowed"],
            k_valid=cap["k_valid"],
            cut_zone=cap["cut_zone"],
            block=cap["observation_chunk"],
        )
        side.observe(pose[nt], conf[nt])
        st = side.project("both")
        g0 = st.groups[0]
        print(
            f"near_tie {nt}：旋转接近 pi，分支二义 {g0.ambiguity}，"
            f"展示姿态 {_fmt_pose(st.display['pose'])}（约定选出，梯度不可靠）"
        )


if __name__ == "__main__":
    main()
