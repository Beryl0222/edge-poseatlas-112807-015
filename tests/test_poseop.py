"""poseop 的精度检查：对照直接小规模枚举与有限差分。

暴力参考实现在此文件内独立书写（逐观察逐对称逐接触点显式循环，
允许分配稠密张量），用于核对算子的分块归约、可行性、二义性与伴随。
"""
import unittest

import numpy

import poseop
from materials import manifest, read


# ---------------------------------------------------------------- 独立暴力参考

def bqmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return numpy.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def rotmat(q):
    w, x, y, z = q / numpy.linalg.norm(q)
    return numpy.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def brute_reps(obs_q, sym_quats):
    """逐观察枚举全部对称位移，取 |qw| 最大的规范代表元（与协议同规则）。"""
    reps = []
    for q in obs_q:
        keys = [abs(bqmul(q, s)[0]) for s in sym_quats]
        reps.append(bqmul(q, sym_quats[int(numpy.argmax(keys))]))
    return reps


def brute_group_cost(reps, obs_t, conf, contacts, sym_quats, g, cand_t, cand_q):
    """直接枚举：候选姿态对全组分支的旋转测地代价与接触位移残差。"""
    R = rotmat(cand_q)
    rot = con = 0.0
    for i, rep in enumerate(reps):
        aq = bqmul(rep, sym_quats[g])
        Ri = rotmat(aq)
        rel = R.T @ Ri
        cos = numpy.clip((numpy.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
        theta = numpy.arccos(cos)
        rot += conf[i] * theta ** 2
        for p in contacts:
            gamma = R @ p + cand_t - (Ri @ p + obs_t[i])
            con += float(gamma @ gamma)
    return rot, con


def brute_feasible(pose_t, pose_q, contacts, planes, normal=None, cut_zone=1e-3):
    """直接枚举：逐接触点检查 n·p>=d（法向单位化，偏移量保留正负号）。"""
    R = rotmat(pose_q)
    for p in contacts:
        w = R @ p + pose_t
        for row in planes:
            n = numpy.asarray(row[:3], dtype=numpy.float64)
            ln = numpy.linalg.norm(n)
            if float(n @ w) / ln < row[3] / ln - 1e-12:
                return False
    if normal is not None:
        normal = numpy.asarray(normal, dtype=numpy.float64)
        normal = normal / numpy.linalg.norm(normal)
        if float((R @ numpy.array([0.0, 0.0, 1.0])) @ normal) < 1.0 - cut_zone:
            return False
    return True


def load_sample():
    cap = manifest()
    tensors = {name: read(name) for name in cap["tensors"]}
    return cap, tensors


def build(cap, tensors, block=None):
    mer = poseop.PoseMerger(
        tensors["symmetric"],
        tensors["contacts"].astype(numpy.float64),
        cap["allowed"],
        k_valid=cap["k_valid"],
        cut_zone=cap["cut_zone"],
        block=block if block is not None else cap["observation_chunk"],
    )
    pose = tensors["pose"]
    conf = tensors["conf"].astype(numpy.float64)
    step = cap["observation_chunk"]
    for s in range(0, len(pose), step):
        mer.observe(pose[s : s + step], conf[s : s + step])
    return mer


def stage_loss(stage, gidx, lam_c, lam_p, mu, ref_pose):
    """公开位姿扰动约定下的标量损失：分支按基准阶段的下标固定。"""
    g = stage.groups[gidx]
    tau = poseop.public_tangent(ref_pose, g.pose)
    return float((lam_c * g.contact_world).sum() + lam_p @ tau + mu * g.cost)


# ---------------------------------------------------------------- 协议不变量

class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.cap, self.tensors = load_sample()

    def test_double_cover_invariant(self):
        """四元数双覆盖：任意取反输入四元数，结果逐位一致。"""
        base = build(self.cap, self.tensors)
        base.project("both")
        flipped = {k: v.copy() for k, v in self.tensors.items()}
        flipped["pose"][1, 3:] *= -1.0
        flipped["pose"][2, 3:] *= -1.0
        other = build(self.cap, flipped)
        other.project("both")
        for ga, gb in zip(base.stages["both"].groups, other.stages["both"].groups):
            self.assertTrue(numpy.array_equal(ga.pose, gb.pose))
            self.assertEqual(ga.cost, gb.cost)

    def test_block_invariance_and_memory_bound(self):
        """分块大小不改变结果；瞬时块不超过 block（无稠密张量）。"""
        outs = {}
        for block in (1, 2, 4):
            mer = build(self.cap, self.tensors, block=block)
            stage = mer.project("both")
            self.assertLessEqual(mer.stats["max_block_obs"], block)
            outs[block] = (
                numpy.array([g.pose for g in stage.groups]),
                numpy.array([g.cost for g in stage.groups]),
                stage.residuals.copy(),
            )
        for block in (1, 4):
            for a, b in zip(outs[block], outs[2]):
                self.assertTrue(numpy.allclose(a, b, atol=1e-12))

    def test_costs_match_brute_force(self):
        """组代价与训练残差对照直接枚举（旋转测地用迹公式独立计算）。"""
        mer = build(self.cap, self.tensors)
        stage = mer.project("both")
        t_all, q_all = poseop.standardize(self.tensors["pose"])
        conf = self.tensors["conf"].astype(numpy.float64)
        contacts = self.tensors["contacts"].astype(numpy.float64)
        sym = self.tensors["symmetric"]
        reps = brute_reps(q_all, sym)
        for g in stage.groups:
            rot, con = brute_group_cost(reps, t_all, conf, contacts, sym, g.index, g.pose[:3], g.pose[3:])
            self.assertAlmostEqual(g.rot_cost, rot, places=12)
            self.assertAlmostEqual(g.contact_cost, con, places=12)
            self.assertAlmostEqual(g.cost, rot + con, places=12)
        # 训练残差按观察索引回溯
        tg = stage.train_group
        fused = stage.groups[tg].pose
        R = rotmat(fused[3:])
        for i in range(len(conf)):
            aq = bqmul(reps[i], sym[tg])
            rel = R.T @ rotmat(aq)
            cos = numpy.clip((numpy.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
            rot_i = conf[i] * numpy.arccos(cos) ** 2
            con_i = 0.0
            for p in contacts:
                gamma = R @ p + fused[:3] - (rotmat(aq) @ p + t_all[i])
                con_i += float(gamma @ gamma)
            self.assertAlmostEqual(stage.residuals[i, 0], rot_i, places=12)
            self.assertAlmostEqual(stage.residuals[i, 1], con_i, places=12)
            self.assertAlmostEqual(stage.residuals[i, 2], rot_i + con_i, places=12)

    def test_fused_is_stationary_low_residual(self):
        """融合姿态是组代价驻点（数值梯度为零）且不劣于任一分支。"""
        mer = build(self.cap, self.tensors)
        stage = mer.project("both")
        t_all, q_all = poseop.standardize(self.tensors["pose"])
        conf = self.tensors["conf"].astype(numpy.float64)
        contacts = self.tensors["contacts"].astype(numpy.float64)
        sym = self.tensors["symmetric"]
        reps = brute_reps(q_all, sym)
        eps = 1e-6
        for g in stage.groups:
            def cost_of(tt, qq):
                r, c = brute_group_cost(reps, t_all, conf, contacts, sym, g.index, tt, qq)
                return r + c

            base = cost_of(g.pose[:3], g.pose[3:])
            for axis in range(3):
                e = numpy.zeros(3)
                e[axis] = eps
                qp = poseop.qmul(g.pose[3:], poseop.qexp(e))
                qm = poseop.qmul(g.pose[3:], poseop.qexp(-e))
                self.assertAlmostEqual((cost_of(g.pose[:3], qp) - cost_of(g.pose[:3], qm)) / (2 * eps), 0.0, places=5)
                tp = g.pose[:3] + rotmat(g.pose[3:]) @ e
                tm = g.pose[:3] - rotmat(g.pose[3:]) @ e
                self.assertAlmostEqual((cost_of(tp, g.pose[3:]) - cost_of(tm, g.pose[3:])) / (2 * eps), 0.0, places=5)
            for i in range(len(conf)):
                aq = bqmul(reps[i], sym[g.index])
                member = cost_of(t_all[i], aq)
                self.assertLessEqual(base, member + 1e-9)

    def test_contact_world_matches(self):
        """独立接触点的实际世界位置与直接计算一致。"""
        mer = build(self.cap, self.tensors)
        stage = mer.project("both")
        contacts = self.tensors["contacts"].astype(numpy.float64)
        for g in stage.groups:
            R = rotmat(g.pose[3:])
            want = numpy.array([R @ p + g.pose[:3] for p in contacts])
            self.assertTrue(numpy.allclose(g.contact_world, want, atol=1e-12))

    def test_symmetry_validation(self):
        with self.assertRaises(ValueError):
            poseop.SymmetryGroup(numpy.array([[1.0, 0, 0, 0], [2.718281828, 0, 0, 0.70710678119]]))
        with self.assertRaises(ValueError):
            poseop.SymmetryGroup(numpy.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]))
        with self.assertRaises(ValueError):
            poseop.SymmetryGroup(numpy.array([[0.0, 0, 0, 0]]))


# ---------------------------------------------------------------- 并列与二义性

class AmbiguityTest(unittest.TestCase):
    def setUp(self):
        self.cap, self.tensors = load_sample()

    def test_tie_evidence_and_display_convention(self):
        """样本四组代价并列：展示值带全部并列代价证据，四元数取稳定符号。"""
        mer = build(self.cap, self.tensors)
        stage = mer.project("both")
        costs = [g.cost for g in stage.groups]
        self.assertTrue(numpy.allclose(costs, costs[0], atol=1e-12))
        display = stage.display
        self.assertEqual(len(display["ties"]), 4)
        for tie in display["ties"]:
            self.assertAlmostEqual(tie["cost"], display["cost"], places=12)
        q = display["pose"][3:]
        self.assertGreater(q[numpy.argmax(numpy.abs(q))], 0.0)

    def test_train_branch_rule_ignores_display_order(self):
        """训练分支由固定规则唯一确定：观察顺序置换不改变训练分支姿态。"""
        pose = self.tensors["pose"]
        conf = self.tensors["conf"].astype(numpy.float64)
        poses = []
        for order in ([0, 1, 2, 3], [2, 0, 3, 1]):
            mer = poseop.PoseMerger(
                self.tensors["symmetric"],
                self.tensors["contacts"].astype(numpy.float64),
                self.cap["allowed"],
                k_valid=self.cap["k_valid"],
                cut_zone=self.cap["cut_zone"],
                block=2,
            )
            mer.observe(pose[order[:2]], conf[order[:2]])
            mer.observe(pose[order[2:]], conf[order[2:]])
            stage = mer.project("both")
            self.assertEqual(stage.train_group, 0)  # 代价并列，规则取最小组号
            poses.append(stage.groups[stage.train_group].pose)
        self.assertAlmostEqual(abs(float(poses[0][3:] @ poses[1][3:])), 1.0, places=12)
        self.assertTrue(numpy.allclose(poses[0][:3], poses[1][:3], atol=1e-12))

    def test_near_pi_two_equal_branches(self):
        """旋转接近 pi：存在两个代价相等的分支，展示值由约定选出且梯度不可靠。"""
        cap = self.cap
        pose = self.tensors["pose"]
        conf = self.tensors["conf"].astype(numpy.float64)
        idx = cap["near_tie"]
        mer = poseop.PoseMerger(
            numpy.array([[1.0, 0.0, 0.0, 0.0]]),
            self.tensors["contacts"].astype(numpy.float64),
            cap["allowed"],
            k_valid=cap["k_valid"],
            cut_zone=cap["cut_zone"],
        )
        mer.observe(pose[idx], conf[idx])
        stage = mer.project("both")
        g0 = stage.groups[0]
        self.assertTrue(g0.ambiguity["degenerate"])
        self.assertFalse(g0.grad_valid)
        self.assertFalse(stage.train_reliable)
        # 约定选出的展示值仍存在，且带二义性记录
        self.assertIsNotNone(stage.display)
        # 另一分支：绕 z 轴反方向转 pi/2，代价应相等
        t_all, q_all = poseop.standardize(pose[idx])
        reps = brute_reps(q_all, numpy.array([[1.0, 0.0, 0.0, 0.0]]))
        contacts = self.tensors["contacts"].astype(numpy.float64)
        sym1 = numpy.array([[1.0, 0.0, 0.0, 0.0]])
        c1 = sum(brute_group_cost(reps, t_all, conf[idx], contacts, sym1, 0, g0.pose[:3], g0.pose[3:]))
        # 镜像分支：旋转取反方向 pi/2，平移关于原点对称（接触项耦合）
        mirror_q = numpy.array([numpy.cos(numpy.pi / 4), 0.0, 0.0, -numpy.sin(numpy.pi / 4)])
        mirror_t = -g0.pose[:3]
        c2 = sum(brute_group_cost(reps, t_all, conf[idx], contacts, sym1, 0, mirror_t, mirror_q))
        self.assertAlmostEqual(c1, c2, places=9)

    def test_cell_boundary_ambiguity(self):
        """代表元不连续：观察落在基本域边界时标记二义性。"""
        sym2 = numpy.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        obs = numpy.array([[0.0, 0.0, 0.0, numpy.cos(numpy.pi / 4), 0.0, 0.0, numpy.sin(numpy.pi / 4)]])
        mer = poseop.PoseMerger(
            sym2,
            self.tensors["contacts"].astype(numpy.float64),
            self.cap["allowed"],
            k_valid=self.cap["k_valid"],
            cut_zone=self.cap["cut_zone"],
        )
        mer.observe(obs, numpy.array([1.0]))
        stage = mer.project("both")
        self.assertIn(0, stage.ambiguity["cell_obs"])
        self.assertFalse(stage.groups[0].grad_valid)


# ---------------------------------------------------------------- 规划端

class GraspTest(unittest.TestCase):
    def setUp(self):
        self.cap, self.tensors = load_sample()

    def test_restrict_rejudges_direction(self):
        """夹具收紧后规划端重判可行方向，旧阶段仍可伴随。"""
        mer = build(self.cap, self.tensors)
        mer.project("both")
        plan_both = mer.grasp("both")
        self.assertEqual(plan_both.candidates[plan_both.selected]["group"], 0)
        self.assertTrue(all(c["feasible"] for c in plan_both.candidates))
        mer.restrict("positive")
        plan_pos = mer.grasp()
        sel = plan_pos.candidates[plan_pos.selected]
        self.assertEqual(sel["group"], 3)  # 仅 270° 分支满足 x >= -0.2
        self.assertEqual(sel["kind"], "fused")
        feasible_groups = sorted(c["group"] for c in plan_pos.candidates if c["feasible"])
        self.assertEqual(feasible_groups, [3])
        # 直接枚举核对可行性
        contacts = self.tensors["contacts"].astype(numpy.float64)
        planes = numpy.asarray(self.cap["allowed"]["positive"], dtype=numpy.float64)
        for c in plan_pos.candidates:
            self.assertEqual(
                c["feasible"],
                brute_feasible(c["pose"][:3], c["pose"][3:], contacts, planes),
            )
        # 旧损失仍可伴随
        pb = mer.pullback("both", cotangent_contacts=self.tensors["cotangent"])
        self.assertEqual(pb.grad_pose.shape, (4, 6))
        self.assertTrue(pb.grad_valid)

    def test_member_fallback_when_fusion_crosses_limit(self):
        """合成跨越抓取限制时，规划端回退到仍可行的等价候选。"""
        mer = poseop.PoseMerger(
            numpy.array([[1.0, 0.0, 0.0, 0.0]]),
            numpy.array([[0.0, 0.0, 0.0]]),
            {"x": [[1.0, 0.0, 0.0, 0.05]]},
            k_valid=1e-5,
            cut_zone=1e-3,
        )
        obs = numpy.array(
            [
                [0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [-0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ]
        )
        mer.observe(obs, numpy.array([1.0, 1.0]))
        stage = mer.project("x")
        self.assertFalse(stage.groups[0].feasible)  # 融合到 x=0，越界
        plan = mer.grasp("x")
        sel = plan.candidates[plan.selected]
        self.assertEqual(sel["kind"], "member")
        self.assertEqual(sel["member"], 0)  # x=0.1 的观察仍可行
        self.assertAlmostEqual(sel["cost"], 0.04, places=12)  # 直接枚举的组代价
        self.assertAlmostEqual(sel["pose"][0], 0.1, places=12)

    def test_normal_direction_gate(self):
        """请求给 normal 时按位姿局部 z 轴换到世界再判。"""
        contacts = numpy.array([[0.0, 0.0, 0.0]])
        allowed = {"free": [[0.0, 0.0, 1.0, -0.1]]}
        flat = numpy.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
        tilted = numpy.array([[0.0, 0.0, 0.0, numpy.cos(numpy.pi / 4), numpy.sin(numpy.pi / 4), 0.0, 0.0]])
        for obs, expect in ((flat, True), (tilted, False)):
            mer = poseop.PoseMerger(
                numpy.array([[1.0, 0.0, 0.0, 0.0]]),
                contacts,
                allowed,
                k_valid=1e-5,
                cut_zone=1e-3,
                normal=numpy.array([0.0, 0.0, 1.0]),
            )
            mer.observe(obs, numpy.array([1.0]))
            stage = mer.project("free")
            self.assertEqual(stage.groups[0].feasible, expect)


# ---------------------------------------------------------------- 伴随

class PullbackTest(unittest.TestCase):
    def setUp(self):
        self.cap, self.tensors = load_sample()

    def test_pullback_matches_finite_difference(self):
        """伴随梯度对照中心有限差分（公开位姿扰动约定，分支按基准固定）。"""
        cap, tensors = self.cap, self.tensors
        lam_c = tensors["cotangent"]
        lam_p = numpy.array([0.31, -0.27, 0.18, 0.05, 0.03, -0.07])
        mu = 0.7
        pose = tensors["pose"]
        conf = tensors["conf"].astype(numpy.float64)
        t0, q0 = poseop.standardize(pose)

        def run(tt, qq, ww):
            mer = poseop.PoseMerger(
                tensors["symmetric"],
                tensors["contacts"].astype(numpy.float64),
                cap["allowed"],
                k_valid=cap["k_valid"],
                cut_zone=cap["cut_zone"],
                block=cap["observation_chunk"],
            )
            for s in range(0, len(tt), cap["observation_chunk"]):
                e = min(s + cap["observation_chunk"], len(tt))
                mer.observe(numpy.concatenate([tt[s:e], qq[s:e]], axis=1), ww[s:e])
            return mer

        # 按采集事件回放：project -> grasp -> restrict -> grasp -> pullback
        mer = run(t0, q0, conf)
        base = mer.project("both")
        gidx = base.train_group
        ref_pose = base.groups[gidx].pose.copy()
        mer.grasp("both")
        mer.restrict("positive")
        mer.grasp()
        pb = mer.pullback("both", cotangent_contacts=lam_c, cotangent_pose=lam_p, cost_weight=mu)
        self.assertTrue(pb.grad_valid)

        eps = 1e-5
        for i in range(len(t0)):
            for d in range(6):
                e = numpy.zeros(3)
                e[d % 3] = eps
                tp, tm = t0.copy(), t0.copy()
                qp, qm = q0.copy(), q0.copy()
                if d < 3:
                    qp[i] = poseop.qmul(q0[i], poseop.qexp(e))
                    qm[i] = poseop.qmul(q0[i], poseop.qexp(-e))
                else:
                    tp[i] = t0[i] + poseop.qrot(q0[i], e)
                    tm[i] = t0[i] - poseop.qrot(q0[i], e)
                lp = stage_loss(run(tp, qp, conf).project("both"), gidx, lam_c, lam_p, mu, ref_pose)
                lm = stage_loss(run(tm, qm, conf).project("both"), gidx, lam_c, lam_p, mu, ref_pose)
                self.assertAlmostEqual((lp - lm) / (2 * eps), pb.grad_pose[i, d], places=4, msg=f"obs {i} dir {d}")
            wp, wm = conf.copy(), conf.copy()
            wp[i] += eps
            wm[i] -= eps
            lp = stage_loss(run(t0, q0, wp).project("both"), gidx, lam_c, lam_p, mu, ref_pose)
            lm = stage_loss(run(t0, q0, wm).project("both"), gidx, lam_c, lam_p, mu, ref_pose)
            self.assertAlmostEqual((lp - lm) / (2 * eps), pb.grad_conf[i], places=4, msg=f"conf {i}")


# ---------------------------------------------------------------- 另一份部件几何

class OtherGeometryTest(unittest.TestCase):
    """换一份部件几何（接触点、对称群、约束）后算子与检查仍然成立。"""

    def setUp(self):
        self.contacts = numpy.array(
            [[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, -0.5, 0.2], [0.3, 0.0, -0.1]]
        )
        r3 = numpy.sqrt(3.0) / 2.0
        self.sym = numpy.array(
            [[1.0, 0.0, 0.0, 0.0], [0.5, r3, 0.0, 0.0], [0.5, -r3, 0.0, 0.0]]
        )
        self.allowed = {
            "free": [[0.0, 0.0, 1.0, -0.5]],
            "side": [[1.0, 0.0, 0.0, -0.05], [0.0, 1.0, 0.0, -0.05]],
        }
        self.pose = numpy.array(
            [
                [0.02, -0.01, 0.03, 1.0, 0.0, 0.0, 0.0],
                [-0.03, 0.02, 0.0, numpy.cos(0.2), numpy.sin(0.2), 0.0, 0.0],
                [0.01, 0.01, -0.02, numpy.cos(0.35), -numpy.sin(0.35), 0.0, 0.0],
                [0.0, -0.02, 0.01, numpy.cos(0.1), 0.0, numpy.sin(0.1), 0.0],
                [-0.01, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            ]
        )
        self.conf = numpy.array([1.0, 2.0, 3.0, 2.0, 1.0])

    def _build(self, tt, qq, block=2):
        mer = poseop.PoseMerger(
            self.sym, self.contacts, self.allowed, k_valid=1e-5, cut_zone=1e-3, block=block
        )
        for s in range(0, len(tt), 2):
            mer.observe(numpy.concatenate([tt[s : s + 2], qq[s : s + 2]], axis=1), self.conf[s : s + 2])
        return mer

    def test_costs_and_pullback_on_new_geometry(self):
        t0, q0 = poseop.standardize(self.pose)
        mer = self._build(t0, q0)
        stage = mer.project("free")
        reps = brute_reps(q0, self.sym)
        for g in stage.groups:
            rot, con = brute_group_cost(reps, t0, self.conf, self.contacts, self.sym, g.index, g.pose[:3], g.pose[3:])
            self.assertAlmostEqual(g.rot_cost, rot, places=10)
            self.assertAlmostEqual(g.contact_cost, con, places=10)
        # 规划端在收紧约束下重判，可行性对照直接枚举
        mer.restrict("side")
        plan = mer.grasp()
        planes = numpy.asarray(self.allowed["side"], dtype=numpy.float64)
        for c in plan.candidates:
            self.assertEqual(c["feasible"], brute_feasible(c["pose"][:3], c["pose"][3:], self.contacts, planes))
        # 伴随对照有限差分（分支按基准固定，抽查观察 1 的全部方向）
        gidx = stage.train_group
        ref_pose = stage.groups[gidx].pose.copy()
        lam_c = numpy.arange(12, dtype=numpy.float64).reshape(4, 3) / 7.0
        lam_p = numpy.array([0.1, -0.2, 0.15, 0.04, -0.03, 0.02])
        mu = 0.5
        pb = mer.pullback("free", cotangent_contacts=lam_c, cotangent_pose=lam_p, cost_weight=mu)
        eps = 1e-5
        i = 1
        for d in range(6):
            e = numpy.zeros(3)
            e[d % 3] = eps
            tp, tm = t0.copy(), t0.copy()
            qp, qm = q0.copy(), q0.copy()
            if d < 3:
                qp[i] = poseop.qmul(q0[i], poseop.qexp(e))
                qm[i] = poseop.qmul(q0[i], poseop.qexp(-e))
            else:
                tp[i] = t0[i] + poseop.qrot(q0[i], e)
                tm[i] = t0[i] - poseop.qrot(q0[i], e)
            lp = stage_loss(self._build(tp, qp).project("free"), gidx, lam_c, lam_p, mu, ref_pose)
            lm = stage_loss(self._build(tm, qm).project("free"), gidx, lam_c, lam_p, mu, ref_pose)
            self.assertAlmostEqual((lp - lm) / (2 * eps), pb.grad_pose[i, d], places=4, msg=f"dir {d}")


if __name__ == "__main__":
    unittest.main()
