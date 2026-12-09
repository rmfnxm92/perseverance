#!/usr/bin/env python3
"""MuJoCo 에서 휠-레그 제어기 검증 (Isaac 없이). 창을 띄우고 무작위 명령으로 주행·회전·다리 높이·점프를 시킨다.

로봇: CAD export 8b 폐루프 모델 (robot_loop.urdf + loop_closure.json). Isaac 은 4절 링크 고리를 articulation 밖
관절로 닫지만, MuJoCo 는 connect 구속으로 그대로 닫는다. 바퀴 접촉은 반지름 R_WHEEL 원기둥.

제어기 (--ctrl)
  robot (기본)  실기와 같은 제어기. src/gen2_control/src/wb_core.cpp 를 고치지 않고 빌드해 부르고, balance_node 가 그 앞뒤에서
                하는 일 (yaml 겹치기, 프레임 구성, mit_pos 고관절 오차 자르기, 바퀴 전류 한계) 은 robot_node.py 에 같은 식으로 옮겼다.
                설정은 실기 config 그대로 (--overlay 이름 = gen2_tune.sh 묶음). 센서 잡음·치우침·엔코더 지연·명령 지연은 플랜트 쪽에서
                TUNE 값 (imu_*, enc_*, delay_ms, jitter_ms) 으로 넣는다.
  wbctrl        시뮬 파이썬 제어기 sim/isaaclab/scripts/wbctrl.py. 설정은 TUNE 위에 balance.yaml 의 tune 을 덮는다 (--tune sim 이면 TUNE 그대로).
플랜트: Isaac CAD 환경과 같은 식, 물리 400 Hz, 제어 200 Hz
  고관절  드라이브 PD + ff 에 실효 배율 hip_gain_eff, DC 모터 (9 N·m, 무부하 hip_w0 또는 33.5 rad/s)
          점프 실측 맞춤 플랜트는 --hip_gain_eff 0.35 --hip_w0 29.3 (sim/model/robot_params_2026-10-14_kt083)
  바퀴    명령 x wheel_tau_gain (0.83), DC 모터 (7 N·m, 무부하 18.85 rad/s), 축 마찰 wheel_fric_dyn_nm
빠진 것: 바퀴 백래시 (TUNE wheel_backlash_deg), 로봇 질량·무게중심 오차 (--dr 로 켬), 실기 모드 전환·고장 감시

    python3 sim/mujoco/wb_mujoco.py                    # 창 + 무작위 명령, 실기 제어기
    python3 sim/mujoco/wb_mujoco.py --headless --seconds 300 --seed 3   # 창 없이 판정만
    python3 sim/mujoco/wb_mujoco.py --ctrl wbctrl      # 시뮬 파이썬 제어기
"""
import argparse
import math
import os
import sys
import tempfile
import time
import types
import json

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
SCRIPTS = os.path.join(SIM, "isaaclab", "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SIM, "model"))
import leg_map  # noqa: E402
import lqr_vmc  # noqa: E402
import wbctrl  # noqa: E402

CAD_DIR = os.path.expanduser("~/Desktop/휠레그드/CAD·모델/휠 레그드 로봇 (CAD·URDF·모터 도면)/export_(8b)_fixed")

# --- cad.py 와 같은 상수 (Isaac CAD 환경) ---------------------------------------------------------------
R_WHEEL = leg_map.R_WHEEL
THETA0 = math.radians(45.002)
M_SIGN = np.array([1.0, -1.0])                 # M 증가 = 다리 펴짐 (L), R 은 반대
WHEEL_SIGN = np.array([-1.0, 1.0])             # CAD 바퀴축 -> +y 규약
WHEEL_IZZ = 1.5733e-3 + 3.3633e-4              # cad.WHEEL_IZZ (70 mm, export 8 실측 바퀴)
HIP_PEAK, HIP_W0 = 9.0, 33.5                   # AK60-6 (cad.CAD_ROBOT_CFG_DCHIP)
WHEEL_PEAK = float(os.environ.get("WB_WHEEL_PEAK_NM", "7.0"))
WHEEL_W0 = float(os.environ.get("WB_WHEEL_NOLOAD_RAD_S", "18.85"))
LEG_SCALE = 0.12
PASSIVE_DAMP = 0.02

_TH = np.linspace(leg_map.THETA_MIN - 0.08, leg_map.THETA_MAX + 0.08, 2001)
_HJ = np.array([leg_map.h_of_theta(t) - R_WHEEL for t in _TH])
_DH = np.array([leg_map.dh_dtheta(t) for t in _TH])


def hj_from_M(M):
    return np.interp(THETA0 + M * M_SIGN, _TH, _HJ)


def M_from_hj(hj):
    return (np.interp(hj, _HJ, _TH) - THETA0) * M_SIGN


def dh_from_M(M):
    return np.interp(THETA0 + M * M_SIGN, _TH, _DH)


def dc_clip(tau, w, peak, w0):
    """Isaac DCMotor 의 4 사분면 토크-속도 직선 (effort_limit = saturation = peak)."""
    hi = np.clip(peak * (1.0 - w / w0), 0.0, peak)
    lo = np.clip(peak * (-1.0 - w / w0), -peak, 0.0)
    return np.clip(tau, lo, hi)


ROBOT_YAML = os.path.join(os.path.dirname(SIM), "src", "gen2_control", "config", "balance.yaml")


def load_robot_tune(path):
    """실기 balance_node 설정 (balance.yaml) 의 tune: 과 hip_pd_tau_max. 실기가 지금 쓰는 값으로 검증하려고."""
    import yaml
    p = yaml.safe_load(open(path, encoding="utf-8"))["balance"]["ros__parameters"]
    t = dict(p.get("tune", {}))
    if "db_comp" in t and not isinstance(t["db_comp"], str):
        t["db_comp"] = {0: "off", 1: "boost", 2: "sigma"}[int(t["db_comp"])]
    t["hip_cap_nm"] = float(p.get("hip_pd_tau_max", 0.0))
    return t


def load_tune():
    src = open(os.path.join(SCRIPTS, "climb_test.py"), encoding="utf-8").read()
    i = src.index("TUNE = dict(")
    ns = {}
    exec(src[i:src.index("\n)\n", i) + 3], ns)
    return ns["TUNE"]


def _set(obj, name, val):
    """MjSpec 필드가 스칼라인지 배열인지 (mujoco 버전에 따라 다름) 맞춰 넣는다."""
    cur = getattr(obj, name)
    if np.ndim(cur) == 0:
        setattr(obj, name, float(val))
    else:
        a = np.zeros(np.shape(cur)); a[0] = val  # noqa: E702
        setattr(obj, name, a)


# --- 모델 ----------------------------------------------------------------------------------------------
def build_model(cad_dir, fric, colors):
    urdf = open(os.path.join(cad_dir, "robot_loop.urdf"), encoding="utf-8").read()
    head = urdf.index(">", urdf.index("<robot")) + 1
    tag = (f'<mujoco><compiler meshdir="{os.path.join(cad_dir, "assets")}" strippath="true" balanceinertia="true" '
           f'discardvisual="false" fusestatic="false" autolimits="true"/></mujoco>')
    urdf = urdf[:head] + tag + urdf[head:]
    m0 = mujoco.MjModel.from_xml_string(urdf)
    tmp = os.path.join(tempfile.mkdtemp(prefix="wbmj_"), "robot.xml")
    mujoco.mj_saveLastXML(tmp, m0)
    spec = mujoco.MjSpec.from_file(tmp)
    spec.option.timestep = 1.0 / 400.0
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 50
    spec.visual.global_.offwidth = 1280
    spec.compiler.degree = False

    base = spec.body("base_link")
    base.pos = [0.0, 0.0, float(leg_map.h_of_theta(THETA0)) + 0.01]
    base.add_freejoint(name="root")
    base.add_site(name="imu", pos=[0, 0, 0])

    # 폐루프: 로커의 P 점 = 몸체의 P 점 (CAD 영점에서 맞는 자세, 잔차 ~4e-7 m)
    lc = json.load(open(os.path.join(cad_dir, "loop_closure.json")))
    for side in ("L", "R"):
        c = lc[side]
        spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1=c["rocker"], name2=c["body"], data=list(c["p_rocker"]) + [0.0] * 8,
                          solref=[0.005, 1.0], name=f"loop_{side}")

    for j in spec.joints:
        if j.name.endswith(("_joint_I", "_joint_K")):
            j.limited = mujoco.mjtLimited.mjLIMITED_FALSE
            _set(j, 'damping', PASSIVE_DAMP)
        if j.name.endswith("_joint_W"):
            j.limited = mujoco.mjtLimited.mjLIMITED_FALSE
            _set(j, 'frictionloss', fric["wheel_dyn"])
            _set(j, 'armature', fric["wheel_armature"])
    for jn in ("L_joint_M", "R_joint_M", "L_joint_W", "R_joint_W"):
        a = spec.add_actuator(name=jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE

    # 충돌: 로봇끼리는 안 부딪힘 (Isaac enabled_self_collisions False). 바퀴는 메시 대신 원기둥
    hexc = lambda s: [int(s[i:i + 2], 16) / 255.0 for i in (1, 3, 5)] + [1.0]  # noqa: E731
    for g in list(spec.geoms):
        b = g.parent.name if g.parent is not None else ""
        vis = (g.contype == 0 and g.conaffinity == 0)
        if vis:
            g.group = 1
            g.rgba = hexc(colors["wheels"] if "wheel" in b else colors["legs"] if b[:2] in ("l_", "r_") else colors["body"])
        else:
            g.group = 3
            g.contype, g.conaffinity = 2, 1
            if "wheel" in b:
                g.contype = g.conaffinity = 0           # 아래 원기둥이 대신
    for side in ("l", "r"):
        w = spec.body(f"{side}_wheel")
        w.add_geom(name=f"{side}_tire", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R_WHEEL, 0.012, 0],
                   contype=2, conaffinity=1, group=3, friction=[fric["ground"], 0.005, 0.0001], condim=4,
                   rgba=[0.1, 0.1, 0.1, 1.0])

    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.82, 0.84, 0.86], rgb2=[0.70, 0.72, 0.75], width=512, height=512)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8])
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid",
                            contype=1, conaffinity=1, friction=[fric["ground"], 0.005, 0.0001], condim=4)
    spec.worldbody.add_light(pos=[0, 0, 3.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.8, 0.8, 0.8])
    spec.add_sensor(name="gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    return spec.compile(), lc


class Robot:
    def __init__(self, m, lc):
        self.m, self.d = m, mujoco.MjData(m)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.base = bid("base_link")
        self.wheels = [bid("l_wheel"), bid("r_wheel")]
        self.hip_q = [m.jnt_qposadr[jid(n)] for n in ("L_joint_M", "R_joint_M")]
        self.hip_v = [m.jnt_dofadr[jid(n)] for n in ("L_joint_M", "R_joint_M")]
        self.wh_v = [m.jnt_dofadr[jid(n)] for n in ("L_joint_W", "R_joint_W")]
        self.nonwheel = [b for b in range(1, m.nbody) if b not in self.wheels]
        self.m_pend = float(m.body_mass[self.nonwheel].sum())
        self.m_w = float(m.body_mass[self.wheels].sum())
        self.gyro = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
        self.acc = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "acc")]
        mujoco.mj_forward(m, self.d)
        # 폐루프 잔차 확인 (CAD 영점)
        self.loop_res = []
        for side in ("L", "R"):
            c = lc[side]
            pr = self.d.xpos[bid(c["rocker"])] + self.d.xmat[bid(c["rocker"])].reshape(3, 3) @ np.array(c["p_rocker"])
            pb = self.d.xpos[bid(c["body"])] + self.d.xmat[bid(c["body"])].reshape(3, 3) @ np.array(c["p_body"])
            self.loop_res.append(float(np.linalg.norm(pr - pb)))
        self.qpos0 = self.d.qpos.copy()
        self.tau_hip = np.zeros(2)

    def pend_inertia(self):
        d = self.d
        c0 = (d.xipos[self.nonwheel] * self.m.body_mass[self.nonwheel, None]).sum(0) / self.m_pend
        I = 0.0
        for b in self.nonwheel:
            R = d.ximat[b].reshape(3, 3)
            Iw = R @ np.diag(self.m.body_inertia[b]) @ R.T
            r = d.xipos[b] - c0
            I += Iw[1, 1] + self.m.body_mass[b] * (r[0] ** 2 + r[2] ** 2)
        return float(I)

    def reset(self, h0):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[:] = self.qpos0
        mujoco.mj_forward(self.m, d)

    def vel(self, b):
        r = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, r, 0)
        return r[:3], r[3:]

    def frame(self, t, yaw0):
        m, d = self.m, self.d
        Rb = d.xmat[self.base].reshape(3, 3)
        q = d.xquat[self.base]
        psi = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        fwd = np.array([math.cos(psi), math.sin(psi), 0.0])
        lat = np.array([-math.sin(psi), math.cos(psi), 0.0])
        M = d.qpos[self.hip_q]
        ax = d.xpos[self.wheels].mean(0)
        c = (d.xipos[self.nonwheel] * m.body_mass[self.nonwheel, None]).sum(0) / self.m_pend
        rb = Rb.T @ (c - ax)
        r_t = c - ax
        sfv = d.sensordata[self.acc:self.acc + 3]
        acc_w = Rb @ sfv - np.array([0.0, 0.0, 9.81])
        wabs = np.array([self.vel(b)[0] @ lat for b in self.wheels])
        vw = np.mean([self.vel(b)[1] for b in self.wheels], 0)
        dpsi = math.atan2(math.sin(psi - yaw0), math.cos(psi - yaw0))
        a1 = lambda x: np.array([float(x)])  # noqa: E731
        return wbctrl.Frame(
            t=t, g_b=(Rb.T @ np.array([0.0, 0.0, -1.0]))[None], w_b=d.sensordata[self.gyro:self.gyro + 3].copy()[None],
            h=hj_from_M(M)[None], tau_hip=(self.tau_hip * M_SIGN)[None], w_wheel_joint=(d.qvel[self.wh_v] * WHEEL_SIGN)[None],
            w_wheel_abs=wabs[None], th_kin=a1(math.atan2(rb[0], rb[2])), l_pend=a1(np.linalg.norm(rb)), wx=a1(ax[0]),
            wheel_z_min=a1(d.xpos[self.wheels, 2].min() - R_WHEEL), yaw=a1(dpsi), sf=a1(np.linalg.norm(sfv) / 9.81),
            truth_th=a1(math.atan2(r_t @ fwd, r_t[2])), truth_v=a1(vw @ fwd), motor_scale=np.array([1.0]),
            a_fwd=a1(acc_w @ fwd)), psi, fwd


# --- 무작위 명령 ---------------------------------------------------------------------------------------------
class RandomCmd:
    """구간마다 하나: 정지 / 전진·후진 (+회전) / 제자리 회전 / 전진 중 점프. 다리 높이는 구간마다 절반 확률로 새로."""

    def __init__(self, rng, P, jump_p, h_lo, h_hi):
        self.rng, self.P, self.jump_p, self.h_lo, self.h_hi = rng, P, jump_p, h_lo, h_hi
        self.t_end, self.vx, self.wz, self.h, self.kind, self.t_jump = 0.0, 0.0, 0.0, P.idle_h, "stop", None

    def __call__(self, t):
        g = self.rng
        if t >= self.t_end:
            dur = g.uniform(3.0, 6.0)
            r = g.random()
            self.t_jump = None
            if r < 0.12:
                self.kind, self.vx, self.wz = "stop", 0.0, 0.0
            elif r < 0.27:
                self.kind, self.vx, self.wz = "spin", 0.0, float(g.choice([-1, 1]) * g.uniform(0.5, self.P.wz_max))
            elif r < 0.27 + self.jump_p:
                self.kind, self.vx, self.wz = "jump", float(g.uniform(0.35, 0.5)), 0.0
                self.t_jump = t + 2.0
                dur = 5.0
            else:
                self.kind = "drive"
                self.vx = float(g.uniform(-0.5, self.P.vmax_kmh / 3.6))
                self.wz = float(g.uniform(-1.2, 1.2)) if g.random() < 0.6 else 0.0
            if self.kind != "jump" and g.random() < 0.5:
                self.h = float(g.uniform(self.h_lo, self.h_hi))
            if self.kind == "jump":
                self.h = self.P.idle_h
            self.t_end = t + dur
        jump = self.t_jump is not None and t >= self.t_jump
        if jump:
            self.t_jump = None
        return self.vx, self.wz, self.h, jump


def main():
    TUNE = load_tune()
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true", help="창 없이 돌리고 요약만")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = 창을 닫을 때까지")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jump_p", type=float, default=0.2, help="구간이 점프 구간일 확률")
    ap.add_argument("--h_lo", type=float, default=0.14)
    ap.add_argument("--h_hi", type=float, default=0.23)
    ap.add_argument("--ground_fric", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=1.0, help="창 재생 배속")
    ap.add_argument("--trace", action="store_true", help="점프 구간을 스텝마다 출력")
    ap.add_argument("--dr", action="store_true", help="로봇 질량·무게중심 오차 (TUNE dr_mass, dr_com_cm)")
    ap.add_argument("--cad_dir", default=CAD_DIR)
    for k, v in TUNE.items():                                   # TUNE 덮어쓰기 (pv robust 와 같은 문법)
        if k in ("seconds",):
            continue
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        elif isinstance(v, (int, float)):
            ap.add_argument(f"--{k}", type=type(v), default=v)
        elif v is None:
            ap.add_argument(f"--{k}", type=float, default=None)
    ap.add_argument("--ctrl", default="robot", choices=["robot", "wbctrl"],
                    help="robot = 실기 C++ wb_core + balance_node 처리 (기본), wbctrl = 시뮬 파이썬 제어기")
    ap.add_argument("--overlay", default="", help="실기 튜닝 묶음 balance_tune_<이름>.yaml (gen2_tune.sh 와 같음, 기본 없음)")
    ap.add_argument("--tune", default="robot", help="robot = 실기 balance.yaml 의 tune 을 TUNE 위에 덮음, sim = climb_test TUNE 그대로")
    ap.add_argument("--hip_cap_nm", type=float, default=None, help="고관절 명령 상한 (실기 hip_pd_tau_max). 기본: robot 이면 yaml 값, sim 이면 끔")
    given = {a.lstrip("-").split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    args = ap.parse_args()
    over = load_robot_tune(ROBOT_YAML) if args.tune == "robot" else {}
    cfg = dict(TUNE)
    cfg.update({k: v for k, v in over.items() if k not in given})          # 명령줄에 준 값이 이긴다
    cfg.update({k: getattr(args, k) for k in TUNE if k in given and hasattr(args, k)})
    if args.hip_cap_nm is not None:
        cfg["hip_cap_nm"] = args.hip_cap_nm
    cfg.setdefault("hip_cap_nm", 0.0)
    P = types.SimpleNamespace(**cfg)
    if over:
        print(f"[설정] 실기 {ROBOT_YAML} tune {len(over) - 1} 개 + 고관절 상한 {P.hip_cap_nm} N·m", flush=True)
    rng = np.random.default_rng(args.seed)

    m, lc = build_model(args.cad_dir, dict(ground=args.ground_fric, wheel_dyn=P.wheel_fric_dyn_nm, wheel_armature=P.wheel_armature),
                        dict(body=P.color_body, legs=P.color_legs, wheels=P.color_wheels))
    rob = Robot(m, lc)
    d = rob.d
    lqr = lqr_vmc.WheelLQR(rob.m_pend, rob.pend_inertia(), rob.m_w, 2 * (WHEEL_IZZ + P.wheel_armature), R_WHEEL,
                           q=(P.lqr_qx, P.lqr_qv, P.lqr_qth, P.lqr_qthd), r=P.lqr_r,
                           table=os.path.expanduser(P.lqr_table) if P.lqr_table else None)
    print(f"[모델] 질량 {rob.m_pend + rob.m_w:.3f} kg (진자 {rob.m_pend:.3f}, 바퀴 {rob.m_w:.3f}), I_pend {rob.pend_inertia():.4f}, "
          f"폐루프 잔차 L {1e3 * rob.loop_res[0]:.4f} mm R {1e3 * rob.loop_res[1]:.4f} mm", flush=True)
    if args.dr:                                                   # 제어기는 명목만 안다 (위 LQR·m_pend 는 이미 명목으로 계산)
        km = 1.0 + rng.uniform(-1, 1) * P.dr_mass
        m.body_mass[rob.base] *= km
        m.body_ipos[rob.base, [0, 2]] += rng.uniform(-1, 1, 2) * P.dr_com_cm / 100.0
        print(f"[오차] 몸체 질량 x{km:.3f}, 무게중심 {m.body_ipos[rob.base]}", flush=True)

    CTRL = wbctrl.WBController(P, lqr, rob.m_pend, n=1, seed=args.seed + 1000)
    cmd = RandomCmd(np.random.default_rng(args.seed + 7), P, args.jump_p, args.h_lo, args.h_hi)   # 명령 난수는 따로 (제어기 비교 때 같은 명령)
    DT, n_sub = wbctrl.DT, int(round(wbctrl.DT / m.opt.timestep))
    ge = P.hip_gain_eff
    hip_lim = min(HIP_PEAK, P.hip_cap_nm * ge) if P.hip_cap_nm > 0 else HIP_PEAK      # 실기 상한: 명령 <= cap -> 실제 <= cap x 실효
    hip_w0 = P.hip_w0 or HIP_W0

    st = dict(t=0.0, yaw0=None, wf=np.zeros(2), h_mid=P.idle_h, falls=0, fall_t=None, jumps=0, jump_req=0, blocked=0, seen=0, fired=0, jump_t=-99.0,
              jfalls=0, prev_ph=wbctrl.DRIVE,
              seg=None, rows=[], maxsat=0.0, n=0)

    def reset():
        rob.reset(P.idle_h)
        CTRL.reset()
        if NODE is not None:
            NODE.reset()
            qcmd.clear()
            qenc.clear()
        st.update(yaw0=None, wf=np.zeros(2), h_mid=P.idle_h, fall_t=None, seen=0, prev_ph=wbctrl.DRIVE)

    NODE = None
    if args.ctrl == "robot":
        import robot_node
        NODE = robot_node.RobotNode(overlay=args.overlay)
        print(f"[제어기] 실기 C++ {os.path.relpath(robot_node.CPP, os.path.dirname(SIM))} 그대로 + balance_node 처리 (mit_pos)\n"
              f"         설정 {' + '.join(os.path.basename(x) for x in NODE.files)} -> Params {len(NODE.params_set)} 개, "
              f"db_comp {NODE.P['db_comp']:.0f}, hip_pd_tau_max {NODE.hip_pd_tau_max}, th_trim {math.degrees(NODE.th_trim):+.1f} deg", flush=True)
    import collections
    qcmd, qenc = collections.deque(maxlen=16), collections.deque(maxlen=16)
    bias = rng.uniform(-1, 1, 2) * math.radians(P.imu_tilt_bias_deg)

    def sense_and_control(t, f, vx, wz, h_tgt, jump):
        """제어기 한 주기 -> (고관절 토크 함수, 바퀴 토크 명령 [CAD 부호], 단계, 막힘, 추적용 dict)."""
        if NODE is None:                                            # wbctrl.py (잡음·지연은 wbctrl 안)
            st["h_mid"] += max(-P.leg_rate * DT, min(P.leg_rate * DT, h_tgt - st["h_mid"]))
            a, kp, kd, ffF, info = CTRL.step(f, vx, wz, P.idle_h, jump=jump, h_mid=st["h_mid"])
            a, kp, kd, ffF = a[0], float(kp[0]), float(kd[0]), float(ffF[0])
            fr = float(np.asarray(info.get("ff_roll", 0.0)).reshape(-1)[0])
            hj = np.clip(P.idle_h + np.clip(a[0:2], -1, 1) * LEG_SCALE, wbctrl.H_MIN, wbctrl.H_MAX)
            M_tgt = M_from_hj(hj)
            tau_w_cmd = np.clip(a[2:4], -1, 1) * P.wheel_tau_max * WHEEL_SIGN * P.wheel_tau_gain
            if P.wheel_deadband_nm > 0:
                tau_w_cmd = np.where(np.abs(tau_w_cmd) <= P.wheel_deadband_nm, 0.0, tau_w_cmd)

            def hip_tau(M, Md):
                ffj = M_SIGN * np.array([ffF + fr, ffF - fr]) * dh_from_M(M)
                return np.clip(dc_clip(kp * ge * (M_tgt - M) - kd * ge * Md + ffj * ge, Md, HIP_PEAK, hip_w0), -hip_lim, hip_lim)
            tr = dict(h_tgt=hj.mean(), kp=kp, kd=kd, ff=ffF, w=float(np.clip(a[2:4], -1, 1).mean() * P.wheel_tau_max))
            return hip_tau, tau_w_cmd, int(CTRL.phase[0]), bool(jump and CTRL.jump_blocked[0]), tr
        # 실기 제어기: 센서 (실기에서 들어오는 그대로의 신호 + 잡음·치우침·엔코더 지연, TUNE 의 플랜트 값)
        Rb = d.xmat[rob.base].reshape(3, 3)
        g = Rb.T @ np.array([0.0, 0.0, -1.0])
        tn = math.radians(P.imu_tilt_noise_deg)
        pit = math.asin(max(-1.0, min(1.0, g[0]))) + bias[0] + rng.normal(0, tn)
        rol = math.asin(max(-1.0, min(1.0, g[1]))) + bias[1] + rng.normal(0, tn)
        gx, gy = math.sin(pit), math.sin(rol)
        g_b = [gx, gy, -math.sqrt(max(0.0, 1.0 - gx * gx - gy * gy)) if g[2] < 0 else math.sqrt(max(0.0, 1.0 - gx * gx - gy * gy))]
        w_b = d.sensordata[rob.gyro:rob.gyro + 3] + rng.normal(0, P.imu_gyro_noise, 3)
        sf = float(np.linalg.norm(d.sensordata[rob.acc:rob.acc + 3]) / 9.80665)
        M, Md = d.qpos[rob.hip_q] * M_SIGN, d.qvel[rob.hip_v] * M_SIGN
        ww = d.qvel[rob.wh_v] * WHEEL_SIGN + (rng.normal(0, P.enc_vel_noise, 2) if P.enc_vel_noise > 0 else 0.0)
        qenc.append(ww)
        ww = qenc[max(0, len(qenc) - 1 - int(round(P.enc_delay_ms / 5.0)))]
        hip, wtau, o = NODE.step(t, g_b, w_b, sf, M, Md, rob.tau_hip * M_SIGN, ww, vx, wz, h_cmd=h_tgt, jump=jump)
        # 통신·처리 지연 (TUNE delay_ms + 가끔 한 주기 더): 드라이브에 닿는 명령 묶음 전체
        qcmd.append((hip, wtau))
        hip, wtau = qcmd[max(0, len(qcmd) - 1 - (int(round(P.delay_ms / 5.0)) + int(rng.random() < P.jitter_ms / 5.0)))]
        tau_w_cmd = wtau * WHEEL_SIGN * P.wheel_tau_gain             # 드라이브 실제 / 명령 (실측 0.83)

        def hip_tau(Mc, Mdc):                                       # 드라이브 (kHz): kp (p_des - p) - kd w + t_ff, 실효 배율 ge
            Mn, Mdn = Mc * M_SIGN, Mdc * M_SIGN
            drv = np.clip(hip["kp"] * (hip["M_des"] - Mn) - hip["kd"] * Mdn + hip["ff"], -hip["tmax"], hip["tmax"])
            return dc_clip(ge * drv, Mdn, HIP_PEAK, hip_w0) * M_SIGN
        tr = dict(h_tgt=float(np.mean(o["h_tgt"])), kp=hip["kp"], kd=hip["kd"], ff=o["ff_force"], w=float(np.mean(wtau)))
        return hip_tau, tau_w_cmd, int(o["phase"]), bool(jump and o["jump_blocked"]), tr

    reset()

    def control_step():
        t = st["t"]
        f, psi, fwd = rob.frame(t, st["yaw0"] if st["yaw0"] is not None else 0.0)
        if st["yaw0"] is None:
            st["yaw0"] = psi
            f, psi, fwd = rob.frame(t, psi)
        vx, wz, h_tgt, jump = cmd(t)
        if jump:
            st["jump_req"] += 1
        hip_tau, tau_w_cmd, ph, blocked, tr = sense_and_control(t, f, vx, wz, h_tgt, jump)
        if blocked:
            st["blocked"] += 1
            print(f"[{t:6.1f}s] 점프 막힘 (v {float(f.truth_v[0]):+.2f} m/s)", flush=True)
        for _ in range(n_sub):
            tau_h = hip_tau(d.qpos[rob.hip_q], d.qvel[rob.hip_v])
            tau_w = dc_clip(tau_w_cmd, d.qvel[rob.wh_v], WHEEL_PEAK, WHEEL_W0)
            d.ctrl[:] = [tau_h[0], tau_h[1], tau_w[0], tau_w[1]]
            rob.tau_hip = tau_h
            mujoco.mj_step(m, d)
        st["t"] = t + DT
        # 기록·넘어짐
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -f.g_b[0, 2]))))
        pitch = math.degrees(math.asin(np.clip(f.g_b[0, 0], -1, 1)))
        if args.trace and (ph != wbctrl.DRIVE or st.get("tr", 0) > 0):
            st["tr"] = 60 if ph != wbctrl.DRIVE else st["tr"] - 1      # 착지 뒤 0.3 s 더
            print(f"  {t:6.3f} {wbctrl.PHASES[ph]:8s} pitch {pitch:+6.1f} wy {f.w_b[0, 1]:+6.2f} bottom {1000 * float(f.wheel_z_min[0]):+6.1f} mm "
                  f"h {float(f.h[0].mean()):.3f}->{tr['h_tgt']:.3f} kp {tr['kp']:5.1f} kd {tr['kd']:4.2f} ff {tr['ff']:+6.1f} "
                  f"tau_hip {(tau_h * M_SIGN).mean():+5.2f} tau_w {tr['w']:+5.2f} v {float(f.truth_v[0]):+5.2f}", flush=True)
        st["maxsat"] = max(st["maxsat"], float(np.abs(tau_w).max() / WHEEL_PEAK))
        if st["prev_ph"] == wbctrl.DRIVE and ph == wbctrl.RETRACT:
            st["fired"] += 1
            st["jump_t"] = t
        if st["prev_ph"] != wbctrl.LAND and ph == wbctrl.LAND:
            st["jumps"] += 1
            print(f"[{t:6.1f}s] 점프 {st['jumps']} 착지: pitch {pitch:+.1f} deg, 최고 바퀴 바닥 {1000 * st.get('apex', 0.0):.0f} mm", flush=True)
        st["apex"] = max(st.get("apex", 0.0), float(f.wheel_z_min[0])) if ph in (wbctrl.EXTRACT, wbctrl.FLY, wbctrl.DESCEND) else 0.0
        st["prev_ph"] = ph
        if st["fall_t"] is None and (tilt > 60.0 or d.xpos[rob.base, 2] < 0.06):
            st["falls"] += 1
            st["jfalls"] += int(t - st["jump_t"] < 3.0)                 # 발동 3 s 안 = 점프 탓
            st["fall_t"] = t
            print(f"[{t:6.1f}s] 넘어짐 #{st['falls']} (기울기 {tilt:.0f} deg, 명령 {cmd.kind} vx {vx:+.2f} wz {wz:+.2f} h {h_tgt:.3f}, "
                  f"단계 {wbctrl.PHASES[ph]})", flush=True)
        if st["fall_t"] is not None and t - st["fall_t"] > 1.5:
            reset()
        # 구간 기록 (명령 추종): 구간 뒤쪽 절반만
        v_true = float(f.truth_v[0])
        wz_true = float(d.sensordata[rob.gyro + 2])
        seg = (cmd.kind, round(cmd.vx, 3), round(cmd.wz, 3), round(cmd.h, 3), cmd.t_end)
        if seg != st["seg"]:
            st["seg"] = seg
            st["rows"].append(dict(kind=cmd.kind, vx=cmd.vx, wz=cmd.wz, h=cmd.h, t0=t, t1=cmd.t_end, v=[], w=[], hh=[], tilt=[]))
        r = st["rows"][-1]
        if t > 0.5 * (r["t0"] + r["t1"]) and st["fall_t"] is None and ph == wbctrl.DRIVE:
            r["v"].append(v_true); r["w"].append(wz_true); r["hh"].append(float(f.h[0].mean())); r["tilt"].append(tilt)  # noqa: E702
        hud = (f"t {t:6.1f}s  [{cmd.kind}]  cmd vx {vx:+.2f} wz {wz:+.2f} h {h_tgt:.3f}\n"
               f"real v {v_true:+.2f} wz {wz_true:+.2f} h {float(f.h[0].mean()):.3f}  pitch {pitch:+.1f}\n"
               f"phase {wbctrl.PHASES[ph]}  jumps {st['jumps']}/{st['fired']}  falls {st['falls']}  ctrl {args.ctrl}")
        return hud

    def summary():
        print("\n구간별 추종 (구간 뒤쪽 절반, 주행 단계만)")
        print(f"{'종류':6s} {'vx명령':>7s} {'v실제':>7s} {'wz명령':>7s} {'wz실제':>7s} {'h명령':>6s} {'h실제':>6s} {'기울기max':>8s}")
        for r in st["rows"]:
            if len(r["v"]) < 20:
                continue
            print(f"{r['kind']:6s} {r['vx']:+7.2f} {np.mean(r['v']):+7.2f} {r['wz']:+7.2f} {np.mean(r['w']):+7.2f} "
                  f"{r['h']:6.3f} {np.mean(r['hh']):6.3f} {np.max(r['tilt']):8.1f}")
        print(f"\n시간 {st['t']:.0f} s | 넘어짐 {st['falls']} (점프 발동 3 s 안 {st['jfalls']}) | "
              f"점프 요청 {st['jump_req']} (막힘 {st['blocked']}) 발동 {st['fired']} 착지 {st['jumps']} | "
              f"바퀴 토크 최대 {100 * st['maxsat']:.0f} % of {WHEEL_PEAK} N·m", flush=True)

    T = args.seconds if args.seconds > 0 else float("inf")
    if args.headless:
        while st["t"] < T:
            control_step()
        summary()
        return

    from mujoco import viewer as mjv
    with mjv.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = rob.base
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.6, -18.0, 135.0
        wall0, sim0 = time.time(), st["t"]
        while v.is_running() and st["t"] < T:
            for _ in range(4):                                   # 50 Hz 그리기
                hud = control_step()
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, hud, ""))
            v.sync()
            lag = (st["t"] - sim0) / args.speed - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)
    summary()


if __name__ == "__main__":
    main()
