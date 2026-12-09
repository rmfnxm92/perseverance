"""실기 제어기를 그대로 부르는 층: src/gen2_control 의 wb_core.cpp (실기 balance_node 가 링크하는 그 파일) 를 고치지 않고
공유 라이브러리로 빌드해 ctypes 로 부르고, balance_node.cpp 가 wb_core 앞뒤에서 하는 일을 같은 식으로 옮겼다.

  설정   balance.launch.py 와 같은 순서로 yaml 을 겹친다: motors.yaml, leg_table.yaml, balance.yaml, balance_tables.yaml,
         balance_gains_robot.yaml, (선택) balance_tune_<이름>.yaml. Params 는 balance_node.cpp 의 declare_parameter("tune.*")
         줄을 그대로 읽어 같은 키만 넣는다 (노드가 안 읽는 TUNE 키는 wb_core 기본값). 바퀴가 mit_legacy 면 db_comp 0.
  프레임 balance_node 와 같은 식: 진자각·길이는 공칭 질량표 (model.*) + th_trim_deg, 바퀴 절대 속도 = 관절 + 피치 각속도
         + dphi_shank·Md, h 는 leg_table, 고관절 토크는 실제 토크 (실기: 전류 x Kt).
  출력   hip_mode mit_pos: 위치 오차를 hip_pd_tau_max 안으로 자르고 (감쇠 포함), 드라이브 PD 목표·kp·kd·ff 를 만든다.
         바퀴는 act x wheel_tau_max -> 전류 한계 (current_limit x Kt) 로 자른 토크.
빠진 것: 모드 전환 (stand/sit/arm), 고장 감시, 노치 (wheel_notch_hz 0 이 기본이라 꺼져 있음).
"""
import ctypes
import os
import re
import subprocess

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(REPO, "src", "gen2_control")
HW = os.path.join(REPO, "src", "gen2_hardware")
HDR = os.path.join(PKG, "include", "gen2_control", "wb_core.hpp")
CPP = os.path.join(PKG, "src", "wb_core.cpp")
NODE = os.path.join(PKG, "src", "balance_node.cpp")
BUILD = os.path.join(HERE, "build")
LIB = os.path.join(BUILD, "libwbcore_mj.so")

N_FRAME = 17
OUT_NAMES = ["a0", "a1", "a2", "a3", "leg_kp", "leg_kd", "ff_force", "th", "thd", "v", "pitch", "roll", "v_ref", "th_bias",
             "phase", "jump_blocked", "lifted", "tau_lqr", "tau_yaw"]


def _param_fields():
    h = open(HDR, encoding="utf-8").read()
    body = h[h.index("struct Params"):]
    body = body[:body.index("};")]
    out = []
    for line in body.split("\n"):
        m = re.match(r"(double|bool|int)\s+(.*);$", line.split("//")[0].strip())
        if m:
            out += [(m.group(1), p.split("=")[0].strip()) for p in m.group(2).split(",")]
    return out


def _build():
    srcs = [HDR, CPP, __file__]
    if os.path.exists(LIB) and os.path.getmtime(LIB) > max(os.path.getmtime(s) for s in srcs):
        return
    os.makedirs(BUILD, exist_ok=True)
    fields = _param_fields()
    sets = "\n".join(f'  if (!std::strcmp(k, "{n}")) {{p->{n} = static_cast<{t}>(v); return 1;}}' for t, n in fields)
    gets = "\n".join(f'  if (!std::strcmp(k, "{n}")) {{return static_cast<double>(p->{n});}}' for t, n in fields)
    capi = f"""// 자동 생성 (sim/mujoco/robot_node.py): wb_core 를 ctypes 로 부르는 얇은 C 층. wb_core 자체는 그대로.
#include <cstring>
#include <cmath>
#include "gen2_control/wb_core.hpp"
using namespace gen2_control;
static int set_p(Params * p, const char * k, double v) {{
{sets}
  return 0;
}}
static double get_p(const Params * p, const char * k) {{
{gets}
  return NAN;
}}
struct H {{Params P; WBCore * c;}};
extern "C" {{
void * wb_new(const double * l, const double * K, int n, const char ** keys, const double * vals, int np, int * bad) {{
  H * h = new H();
  *bad = -1;
  for (int i = 0; i < np; ++i) {{if (!set_p(&h->P, keys[i], vals[i]) && *bad < 0) {{*bad = i;}}}}
  LqrTable t;
  for (int i = 0; i < n; ++i) {{t.l.push_back(l[i]); t.K.push_back({{K[4 * i], K[4 * i + 1], K[4 * i + 2], K[4 * i + 3]}});}}
  h->c = new WBCore(h->P, t);
  return h;
}}
void wb_free(void * p) {{H * h = static_cast<H *>(p); delete h->c; delete h;}}
void wb_reset(void * p) {{static_cast<H *>(p)->c->reset();}}
double wb_get(void * p, const char * k) {{return get_p(&static_cast<H *>(p)->c->params(), k);}}
void wb_step(void * p, const double * x, double vx, double wz, double h_ref, double h_mid, int jump, double * o) {{
  Frame f;
  f.t = x[0];
  for (int i = 0; i < 3; ++i) {{f.g_b[i] = x[1 + i]; f.w_b[i] = x[4 + i];}}
  for (int k = 0; k < 2; ++k) {{f.h[k] = x[7 + k]; f.tau_hip[k] = x[9 + k]; f.w_wheel_joint[k] = x[11 + k]; f.w_wheel_abs[k] = x[13 + k];}}
  f.th_kin = x[15]; f.l_pend = x[16];
  f.sf = x[17]; f.motor_scale = 1.0;
  const Output r = static_cast<H *>(p)->c->step(f, vx, wz, h_ref, h_mid, jump != 0);
  for (int i = 0; i < 4; ++i) {{o[i] = r.act[i];}}
  o[4] = r.leg_kp; o[5] = r.leg_kd; o[6] = r.ff_force; o[7] = r.th; o[8] = r.thd; o[9] = r.v; o[10] = r.pitch; o[11] = r.roll;
  o[12] = r.v_ref; o[13] = r.th_bias; o[14] = r.phase; o[15] = r.jump_blocked; o[16] = r.lifted; o[17] = r.tau_lqr; o[18] = r.tau_yaw;
}}
}}
"""
    capi_path = os.path.join(BUILD, "wb_core_capi.cpp")
    open(capi_path, "w", encoding="utf-8").write(capi)
    subprocess.check_call(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", os.path.join(PKG, "include"),
                           CPP, capi_path, "-o", LIB])


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def _ros_params(path, node="balance"):
    d = yaml.safe_load(open(path, encoding="utf-8")) or {}
    out = {}
    for key in ("/**", node):                     # 와일드카드 먼저, 노드 이름이 덮음 (ROS 와 같음)
        if key in d:
            _merge(out, d[key].get("ros__parameters", {}))
    return out


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def load_config(overlay=None):
    """balance.launch.py 와 같은 파일 순서. overlay = balance_tune_<이름>.yaml 의 이름 (없으면 balance.yaml 그대로)."""
    c = os.path.join(PKG, "config")
    files = [os.path.join(HW, "config", "motors.yaml"), os.path.join(c, "leg_table.yaml"), os.path.join(c, "balance.yaml")]
    if os.path.exists(os.path.join(c, "balance_tables.yaml")):
        files += [os.path.join(c, "balance_tables.yaml"), os.path.join(c, "balance_gains_robot.yaml")]
    if overlay:
        files.append(os.path.join(c, f"balance_tune_{overlay}.yaml"))
    p = {}
    for f in files:
        _merge(p, _ros_params(f))
    return _flat(p), files


def _interp(x, xp, fp):
    return np.interp(x, xp, fp)


class RobotNode:
    """balance_node 의 균형 모드 한 주기 (200 Hz). 다리는 실기 관절 M (+ = 다리 펴짐), 바퀴는 + = 앞으로."""

    def __init__(self, overlay=None, override=None):
        _build()
        self.lib = ctypes.CDLL(LIB)
        L = self.lib
        L.wb_new.restype = ctypes.c_void_p
        L.wb_get.restype = ctypes.c_double
        L.wb_get.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.wb_reset.argtypes = [ctypes.c_void_p]
        L.wb_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double,
                              ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        cfg, self.files = load_config(overlay)
        self.cfg = cfg
        g = lambda k, d=None: cfg.get(k, d)  # noqa: E731
        # 다리표·모델표 (balance_node: leg_table.*, model.*)
        self.leg_th = np.array(g("leg_table.theta_rad"), float)
        self.leg_h = np.array(g("leg_table.h_m"), float)
        self.leg_dh = np.array(g("leg_table.dh_dtheta"), float)
        self.theta0 = np.radians(g("leg_table.theta0_deg", 45.002))
        self.kin_th = np.array(g("model.theta_rad"), float)
        wxz = np.array(g("model.wheel_xz"), float).reshape(-1, 2)
        cxz = np.array(g("model.leg_com_xz"), float).reshape(-1, 2)
        self.wx, self.wz, self.cx, self.cz = wxz[:, 0], wxz[:, 1], cxz[:, 0], cxz[:, 1]
        self.dphi = np.array(g("model.dphi_shank_dtheta"), float)
        self.m_body, self.m_leg = float(g("model.body_mass")), float(g("model.leg_mass"))
        self.body_c = np.array(g("model.body_com_xz"), float)
        self.m_pend = self.m_body + 2.0 * self.m_leg
        lq_l = np.array(g("model.lqr_l"), float)
        lq_k = np.array(g("model.lqr_k"), float)
        # 노드 자체 파라미터
        self.th_trim = np.radians(g("th_trim_deg", 0.0))
        self.hip_mode = g("hip_mode", "servo_pos")
        if self.hip_mode != "mit_pos":
            raise SystemExit(f"hip_mode {self.hip_mode}: 이 검증은 mit_pos 만 옮겼다")
        self.hip_pd_tau_max = float(g("hip_pd_tau_max", 9.0))
        self.mit_kp_scale = float(g("mit_kp_scale", 1.0))
        self.h_rate = float(g("height_rate_m_s", 0.05))
        if float(g("wheel_notch_hz", 0.0)) > 0:
            raise SystemExit("wheel_notch_hz > 0: 노치는 아직 안 옮겼다")
        mot = lambda n, k: cfg[f"motors.{n}.{k}"]  # noqa: E731
        self.hip_tmax = np.array([mot(n, "current_limit_a") * mot(n, "kt_nm_per_a") for n in ("leg_l", "leg_r")])
        self.wheel_tmax = np.array([mot(n, "current_limit_a") * mot(n, "kt_nm_per_a") for n in ("wheel_l", "wheel_r")])
        # Params: balance_node.cpp 의 declare_parameter 줄 그대로
        src = open(NODE, encoding="utf-8").read()
        mp = re.findall(r"P\.(\w+)\s*=\s*(?:static_cast<\w+>\()?declare_parameter\(\"([\w.]+)\"", src)
        P = {}
        for field, key in mp:
            if key in cfg:
                v = cfg[key]
                P[field] = float(v) if not isinstance(v, str) else v
        P["m_pend"] = self.m_pend                                         # model_ok_ ? m_pend_
        if any(cfg.get(f"motors.{w}.protocol") == "mit_legacy" for w in ("wheel_l", "wheel_r")):
            P["db_comp"] = 0.0                                            # 바퀴 MIT: 데드밴드 보상 끔 (노드와 같음)
        override = override or {}
        P.update({k: float(v) for k, v in override.items()})
        keys = list(P)
        arr_k = (ctypes.c_char_p * len(keys))(*[k.encode() for k in keys])
        arr_v = (ctypes.c_double * len(keys))(*[float(P[k]) for k in keys])
        bad = ctypes.c_int(-1)
        self.h = L.wb_new(lq_l.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          np.ascontiguousarray(lq_k).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          len(lq_l), arr_k, arr_v, len(keys), ctypes.byref(bad))
        if bad.value >= 0:
            raise SystemExit(f"wb_core Params 에 없는 키: {keys[bad.value]}")
        self.P = {k: L.wb_get(self.h, k.encode()) for _, k in _param_fields()}
        self.params_set = P
        self._x = (ctypes.c_double * 18)()
        self._o = (ctypes.c_double * len(OUT_NAMES))()
        self.reset()

    def reset(self):
        self.lib.wb_reset(self.h)
        self.h_set = -1.0

    def pendulum(self, th):
        cx = self.m_body * self.body_c[0] + self.m_leg * sum(_interp(t, self.kin_th, self.cx) for t in th)
        cz = self.m_body * self.body_c[1] + self.m_leg * sum(_interp(t, self.kin_th, self.cz) for t in th)
        wxs = 0.5 * sum(_interp(t, self.kin_th, self.wx) for t in th)
        wzs = 0.5 * sum(_interp(t, self.kin_th, self.wz) for t in th)
        dx, dz = cx / self.m_pend - wxs, cz / self.m_pend - wzs
        return float(np.arctan2(dx, dz)), float(np.hypot(dx, dz))

    def step(self, t, g_b, w_b, sf, M, Md, tau_hip, w_wheel, vx, wz, h_cmd=None, jump=False):
        """M, Md: 고관절 (실기 부호, + = 펴짐), tau_hip: 고관절 실제 토크 (+ = 펴짐), w_wheel: 바퀴 관절 속도 (+ = 앞으로).
        반환: 고관절 드라이브 명령 (p_err 고친 목표 M_des, kp, kd, ff) 와 바퀴 토크 명령, 디버그."""
        th = self.theta0 + np.asarray(M, float)
        h = _interp(th, self.leg_th, self.leg_h)
        wabs = np.asarray(w_wheel, float) + w_b[1] + _interp(th, self.kin_th, self.dphi) * np.asarray(Md, float)
        th_kin, l_pend = self.pendulum(th)
        th_kin += self.th_trim
        x = self._x
        x[0] = t
        x[1:4] = list(g_b)
        x[4:7] = list(w_b)
        x[7:9] = list(h)
        x[9:11] = list(tau_hip)
        x[11:13] = list(w_wheel)
        x[13:15] = list(wabs)
        x[15], x[16], x[17] = th_kin, l_pend, sf
        idle = self.P["idle_h"]
        hc = h_cmd if (h_cmd is not None and h_cmd > 0) else idle
        hc = min(max(hc, 0.1225 + 0.01), 0.2425 - 0.01)                   # balance/height 구독의 clamp
        dh = self.h_rate * 0.005
        self.h_set = self.h_set + min(max(hc - self.h_set, -dh), dh) if self.h_set > 0 else idle
        self.lib.wb_step(self.h, x, vx, wz, idle, self.h_set, int(bool(jump)), self._o)
        o = dict(zip(OUT_NAMES, self._o))
        act = np.array([o["a0"], o["a1"], o["a2"], o["a3"]])
        h_tgt = idle + 0.12 * act[:2]
        M_tgt = _interp(np.clip(h_tgt, self.leg_h[0], self.leg_h[-1]), self.leg_h, self.leg_th) - self.theta0
        wheel_tau = act[2:] * self.P["wheel_tau_max"]
        wheel_tau = np.clip(wheel_tau, -self.wheel_tmax, self.wheel_tmax)    # joint_torque_to_current 의 전류 한계
        kp, kd, ffF = o["leg_kp"], o["leg_kd"], o["ff_force"]
        ff = ffF * _interp(th, self.leg_th, self.leg_dh)
        # mit_pos: 드라이브 PD (+ff) 가 ±hip_pd_tau_max 안에 들게 위치 오차를 자른다 (감쇠 포함, balance_node 와 같은 식)
        kpj = max(1e-6, kp * self.mit_kp_scale)
        damp = kd * np.asarray(Md, float)
        err = np.clip(M_tgt - np.asarray(M, float), (-self.hip_pd_tau_max - ff + damp) / kpj, (self.hip_pd_tau_max - ff + damp) / kpj)
        hip = dict(M_des=np.asarray(M, float) + err, kp=kpj, kd=kd, ff=np.clip(ff, -self.hip_tmax, self.hip_tmax), tmax=self.hip_tmax)
        o.update(h=h, h_tgt=h_tgt, h_mid=self.h_set, th_kin=th_kin, l_pend=l_pend)
        return hip, wheel_tau, o
