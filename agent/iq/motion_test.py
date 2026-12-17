"""Safe motion probes: learn gripper semantics and workspace behaviour.

Everything stays high above the table (z >= 0.05 m) and inside conservative
limits. Each step logs the commanded value and the joint/pose read-back so
we can infer conventions (gripper 0 vs 94.9 = closed vs open, etc.).
"""
import json
import time

from agent.iq.client import Sandbox

sb = Sandbox()
log = []


def note(step, **kw):
    entry = {"step": step, **kw}
    log.append(entry)
    print(json.dumps(entry, ensure_ascii=False))


sb.load_scenario("S1", seed=42)
time.sleep(2.0)

st = sb.state()
home_joints = dict(st["joints"]["data"])
note("home", joints={k: round(v, 2) for k, v in home_joints.items()},
     pose={k: round(v, 3) for k, v in st["pose"]["data"].items()})

# --- gripper semantics -------------------------------------------------
for target in (94.0, 0.0, 47.0):
    r = sb.move_gripper(target)
    time.sleep(0.5)
    g = sb.joints()["gripper"]
    note("gripper_cmd", commanded=target, readback_deg=round(g, 2),
         response={k: r.get(k) for k in ("success", "status", "error")})

# --- high pose probes ---------------------------------------------------
st = sb.state()
p = st["pose"]["data"]
start_pose = dict(p)
note("pose_before_moves", pose={k: round(v, 3) for k, v in p.items()})

for (x, y, z) in [(0.15, 0.00, 0.25), (0.15, 0.12, 0.25), (0.25, -0.10, 0.20), (0.30, 0.00, 0.15)]:
    t0 = time.time()
    r = sb.move_pose(x, y, z, max_wait=30)
    fin = r.get("final", {})
    p = sb.pose()
    note("move_pose", target=[x, y, z],
         reached=[round(p["x"], 3), round(p["y"], 3), round(p["z"], 3)],
         err=[round(p["x"] - x, 3), round(p["y"] - y, 3), round(p["z"] - z, 3)],
         success=r.get("success"), status=r.get("status"), api_error=r.get("error"),
         motion_state=fin.get("state"), secs=round(time.time() - t0, 1))
    # orientation after an unconstrained pose move matters for grasping
    note("orientation", roll=round(p["roll"], 1), pitch=round(p["pitch"], 1), yaw=round(p["yaw"], 1))

# capture views at the last probe point
im, _ = sb.top_rgb(); im.save("out/probe_top.png")
im, _ = sb.gripper_rgb(); im.save("out/probe_gripper.png")

# --- return home via joints --------------------------------------------
r = sb.move_joints(home_joints["shoulder_pan"], home_joints["shoulder_lift"],
                   home_joints["elbow_flex"], home_joints["wrist_flex"],
                   home_joints["wrist_roll"], max_wait=30)
note("go_home", success=r.get("success"), status=r.get("status"))
p = sb.pose()
note("home_reached", pose=[round(p["x"], 3), round(p["y"], 3), round(p["z"], 3)])

json.dump(log, open("out/motion_log.json", "w"), indent=2)
print("log saved to out/motion_log.json")
