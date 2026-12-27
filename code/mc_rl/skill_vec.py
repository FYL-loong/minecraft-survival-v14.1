"""Cross-Python Subprocess Vectorized Environment for GPU Learner + CPU MineRL Workers.

Allows the GPU PyTorch learner (e.g. openpi Python 3.10 + CUDA on RTX 4090) to communicate
over standard TCP loopback sockets + pickle protocol 4 with Python 3.8 MineRL simulator workers.
"""

import os
import pickle
import select
import socket
import struct
import subprocess
import sys
import time
import traceback


def _send_msg(sock, obj):
    payload = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock, n):
    chunks = []
    got = 0
    while got < n:
        part = sock.recv(n - got)
        if not part:
            raise EOFError("Worker socket closed")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _recv_msg(sock):
    header = _recv_exact(sock, 4)
    (size,) = struct.unpack("!I", header)
    return pickle.loads(_recv_exact(sock, size))


def _worker_main(port, index, spec_json):
    import json
    spec = json.loads(spec_json)
    os.environ.update(spec.get("env_vars", {}))
    time.sleep(index * float(spec.get("launch_stagger", 2.0)))

    from mc_rl.display import close_display, ensure_display
    if spec.get("kind", "minerl") == "minerl":
        ensure_display(force_new=bool(spec.get("own_display", True)))

    from mc_rl.skill_env import FullSkillExpert, SkillTaskEnv
    from mc_rl.task_env import make_base_factory

    sock = socket.create_connection(("127.0.0.1", int(port)), timeout=60)
    # The connect timeout must not apply while idle lanes wait for slower worlds.
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _send_msg(sock, ("hello", index))

    pov_size = int(spec.get("pov_size", 128))
    action_repeat = int(spec.get("action_repeat", 8))

    def build_env():
        factory = make_base_factory(
            spec.get("kind", "minerl"),
            privileged=bool(spec.get("privileged", False)),
            action_repeat=action_repeat,
            resolution=(pov_size, pov_size),
        )
        expert = FullSkillExpert(seed=2000 + index, shelter_tick=10400 if spec.get("routed") else 10200) if spec.get("expert", False) else None
        return SkillTaskEnv(
            factory,
            action_repeat=action_repeat,
            record=False,
            record_every=int(spec.get("record_every", 2)),
            expert=expert,
            pov_size=pov_size,
            routed=bool(spec.get("routed", False)),
            skill_shaping=bool(spec.get("skill_shaping", True)),
        )

    env = build_env()
    last_obs = None
    try:
        while True:
            cmd, data = _recv_msg(sock)
            if cmd == "close":
                break
            if cmd == "reset":
                task, seed, record = data
                env.record = bool(record)
                ok = False
                for attempt in range(2):
                    try:
                        obs = env.reset(task=task, seed=int(seed))
                        lbl = env.expert_action() if env.expert is not None else -1
                        last_obs = obs
                        _send_msg(sock, (obs, int(lbl)))
                        ok = True
                        break
                    except Exception:
                        traceback.print_exc()
                        try:
                            env.close()
                        except Exception:
                            pass
                        time.sleep(2.0 * (attempt + 1))
                        env = build_env()
                if not ok:
                    _send_msg(sock, (None, -1))
            elif cmd == "step":
                action = int(data)
                try:
                    obs, reward, done, info = env.step(action)
                    lbl = env.expert_action() if (not done and env.expert is not None) else -1
                    if done:
                        info["final_obs"] = obs
                        if env.record and env.frames:
                            import numpy as np
                            info["replay"] = {
                                "frames": np.stack(env.frames),
                                "trace": env.trace,
                                "episode": info.get("episode", {}),
                                "seed": int(env.seed) if env.seed is not None else 0,
                            }
                        obs = None
                    else:
                        last_obs = obs
                    _send_msg(sock, (obs, float(reward), bool(done), info, int(lbl)))
                except Exception:
                    traceback.print_exc()
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = build_env()
                    crash_info = {"crash": True, "truncated": True}
                    if last_obs is not None:
                        crash_info["final_obs"] = last_obs
                    _send_msg(sock, (None, 0.0, True, crash_info, -1))
    finally:
        try:
            env.close()
        except Exception:
            pass
        if spec.get("kind", "minerl") == "minerl":
            close_display()
        sock.close()


class CrossSubprocVecEnv:
    def __init__(self, num_envs, spec, sim_python=None, cwd=None):
        import json

        self.num_envs = int(num_envs)
        sim_python = sim_python or sys.executable
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(self.num_envs)
        port = server.getsockname()[1]

        self.procs = []
        spec_str = json.dumps(spec)
        env_vars = os.environ.copy()
        env_vars.setdefault("OMP_NUM_THREADS", "1")
        env_vars.setdefault("OPENBLAS_NUM_THREADS", "1")
        env_vars.setdefault("MKL_NUM_THREADS", "1")
        if cwd:
            existing_pp = env_vars.get("PYTHONPATH", "")
            env_vars["PYTHONPATH"] = f"{cwd}:{existing_pp}" if existing_pp else str(cwd)

        for i in range(self.num_envs):
            proc = subprocess.Popen(
                [sim_python, "-u", "-m", "mc_rl.skill_vec", str(port), str(i), spec_str],
                cwd=cwd,
                env=env_vars,
            )
            self.procs.append(proc)

        self.socks = [None] * self.num_envs
        server.settimeout(180.0)
        try:
            for _ in range(self.num_envs):
                conn, _addr = server.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                tag, idx = _recv_msg(conn)
                if tag != "hello":
                    raise RuntimeError(f"Unexpected handshake: {tag}")
                self.socks[int(idx)] = conn
        finally:
            server.close()

    def reset_one(self, index, task, seed, record=False):
        _send_msg(self.socks[index], ("reset", (task, int(seed), bool(record))))

    def step_one(self, index, action):
        _send_msg(self.socks[index], ("step", int(action)))

    def poll(self, waiting, timeout=None):
        sock_to_idx = {self.socks[i]: i for i in waiting}
        ready, _, _ = select.select(list(sock_to_idx.keys()), [], [], timeout)
        return [(sock_to_idx[s], _recv_msg(s)) for s in ready]

    def close(self):
        for s in self.socks:
            if s is not None:
                try:
                    _send_msg(s, ("close", None))
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
        for p in self.procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    _worker_main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
