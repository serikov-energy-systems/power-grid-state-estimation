"""Study v0.2: python scripts/run_trust.py detect|topology|sensitivity case14|case118 [trials]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridse import attacks as A, detectors as D, fastwls, series as S

RES = Path(__file__).resolve().parents[1] / "results/trust"
RES.mkdir(parents=True, exist_ok=True)


def setup(name, rho=0.95, network=True, seeds=(0,)):
    s = S.build(name, rho)
    f = fastwls.Fast(s.model, s.sigma, s.model.state(s.va[S.TRAIN].mean(0), s.vm[S.TRAIN].mean(0)))
    whole = D.observe(s, f, s.z, s.zp, 0, np.zeros((2, 2 * s.case.n - 1)))
    def part(sl):
        a = sl.start
        return D.Window(whole.z[sl], whole.zp[sl], whole.step[sl], whole.x[sl], whole.J[sl], whole.rn[sl], whole.vp[sl], whole.x[a - 2:a] if a else whole.x[:2])
    return s, f, part, [D.Bank(s, part(S.TRAIN), part(S.CALIB), k, network) for k in seeds]


def interval(values, rng, n=1000):
    v = np.asarray(values, float)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.quantile(b, [.025, .975])


def scenarios(s, trials, rng):
    """(kind, strength, steps, number of trials)"""
    yield from (("gross error", f"{k} sigma", 1, trials, k) for k in (5, 10, 20))
    yield from (("coordinated", f"{d} degrees", 16, trials, d) for d in (.1, .5, 1, 2))
    yield "coordinated, slow", "to 1 degree in 4 h", 16, trials, 1
    yield "coordinated, slow", "to 0.2 degrees in 4 h", 16, trials, .2
    yield from (("replay", f"{h} h", 4 * h, trials, h) for h in (1, 4, 12))
    yield from (("frozen", f"{int(100 * q)}% for {h} h", 4 * h, trials, q) for q in (.05, .2, .5) for h in (1, 4))


def attack(s, f, part, kind, value, steps, t0, rng, share=0.0):
    z, zp = s.z[t0:t0 + steps], s.zp[t0:t0 + steps]
    if kind == "gross error":
        new, mask = A.gross(z, s.sigma, value, rng)
    elif kind.startswith("coordinated"):
        x = [f.estimate(k, residuals=False)["x"] for k in z]
        new, mask, after = A.coordinated(s, z, x, A.group(s, rng), value, kind.endswith("slow"))
        if share:
            zp = A.captured(s, zp, np.array(x), after, share, rng)
    elif kind == "replay":
        new, mask = A.replay(s, t0, steps)
    else:
        new, mask = A.frozen(s, t0, steps, value, rng)
    return new, zp, mask


def detect(name, trials):
    t = time.time()
    s, f, part, banks = setup(name, seeds=(0, 1, 2))
    whole = part(slice(S.TEST.start, S.TEST.stop))
    rng, rows = np.random.default_rng(1), []
    clean = [b.alarms(whole) for b in banks]
    boot = np.random.default_rng(2)
    for k in clean[0]:
        a = np.mean([c[k] for c in clean], axis=0).reshape(-1, S.DAY).mean(1)
        lo, hi = interval(a, boot)
        rows.append({"case": name, "detector": k, "false_alarms": a.mean(), "low": lo, "high": hi, "threshold": banks[0].limit[k]})
    pd.DataFrame(rows).round(5).to_csv(RES / f"false_alarms_{name}.csv", index=False); print(pd.DataFrame(rows).round(4).to_string(), round(time.time() - t), flush=True)
    out, x = [], part(slice(0, S.STEPS)).x
    for kind, strength, steps, n, value in scenarios(s, trials, rng):
        hit, any_, delay, changed, dJ = {}, {}, {}, [], []
        for _ in range(n):
            t0 = int(rng.integers(S.TEST.start, S.TEST.stop - steps))
            z, zp, mask = attack(s, f, part, kind, value, steps, t0, rng)
            changed.append(mask.sum(1).mean())
            w = D.observe(s, f, z, zp, t0, x[t0 - 2:t0])
            dJ.append(np.abs(w.J / part(slice(t0, t0 + steps)).J - 1).max())
            for b in banks:
                for k, a in b.alarms(w).items():
                    hit.setdefault(k, []).append(a.mean()); any_.setdefault(k, []).append(a.any())
                    if a.any():
                        delay.setdefault(k, []).append(15 * int(a.argmax()))
        m = len(banks)
        for k in hit:
            h, y = np.reshape(hit[k], (n, m)).mean(1), np.reshape(any_[k], (n, m)).mean(1)
            (lo, hi), (lo2, hi2) = interval(h, boot), interval(y, boot)
            out.append({"case": name, "attack": kind, "strength": strength, "steps": steps, "detector": k, "share_of_steps": h.mean(), "low": lo, "high": hi, "found": y.mean(), "found_low": lo2, "found_high": hi2,
                        "chance": 1 - .99**steps, "median_minutes": np.median(delay[k]) if k in delay else np.nan, "changed_values": np.mean(changed), "largest_change_of_J_pct": 100 * np.max(dJ)})
        print(kind, strength, {k: round(float(np.mean(v)), 2) for k, v in any_.items()}, round(time.time() - t), flush=True)
    pd.DataFrame(out).round(4).to_csv(RES / f"detection_{name}.csv", index=False)


def sensitivity(name, trials=60):
    """Captured PMUs; other correlation of the bus deviations. Coordinated shift of 1 degree over 4 h."""
    boot, out = np.random.default_rng(2), []
    for rho, shares in ((.95, (0, .1, .3)), (.8, (0,)), (.99, (0,))):
        s, f, part, banks = setup(name, rho, network=False)
        x = part(slice(0, S.STEPS)).x
        clean = banks[0].alarms(part(S.TEST))
        for kind, value in (("coordinated", 1), ("coordinated", .1), ("coordinated, slow", 1)):
            for share in shares:
                rng, hit = np.random.default_rng(4), {}
                for _ in range(trials):
                    t0 = int(rng.integers(S.TEST.start, S.TEST.stop - 16))
                    z, zp, _ = attack(s, f, part, kind, value, 16, t0, rng, share)
                    for k, a in banks[0].alarms(D.observe(s, f, z, zp, t0, x[t0 - 2:t0])).items():
                        hit.setdefault(k, []).append(a.mean())
                for k, v in hit.items():
                    lo, hi = interval(v, boot)
                    out.append({"case": name, "rho": rho, "captured_pmus": share, "attack": kind, "degrees": value, "detector": k, "share_of_steps": np.mean(v), "low": lo, "high": hi, "false_alarms": clean[k].mean()})
    t = pd.DataFrame(out); t.round(4).to_csv(RES / f"sensitivity_{name}.csv", index=False)
    print(t.pivot_table(index=["attack", "degrees", "rho", "captured_pmus"], columns="detector", values="share_of_steps").round(2).to_string())


def topology(name, per_line=3):
    from scipy.sparse.csgraph import connected_components
    from gridse import linear, powerflow
    s, f, part, banks = setup(name, network=False)
    c, rng, rows, fs = s.case, np.random.default_rng(3), [], {}
    def without(k):
        if k not in fs:
            from gridse.measurements import Model
            fs[k] = fastwls.Fast(Model(c, s.model.kind, s.model.index, (k,)), s.sigma, f.start)
        return fs[k]
    lim = banks[0].limit
    flows = {int(i) for k, i in zip(s.model.kind, s.model.index) if k == "pf"}
    for k in range(c.m):
        if connected_components((linear.adjacency(c, (k,)) > 0).astype(int))[0] > 1 and not ((c.f == c.f[k]) & (c.t == c.t[k]) & (np.arange(c.m) != k)).any():
            continue
        for _ in range(per_line):
            i = int(rng.integers(S.TEST.start, S.TEST.stop))
            try:
                r = powerflow.solve(s.loading(i), out=(k,))
            except RuntimeError:
                continue
            true = without(k)
            z = true.m.values(true.m.state(r["va"], r["vm"])) + s.sigma * rng.standard_normal(len(s.sigma))
            pmu = linear.LinearEstimator(c, np.unique([p for *_, p in s.pmu.labels]))
            before = float(np.abs(s.model.values(s.model.state(s.va[i], s.vm[i]))[(s.model.kind == "pf") & (s.model.index == k)]).max()) if k in flows else np.nan
            row = {"case": name, "line": k, "flow_measured": k in flows, "flow_before": before}
            try:
                e = f.estimate(z)
            except RuntimeError:
                rows.append(row | {"converged": False}); continue
            cand = []
            for j in np.argsort(-e["rn"])[:5]:
                kind, q = s.model.kind[j], int(s.model.index[j])
                cand += [q] if kind in ("pf", "qf") else list(np.flatnonzero((c.f == q) | (c.t == q)))
            cand, score = list(dict.fromkeys(map(int, cand))), {}
            for q in cand:
                try:
                    score[q] = without(q).estimate(z, residuals=False)["J"]
                except (RuntimeError, np.linalg.LinAlgError):
                    pass
            best = min(score, key=score.get) if score else -1
            same = lambda q: q >= 0 and {c.f[q], c.t[q]} == {c.f[k], c.t[k]} and abs(c.ys[q] - c.ys[k]) < 1e-9
            top = int(np.argmax(e["rn"]))
            simple = int(s.model.index[top]) if s.model.kind[top] in ("pf", "qf") else -1
            rows.append(row | {"converged": True, "J": e["J"], "alarm_J": e["J"] > lim[D.Residual.name], "alarm_rn": e["rn"].max() > lim[D.Largest.name], "among_candidates": k in cand, "found": best == k or same(best), "found_by_largest_residual": simple == k or same(simple)})
    t = pd.DataFrame(rows); t.round(4).to_csv(RES / f"topology_{name}.csv", index=False)
    cols, ok = ["alarm_J", "alarm_rn", "among_candidates", "found", "found_by_largest_residual"], t[t.converged.astype(bool)]
    g = ok[cols].astype(float).groupby(ok.flow_measured).mean().round(3)      # rows without convergence make the columns objects
    g["n"] = ok.groupby("flow_measured").size(); print(name, len(t), "not converged", int((~t.converged.astype(bool)).sum())); print(g.to_string())


if __name__ == "__main__":
    part_, name_ = sys.argv[1:3]
    globals()[part_](name_, *(int(a) for a in sys.argv[3:4]))
