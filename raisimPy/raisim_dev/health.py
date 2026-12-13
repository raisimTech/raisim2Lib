"""Compare two fresh, unforced runs over the same simulated duration."""
import numpy as np
import raisimpy as rs

from .probe import contacts, load_world, objects


def sample(path, steps, scale):
    world = load_world(path)
    world.setTimeStep(world.getTimeStep() / scale)
    bodies = objects(world)
    solver = world.getContactSolver()
    cap = solver.getConfig().maxIteration
    peak_depth = peak_iterations = capped = active = 0
    for step in range(steps * scale):
        world.integrate()
        for body in bodies:
            if isinstance(body, rs.ArticulatedSystem):
                state = (body.getGeneralizedCoordinate(), body.getGeneralizedVelocity())
            elif body.getBodyType() == rs.BodyType.DYNAMIC:
                state = (body.getPosition(), body.getQuaternion(), body.getLinearVelocity(), body.getAngularVelocity())
            else:
                continue
            if not all(np.isfinite(v).all() for v in state):
                raise ValueError(f"Non-finite state on {body.getName()} at step {step + 1}")
        for _, contact in contacts(bodies):
            peak_depth = max(peak_depth, -contact.getDepth())
        if world.getContactProblem():
            count = solver.getLoopCounter()
            active += 1
            peak_iterations = max(peak_iterations, count)
            capped += count >= cap
    return dict(dt_s=world.getTimeStep(), steps=steps * scale, peak_depth_m=peak_depth,
                peak_iterations=peak_iterations, iteration_limit=cap, limit_hits=capped, solve_steps=active)


def health(path, steps, issues):
    base = sample(path, steps, 1)
    fine = sample(path, steps, 2)
    advice = []
    if any(i["code"] == "initial_penetration" for i in issues):
        advice.append("Correct the initial overlap before tuning contact parameters.")
    if any(i["code"] == "mass_ratio" for i in issues):
        advice.append("Verify mass units and merge negligible fixed-link masses into their parent where appropriate.")
    if base["peak_depth_m"] > 1e-5 and fine["peak_depth_m"] < .8 * base["peak_depth_m"]:
        advice.append(f"Try {fine['dt_s']:.6g} s. Halving the time step reduced peak penetration by over 20%.")
    else:
        advice.append(f"No clear penetration benefit from halving {base['dt_s']:.6g} s in this run.")
    if base["limit_hits"]:
        advice.append(f"Retest with maxIteration={2 * base['iteration_limit']} and compare limit hits at the same tolerance.")
    elif base["solve_steps"]:
        advice.append("Keep the current iteration limit. No solve reached it.")
    else:
        advice.append("No constraint rows were observed. Exercise contacts before tuning the solver.")
    return {"baseline": base, "half_step": fine, "recommendations": advice}
