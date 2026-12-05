"""用短时物理预测选推点，并在工作区内规划推杆的接近路径。"""
from dataclasses import dataclass
import heapq

from gym_pusht.envs.pusht import PushTEnv
import numpy as np
import shapely as sg

# 两组矩形的外轮廓。坐标是 T 块自己的坐标，之后再转到仿真坐标系。
OUTLINE = np.array([[-60, 0], [60, 0], [60, 30], [15, 30],
                    [15, 120], [-15, 120], [-15, 30], [-60, 30]], dtype=float)
GOAL = np.array([256., 256., np.pi / 4])
LIMITS = (18., 493.)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def pose_error(poses):
    """平移误差用碰撞几何的重心计算，转角误差换算为长度。"""
    poses = np.asarray(poses)
    local_center = 42.
    angle = poses[..., 2]
    goal_center = GOAL[:2] + (np.array([0., local_center]) @ rotation(GOAL[2]))
    centers = poses[..., :2] + local_center * np.stack((-np.sin(angle), np.cos(angle)), axis=-1)
    angular = 2 * np.sin((angle - GOAL[2]) / 2) * 53
    return np.sqrt(np.sum(np.square(centers - goal_center), axis=-1) + angular ** 2)


def build_contacts():
    proposals = []
    for a, b in zip(OUTLINE, np.roll(OUTLINE, -1, axis=0), strict=True):
        tangent = (b - a) / np.linalg.norm(b - a)
        inward = np.array([-tangent[1], tangent[0]])
        for t in (0.14, 0.38, 0.62, 0.86):
            contact = a + t * (b - a) - 15 * inward
            start = contact - 7 * inward
            proposals.append((start, inward))
    return np.array(proposals)


CONTACTS = build_contacts()


def shortest_routes(start, ends, obstacle):
    # 可见性图。缓冲后的轮廓已经为推杆半径留出空间，只跟踪推杆圆心。
    rim = sg.intersection(obstacle, sg.box(*([LIMITS[0]] * 2 + [LIMITS[1]] * 2)))
    parts = sg.get_parts(rim)
    vertices = [np.asarray(part.exterior.coords)[:-1] for part in parts if part.geom_type == 'Polygon']
    rim_points = np.concatenate(vertices) if vertices else np.empty((0, 2))
    points = np.concatenate(([start], ends, rim_points))
    m = len(points)
    left, right = np.triu_indices(m, 1)
    segment = sg.linestrings(np.stack((points[left], points[right]), axis=1))
    # 边沿允许通行。起点若刚接触物块，只允许向外脱离，避免把它当作永远被困。
    core = obstacle.buffer(-0.48)
    collision = sg.intersects(segment, core)
    if core.covers(sg.Point(start)):
        outward = left == 0
        direction = points[right[outward]] - start
        lengths = np.linalg.norm(direction, axis=1)
        advance = np.minimum(1., 9 / np.maximum(lengths, 1e-6))
        trimmed = start + advance[:, None] * direction
        collision[outward] = sg.intersects(sg.linestrings(np.stack((trimmed, points[right[outward]]), axis=1)), core)
    links = [[] for _ in points]
    for u, v in zip(left[~collision], right[~collision], strict=True):
        w = float(np.hypot(*(points[u] - points[v])))
        links[u].append((v, w))
        links[v].append((u, w))
    costs = np.full(m, np.inf)
    costs[0] = 0.
    parent = np.full(m, -1)
    todo = [(0., 0)]
    while todo:
        cost, u = heapq.heappop(todo)
        if cost > costs[u]:
            continue
        for v, w in links[u]:
            if cost + w < costs[v]:
                costs[v] = cost + w
                parent[v] = u
                heapq.heappush(todo, (cost + w, v))
    paths = []
    for end in range(1, len(ends) + 1):
        path = []
        while end > 0 and parent[end] != -1:
            path.append(points[end])
            end = parent[end]
        paths.append(path[::-1] if end == 0 else [])
    return costs[1:len(ends)+1], paths


@dataclass
class Push:
    route: list
    target: np.ndarray
    steps: int
    initial_error: float
    waypoint: int = 0
    ticks: int = 0
    pushing: int = 0


class PhysicsPlanner:
    def __init__(self, ranker=None):
        self.prediction = PushTEnv(obs_type='state')
        self.plan = None
        self.ranker = ranker
        self.last_candidates = None
        self.stale = 0
        self.last_error = np.inf
        self.planning_calls = 0
        self.simulated_candidates = 0

    def _simulate(self, pose, start, target, steps):
        # 只在预测副本里放置推杆以比较不同接触。真实推杆必须走完整条绕行路径。
        sim = self.prediction
        sim._setup()
        sim.block.angle = float(pose[2])
        sim.block.position = tuple(pose[:2])
        sim.agent.position = tuple(start)
        tx, ty = target
        for _ in range(steps * 10):
            px, py = sim.agent.position
            vx, vy = sim.agent.velocity
            sim.agent.velocity = (.8 * vx + tx - px, .8 * vy + ty - py)
            sim.space.step(.01)
        return (*sim.block.position, sim.block.angle)

    def candidates(self, pose, agent):
        r = rotation(pose[2])
        starts = CONTACTS[:, 0] @ r + pose[:2]
        directions = CONTACTS[:, 1] @ r
        legal = np.all((starts >= LIMITS[0]) & (starts <= LIMITS[1]), axis=1)
        starts, directions = starts[legal], directions[legal]
        obstacle = sg.Polygon(OUTLINE @ r + pose[:2]).buffer(17.0, quad_segs=3)
        costs, routes = shortest_routes(agent, starts, obstacle)
        error = float(pose_error(pose))
        scale = np.clip(error, 1., 100.)
        if error < 13.:
            # 收尾时一两个坐标单位也可能决定覆盖率是否过线，细扫接触后的行程。
            distances = np.unique(np.r_[np.linspace(5.5, 12., 8), 9 + scale * np.array([.55, 1., 1.6])])
        else:
            distances = np.unique(np.clip(np.array([.25, .55, 1., 1.6]) * scale + 9, 9, 150))
        features, meta = [], []
        for start, direction, cost, route in zip(starts, directions, costs, routes, strict=True):
            if not np.isfinite(cost):
                continue
            for distance in distances:
                raw = start + distance * direction
                if not np.all((raw >= 0) & (raw <= 512)):
                    continue
                target = np.clip(raw, 0, 512)
                steps = int(np.clip(7 + distance / 20, 7, 14))
                features.append(candidate_features(pose, agent, start, direction, distance, cost, steps))
                meta.append((start, target, steps, cost, route))
        return np.array(features, dtype=np.float32), meta

    def choose(self, pose, agent):
        self.planning_calls += 1
        error = float(pose_error(pose))
        if error < self.last_error - 1.:
            self.stale = 0
        else:
            self.stale += 1
        self.last_error = error
        features, candidates = self.candidates(pose, agent)
        if not candidates:
            self.last_candidates = None
            return None
        scores = np.full(len(candidates), np.inf)
        all_indices = np.arange(len(candidates))
        if self.ranker is None or self.stale >= 1 or error < 27.:
            indices = all_indices
        else:
            indices = np.argsort(self.ranker(features), kind='stable')[:40]

        def score(indices):
            self.simulated_candidates += len(indices)
            predictions = np.array([self._simulate(pose, *candidates[i][:3]) for i in indices])
            route_cost = np.array([candidates[i][3] for i in indices])
            scores[indices] = pose_error(predictions) + route_cost * min(.015, .0015 * error)

        score(indices)
        if len(indices) < len(candidates) and np.min(scores) > .75 * error:
            # 只接受有足够改善的短名单预测。收尾、停滞或改善不足时扩大搜索。
            score(all_indices[np.isinf(scores)])
        chosen = int(np.argmin(scores))
        self.last_candidates = (features, scores)
        start, target, steps, _, route = candidates[chosen]
        return Push(route, target, steps, error)

    def __call__(self, observation, info):
        pose = np.asarray(info['block_pose'])
        agent = np.asarray(info['pos_agent'])
        velocity = np.asarray(info['vel_agent'])
        if self.plan is None:
            self.plan = self.choose(pose, agent)
        plan = self.plan
        if plan is None:
            # 脱离当前接触点，再重新构建路线。
            away = agent - (pose[:2] + np.array([0., 42.]) @ rotation(pose[2]))
            return np.clip(agent + away * 0.20, 0, 512)
        if plan.pushing == 0 and pose_error(pose) > plan.initial_error + 3.5:
            self.plan = None
            return agent
        if plan.waypoint < len(plan.route):
            target = plan.route[plan.waypoint]
            plan.ticks += 1
            near = np.linalg.norm(agent - target)
            last = plan.waypoint == len(plan.route) - 1
            if near <= (1.15 if last else 2.3) and (not last or np.linalg.norm(velocity) < 10):
                plan.waypoint += 1
                plan.ticks = 0
            elif plan.ticks >= 24:
                self.plan = None
            return target
        plan.pushing += 1
        if plan.pushing >= plan.steps:
            self.plan = None
        return plan.target


def candidate_features(pose, agent, start, direction, distance, route_cost, steps):
    return (*((pose[:2] - GOAL[:2]) / 256), np.sin(pose[2]), np.cos(pose[2]),
            *((agent - pose[:2]) / 512), *((start - pose[:2]) / 120), *direction,
            distance / 150, route_cost / 800, steps / 14, pose_error(pose) / 350)
